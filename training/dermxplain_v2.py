# %% [markdown]
# # DermXplain model v2: more darker-skin and everyday photos, train/serve parity, colour augmentation
#
# Run on Kaggle (GPU T4, Internet ON) as a copy of the "DermXplain triage tuning" notebook, with inputs:
# ISIC 2019, DermNet, Fitzpatrick17k, scabatlas, ddi-stanford, ddi2-stanford and the output of the
# "DermXplain Pipeline" notebook (v1 manifest.csv + model_seed0.keras). One cell:
#   !wget -q -O dermxplain_v2.py https://raw.githubusercontent.com/gabbyxiane/dermxplain/main/training/dermxplain_v2.py
#   %run dermxplain_v2.py
#
# What changes from v1 (training/dermxplain_pipeline.py), and why:
# 1. SCIN (Google/Stanford, 2024; SCIN Data Use License, attribution kept) is added: crowdsourced
#    smartphone photos with dermatologist labels and skin-type estimates, rich in FST IV-VI and in
#    everyday rashes (eczema, tinea, psoriasis). v1's tinea class came from one site (DermNet) and
#    the user's own phone test confused tinea with psoriasis.
# 2. Train/serve parity. v1 squashed every photo to a square for training, but the app centre-crops.
#    v2 caches the centre square (the app's exact input) and trains on random crops of it.
# 3. Colour/brightness augmentation, so lighting and skin tone shifts are seen in training.
# 4. Model selection by VALIDATION macro AUC (v1 picked the best seed by test AUC).
# 5. v1's train/val/test split is kept for every v1 image, so v1 and v2 are compared on the same
#    test images. SCIN gets its own 80/10/10 split by case (a case's photos stay together).
# 6. v1 seed 0 is re-scored with the app's centre-crop input, which gives the numbers that match
#    what the deployed v1 app actually does.

# %%
import ast, glob, hashlib, io, json, math, os, re, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd, cv2, requests
import tensorflow as tf
from scipy.special import softmax, log_softmax
from scipy.optimize import minimize_scalar
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, roc_auc_score,
                             precision_recall_fscore_support)

CLASSES = ["scabies", "tinea", "atopic_dermatitis", "psoriasis", "melanocytic_nevus", "suspicious_malignant"]
NUM_CLASSES, IMG, CACHE_SIDE = len(CLASSES), 224, 256
MAL, NEV = CLASSES.index("suspicious_malignant"), CLASSES.index("melanocytic_nevus")
CFG = dict(
    input_root="/kaggle/input", work="/kaggle/working",
    batch=32, lr1=1e-4, lr2=1e-5, wd=1e-4, epochs1=15, epochs2=100, patience=10,
    unfreeze_from="expanded_conv_9", focal_gamma=2.0, cutmix_p=0.5,
    seeds=[int(s) for s in os.environ.get("DERMX_SEEDS", "0,1,2").split(",")],
    scin=True, scin_min_weight=0.5, weights="imagenet", smoke_test=False,
    version="v2.0",
)
CFG.update(json.loads(os.environ.get("DERMX_CFG", "{}")))
WORK = Path(CFG["work"]); WORK.mkdir(parents=True, exist_ok=True)
CACHE = WORK / "cache_v2"; CACHE.mkdir(exist_ok=True)
OUT = WORK / "outputs_v2"; OUT.mkdir(exist_ok=True)
print(tf.__version__, tf.config.list_physical_devices("GPU"), CFG["seeds"])

def find(root, pattern):
    return sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))

# %% [markdown]
# ## 1. v1 corpus with its splits

# %%
v1_manifest = CFG.get("v1_manifest") or find(CFG["input_root"], "manifest.csv")[0]
V1_DIR = Path(v1_manifest).parent
corpus = pd.read_csv(v1_manifest)
corpus = corpus[[os.path.exists(p) for p in corpus["path"]]].reset_index(drop=True)
corpus = corpus[["path", "label", "source", "modality", "fitz", "group", "phash", "split"]]
print("v1 images found:", len(corpus)); print(pd.crosstab(corpus.label, corpus.split))

# %% [markdown]
# ## 2. SCIN: dermatologist-labelled smartphone photos (dx-scin-public-data, public GCS bucket)
# A case keeps its top weighted dermatologist label if that label carries >= 50% of the weight.

# %%
SCIN_BASE = "https://storage.googleapis.com/dx-scin-public-data/"
SCIN_MAP = [(r"^scabies$", "scabies"), (r"^tinea", "tinea"),
            (r"^(eczema|atopic dermatitis)$", "atopic_dermatitis"), (r"^psoriasis$", "psoriasis"),
            (r"^melanocytic nevus", "melanocytic_nevus"),
            (r"^(melanoma|basal cell carcinoma|scc|sccis|squamous cell carcinoma)", "suspicious_malignant")]
SCIN_DIR = WORK / "scin"; SCIN_DIR.mkdir(exist_ok=True)

def fst_of(row):
    vals = []
    for c in ["dermatologist_fitzpatrick_skin_type_label_1", "dermatologist_fitzpatrick_skin_type_label_2",
              "dermatologist_fitzpatrick_skin_type_label_3"]:
        m = re.search(r"(\d)", str(row.get(c, "")))
        if m: vals.append(int(m.group(1)))
    if vals: return int(round(float(np.median(vals))))
    m = re.search(r"FST(\d)", str(row.get("fitzpatrick_skin_type", "")))
    return int(m.group(1)) if m else np.nan

def load_scin():
    sess = requests.Session()
    def get(path):
        for attempt in range(4):
            try:
                r = sess.get(SCIN_BASE + path, timeout=60)
                if r.status_code == 200: return r.content
                if r.status_code in (401, 403, 404): raise RuntimeError(f"HTTP {r.status_code} for {path}")
            except requests.RequestException: pass
            time.sleep(2 ** attempt)
        raise RuntimeError(f"could not fetch {path}")
    cases = pd.read_csv(io.BytesIO(get("dataset/scin_cases.csv")), dtype={"case_id": str})
    labels = pd.read_csv(io.BytesIO(get("dataset/scin_labels.csv")), dtype={"case_id": str})
    df = cases.merge(labels, on="case_id", how="inner")
    rows = []
    for _, r in df.iterrows():
        try: w = ast.literal_eval(str(r.get("weighted_skin_condition_label", "")))
        except Exception: continue
        if not isinstance(w, dict) or not w: continue
        top, wt = max(w.items(), key=lambda kv: kv[1])
        if wt < CFG["scin_min_weight"]: continue
        lab = next((c for pat, c in SCIN_MAP if re.search(pat, top.strip().lower())), None)
        if not lab: continue
        fz = fst_of(r)
        for col in ["image_1_path", "image_2_path", "image_3_path"]:
            p = r.get(col)
            if isinstance(p, str) and p:
                rows.append(dict(gcs=p, label=lab, scin_label=top, source="SCIN", modality="clinical",
                                 fitz=fz, group="scin_" + r["case_id"]))
    out = pd.DataFrame(rows)
    def dl(p):
        dst = SCIN_DIR / Path(p).name
        if not dst.exists():
            try: dst.write_bytes(get(p))
            except RuntimeError as e:   # SCIN's README notes a few listed image files are missing
                print("skipped:", e); return None
        return str(dst)
    with ThreadPoolExecutor(16) as ex: out["path"] = list(ex.map(dl, out["gcs"]))
    missing = out["path"].isna().mean()
    print(f"SCIN images missing from the bucket: {out['path'].isna().sum()} of {len(out)}")
    if missing > 0.2: raise RuntimeError(f"{missing:.0%} of SCIN images could not be downloaded")
    out = out[out["path"].notna()].reset_index(drop=True)
    print("SCIN in-scope cases/images:\n", out.groupby("label").agg(cases=("group", "nunique"), images=("path", "size")))
    print(out.scin_label.value_counts().head(20))
    return out.drop(columns="gcs")

scin = pd.DataFrame()
if CFG["scin"]:
    try: scin = load_scin()
    except Exception as e:   # stop early rather than spend hours training a v2 without its main new data
        raise SystemExit(f"SCIN could not be loaded ({e}). Check that Internet is ON in the notebook settings, "
                         'or set DERMX_CFG=\'{"scin": false}\' to train without it.')

def dhash(path, size=8):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None: return None
    im = cv2.resize(im, (size + 1, size), interpolation=cv2.INTER_AREA)
    return "".join("1" if b else "0" for b in (im[:, 1:] > im[:, :-1]).flatten())

if len(scin):
    scin["phash"] = [dhash(p) for p in scin["path"]]
    scin = scin[scin.phash.notna() & ~scin.phash.isin(set(corpus.phash.dropna()))]
    scin = scin.drop_duplicates("phash").reset_index(drop=True)
    y = scin.label.map(CLASSES.index)
    k = min(10, int(scin.groupby("label")["group"].nunique().min()))
    folds = np.full(len(scin), 2)
    if k >= 3:
        for f, (_, idx) in enumerate(StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42).split(scin, y, scin.group)):
            folds[idx] = f
    scin["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
    scin.drop(columns="scin_label").to_csv(OUT / "scin_manifest.csv", index=False)
    corpus = pd.concat([corpus, scin.drop(columns="scin_label")], ignore_index=True)

if CFG["smoke_test"]:
    corpus = pd.concat([g.sample(min(len(g), 30), random_state=0) for _, g in corpus.groupby(["label", "split"])], ignore_index=True)
corpus["y"] = corpus["label"].map(CLASSES.index)
assert corpus.groupby("group")["split"].nunique().max() == 1, "group leakage across splits"
print(pd.crosstab([corpus.source], [corpus.split])); print(pd.crosstab(corpus.label, corpus.split, margins=True))
pd.crosstab(corpus.label, [corpus.source, corpus.split]).to_csv(OUT / "class_split_counts_v2.csv")

# %% [markdown]
# ## 3. Cache the centre square at 256 px (the app's input before its resize to 224)

# %%
def dullrazor(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    _, mask = cv2.threshold(cv2.GaussianBlur(blackhat, (3, 3), 0), 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img, mask, 1, cv2.INPAINT_TELEA)

def centre_square(im):
    h, w = im.shape[:2]; s = min(h, w)
    return im[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]

def cache_v2(path, modality):
    out = CACHE / (hashlib.md5(path.encode()).hexdigest() + ".jpg")
    if not out.exists():
        im = cv2.imread(path)
        if im is None: return None
        im = centre_square(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        if modality == "dermoscopic":
            im = dullrazor(cv2.resize(im, (CACHE_SIDE * 2, CACHE_SIDE * 2), interpolation=cv2.INTER_AREA))
        im = cv2.resize(im, (CACHE_SIDE, CACHE_SIDE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(out)

def cache_v1_squash(path, modality):
    """v1's preprocessing (whole image squashed), to reproduce v1's reported numbers."""
    out = CACHE / ("sq_" + hashlib.md5(path.encode()).hexdigest() + ".jpg")
    if not out.exists():
        im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG * 2, IMG * 2), interpolation=cv2.INTER_LINEAR)
        if modality == "dermoscopic": im = dullrazor(im)
        im = cv2.resize(im, (CACHE_SIDE, CACHE_SIDE), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(out)

with ThreadPoolExecutor(8) as ex:
    corpus["cached"] = list(ex.map(cache_v2, corpus["path"], corpus["modality"]))
corpus = corpus[corpus.cached.notna()].reset_index(drop=True)
corpus.to_csv(OUT / "manifest_v2.csv", index=False)
train_df, val_df, test_df = (corpus[corpus.split == s].reset_index(drop=True) for s in ["train", "val", "test"])

# %% [markdown]
# ## 4. Data pipeline: random crop of the square + geometry + colour augmentation + CutMix

# %%
GEOM = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25, fill_mode="reflect"),
])

def colour(x):
    x = x / 255.0
    x = tf.image.random_brightness(x, 0.10)
    x = tf.image.random_contrast(x, 0.85, 1.15)
    x = tf.image.random_saturation(x, 0.85, 1.15)
    x = tf.image.random_hue(x, 0.02)
    return tf.clip_by_value(x, 0.0, 1.0) * 255.0

def read(path):
    return tf.cast(tf.image.decode_jpeg(tf.io.read_file(path), channels=3), tf.float32)

def decode_eval(path, y):   # the app: whole centre square -> 224
    return tf.image.resize(read(path), (IMG, IMG), antialias=True), tf.one_hot(y, NUM_CLASSES)

def decode_train(path, y):
    img = read(path)
    s = tf.cast(tf.random.uniform([], 0.80, 1.0) * CACHE_SIDE, tf.int32)
    img = tf.image.random_crop(img, tf.stack([s, s, 3]))
    img = tf.image.resize(img, (IMG, IMG), antialias=True)
    return colour(img), tf.one_hot(y, NUM_CLASSES)

def cutmix(images, labels, p):
    b = tf.shape(images)[0]; idx = tf.random.shuffle(tf.range(b))
    lam = tf.random.uniform([], 0, 1); cut = tf.sqrt(1.0 - lam)
    ch = tf.cast(cut * IMG, tf.int32)
    cy, cx = tf.random.uniform([], 0, IMG, tf.int32), tf.random.uniform([], 0, IMG, tf.int32)
    y1, y2 = tf.clip_by_value(cy - ch // 2, 0, IMG), tf.clip_by_value(cy + ch // 2, 0, IMG)
    x1, x2 = tf.clip_by_value(cx - ch // 2, 0, IMG), tf.clip_by_value(cx + ch // 2, 0, IMG)
    yy, xx = tf.meshgrid(tf.range(IMG), tf.range(IMG), indexing="ij")
    box = tf.cast((yy >= y1) & (yy < y2) & (xx >= x1) & (xx < x2), tf.float32)[None, :, :, None]
    area = tf.reduce_mean(box)
    mixed = (images * (1 - box) + tf.gather(images, idx) * box, labels * (1 - area) + tf.gather(labels, idx) * area)
    return tf.cond(tf.random.uniform([]) < p, lambda: mixed, lambda: (images, labels))

def make_ds(paths, ys, train, seed=0):
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(paths), np.asarray(ys)))
    if train: ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(decode_train if train else decode_eval, num_parallel_calls=tf.data.AUTOTUNE)
    if train: ds = ds.map(lambda x, y: (GEOM(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(CFG["batch"], drop_remainder=train)
    if train: ds = ds.map(lambda x, y: cutmix(x, y, CFG["cutmix_p"]), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

counts = train_df["y"].value_counts().reindex(range(NUM_CLASSES)).fillna(1).values
class_w = (counts.sum() / (NUM_CLASSES * counts)).astype("float32")
print("class weights:", dict(zip(CLASSES, class_w.round(3))))

# %% [markdown]
# ## 5. Model and two-stage training (as v1)

# %%
def weighted_focal_loss(alpha, gamma):
    alpha = tf.constant(alpha)
    def loss(y_true, logits):
        logp = tf.nn.log_softmax(logits); p = tf.exp(logp)
        return -tf.reduce_sum(alpha * y_true * tf.pow(1.0 - p, gamma) * logp, axis=-1)
    return loss

def build_model():
    base = tf.keras.applications.MobileNetV3Large(input_shape=(IMG, IMG, 3), include_top=False,
                                                  weights=CFG["weights"], include_preprocessing=True)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = tf.keras.layers.Dropout(0.2)(x)
    return tf.keras.Model(base.input, tf.keras.layers.Dense(NUM_CLASSES, name="logits")(x)), base

def compile_model(model, lr):
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=CFG["wd"]),
                  loss=weighted_focal_loss(class_w, CFG["focal_gamma"]),
                  metrics=[tf.keras.metrics.CategoricalAccuracy(name="acc"),
                           tf.keras.metrics.AUC(name="auc", multi_label=True, num_labels=NUM_CLASSES, from_logits=True)])

def train_one(seed):
    tf.keras.utils.set_random_seed(seed)
    model, base = build_model()
    tr = make_ds(train_df.cached, train_df.y, True, seed); va = make_ds(val_df.cached, val_df.y, False)
    ep1, ep2 = (1, 1) if CFG["smoke_test"] else (CFG["epochs1"], CFG["epochs2"])
    ckpt = str(WORK / f"model_v2_seed{seed}.keras")
    cbs = lambda: [tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=CFG["patience"], restore_best_weights=True),
                   tf.keras.callbacks.ReduceLROnPlateau("val_auc", mode="max", factor=0.5, patience=4, min_lr=1e-7),
                   tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
                   tf.keras.callbacks.CSVLogger(str(OUT / f"history_v2_seed{seed}.csv"), append=True)]
    base.trainable = False; compile_model(model, CFG["lr1"])
    model.fit(tr, validation_data=va, epochs=ep1, callbacks=cbs(), verbose=2)
    base.trainable = True; unfreeze = False
    for layer in base.layers:
        if layer.name.startswith(CFG["unfreeze_from"]): unfreeze = True
        layer.trainable = unfreeze and not isinstance(layer, tf.keras.layers.BatchNormalization)
    compile_model(model, CFG["lr2"])
    model.fit(tr, validation_data=va, epochs=ep2, callbacks=cbs(), verbose=2)
    model.save(ckpt)
    return model

# %% [markdown]
# ## 6. Calibration, triage rule tuning (validation only), metrics

# %%
def logits_of(model, paths):
    return model.predict(make_ds(paths, np.zeros(len(paths), int), False), verbose=0)

def fit_temperature(logits, y):
    nll = lambda T: -log_softmax(logits / T, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)

def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def triage(probs, tau):
    order = np.argsort(probs)[::-1]
    c1, p1, p2 = CLASSES[order[0]], probs[order[0]], probs[order[1]]
    if p1 < 0.5 or (p1 - p2) < 0.10: return "urgent_referral"
    if c1 == "suspicious_malignant": return "emergency_referral" if p1 >= 0.7 else "urgent_referral"
    if c1 == "melanocytic_nevus":
        if probs[MAL] >= tau: return "prompt_rhu"
        return "self_manageable" if p1 >= 0.7 else "prompt_rhu"
    return "prompt_rhu"

def tune_tau(probs, y, target=0.02):
    """Largest tau leaving <= target of malignant cases self-manageable (same rule as triage_tuning.py)."""
    mal = probs[y == MAL]
    for tau in np.round(np.arange(0.50, 0.0049, -0.005), 3):
        if np.mean([triage(p, tau) == "self_manageable" for p in mal]) <= target: return float(tau)
    return 0.005

def metrics(probs, y):
    pred = probs.argmax(1); out = dict(n=len(y), accuracy=accuracy_score(y, pred))
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0, labels=range(NUM_CLASSES))
    out.update(precision_macro=p, recall_macro=r, f1_macro=f)
    present = [c for c in range(NUM_CLASSES) if (y == c).any()]
    if len(present) > 1:
        out["auc_macro_ovr"] = float(np.mean([roc_auc_score(y == c, probs[:, c]) for c in present]))
    out["ece"] = ece(probs, y)
    for c in present: out[f"recall_{CLASSES[c]}"] = float((pred[y == c] == c).mean())
    return out

def triage_stats(probs, y, tau):
    tiers = np.array([triage(p, tau) for p in probs]); mal = y == MAL
    return dict(malignant_self_manageable=float((tiers[mal] == "self_manageable").mean()) if mal.any() else np.nan,
                malignant_urgent_plus=float(np.isin(tiers[mal], ["urgent_referral", "emergency_referral"]).mean()) if mal.any() else np.nan,
                nevus_self_manageable=float((tiers[y == NEV] == "self_manageable").mean()) if (y == NEV).any() else np.nan)

def subsets(df):
    v1 = (df.source != "SCIN").values
    s = {"all": np.ones(len(df), bool), "v1_sources": v1, "SCIN": ~v1,
         "clinical": (df.modality == "clinical").values}
    for name, fz in [("FST_I-II", [1, 2]), ("FST_III-IV", [3, 4]), ("FST_V-VI", [5, 6])]:
        s[name] = df.fitz.isin(fz).values
        s["SCIN_" + name] = (~v1) & df.fitz.isin(fz).values
    return {k: m for k, m in s.items() if m.sum() >= 15}

def report(name, probs, df, tau):
    rows = []
    for sub, m in subsets(df).items():
        rows.append(dict(model=name, subset=sub, **metrics(probs[m], df.y.values[m]), **triage_stats(probs[m], df.y.values[m], tau)))
    return rows

# %%
results, seed_rows = [], []
for seed in ([0] if CFG["smoke_test"] else CFG["seeds"]):
    model = train_one(seed)
    vl = logits_of(model, val_df.cached); T = fit_temperature(vl, val_df.y.values)
    vp = softmax(vl / T, 1); tau = tune_tau(vp, val_df.y.values)
    tp = softmax(logits_of(model, test_df.cached) / T, 1)
    np.save(OUT / f"val_probs_v2_seed{seed}.npy", vp); np.save(OUT / f"test_probs_v2_seed{seed}.npy", tp)
    val_auc = metrics(vp, val_df.y.values)["auc_macro_ovr"]
    seed_rows.append(dict(seed=seed, temperature=T, tau=tau, val_auc=val_auc))
    results += report(f"v2_seed{seed}", tp, test_df, tau)
    cm = confusion_matrix(test_df.y, tp.argmax(1), labels=range(NUM_CLASSES))
    json.dump(dict(seed=seed, temperature=T, tau=tau, val_auc=val_auc, confusion=cm.tolist(),
                   per_class=classification_report(test_df.y, tp.argmax(1), labels=range(NUM_CLASSES),
                                                   target_names=CLASSES, output_dict=True, zero_division=0)),
              open(OUT / f"metrics_v2_seed{seed}.json", "w"), indent=2, default=float)
    _r = pd.DataFrame(results); print(_r[_r.model == f"v2_seed{seed}"].round(3).to_string())
    tf.keras.backend.clear_session()

seeds_df = pd.DataFrame(seed_rows); seeds_df.to_csv(OUT / "v2_seeds.csv", index=False)
best_seed = int(seeds_df.loc[seeds_df.val_auc.idxmax(), "seed"])
T_best, tau_best = (float(seeds_df.loc[seeds_df.seed == best_seed, k].iloc[0]) for k in ["temperature", "tau"])
print("best v2 seed by validation AUC:", best_seed, "T", T_best, "tau", tau_best)

# %% [markdown]
# ## 7. v1 seed 0 on the same test images: as reported (squash) and as deployed (centre crop)

# %%
V1 = dict(T=0.8200772359613069, tau=0.165)
v1_model_path = (find(CFG["input_root"], "model_seed0.keras") or [None])[0]
if v1_model_path:
    v1 = tf.keras.models.load_model(v1_model_path, compile=False)
    p_crop = softmax(logits_of(v1, test_df.cached) / V1["T"], 1)
    results += report("v1_seed0_app_crop", p_crop, test_df, V1["tau"])
    with ThreadPoolExecutor(8) as ex: sq = list(ex.map(cache_v1_squash, test_df.path, test_df.modality))
    p_sq = softmax(logits_of(v1, sq) / V1["T"], 1)
    results += report("v1_seed0_train_squash", p_sq, test_df, V1["tau"])
    np.save(OUT / "test_probs_v1_crop.npy", p_crop); np.save(OUT / "test_probs_v1_squash.npy", p_sq)
else:
    v1 = None; print("v1 model_seed0.keras not attached: v1 comparison skipped")

# %% [markdown]
# ## 8. External: DDI and DDI2 (never trained on), v1 vs v2, by skin tone

# %%
FST_DDI = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
DDI2_NEVUS = {"Benign nevus", "Benign acral nevus", "Irritated benign nevus", "Inflamed benign nevus"}
DDI2_MALIGNANT = {"Squamous cell carcinoma", "Basal cell carcinoma", "Melanoma"}
DDI2_OTHER = {"Psoriasis": "psoriasis", "Atopic dermatitis": "atopic_dermatitis", "Tinea corporis": "tinea"}

def ds_root(p):
    """Top folder of the attached dataset that holds file p (Kaggle: /kaggle/input[/datasets/owner]/slug)."""
    rel = Path(p).relative_to(CFG["input_root"]).parts
    return os.path.join(CFG["input_root"], *rel[:3 if rel[0] == "datasets" else 1])

def load_ddi():
    csv = find(CFG["input_root"], "ddi_metadata*.csv")
    if not csv: return pd.DataFrame()
    meta = pd.read_csv(csv[0]); root = ds_root(csv[0])
    imgs = {Path(p).name: p for p in find(root, "*.png") + find(root, "*.jp*g")}
    rows = []
    for _, r in meta.iterrows():
        d = str(r["disease"])
        lab = ("melanocytic_nevus" if d == "melanocytic-nevi" else
               "suspicious_malignant" if re.match(r"(melanoma|basal-cell-carcinoma|squamous-cell-carcinoma)", d) else None)
        if lab and r["DDI_file"] in imgs:
            rows.append(dict(path=imgs[r["DDI_file"]], label=lab, source="DDI", group=FST_DDI.get(int(r["skin_tone"]), "?"), filipino=False))
    return pd.DataFrame(rows)

def load_ddi2():
    csv = find(CFG["input_root"], "final_ddi2*.csv")
    if not csv: return pd.DataFrame()
    meta = pd.read_csv(csv[0]); root = ds_root(csv[0])
    imgs = {Path(p).stem: p for p in find(root, "*.png") + find(root, "*.jp*g")}
    rows = []
    for _, r in meta.iterrows():
        g = str(r["diagnosis_general"]).strip()
        lab = "melanocytic_nevus" if g in DDI2_NEVUS else "suspicious_malignant" if g in DDI2_MALIGNANT else DDI2_OTHER.get(g)
        pid = str(r["photo_id"]).strip(); p = imgs.get(pid) or imgs.get(pid.replace("_cropped", ""))
        if lab and p:
            rows.append(dict(path=p, label=lab, source="DDI2", group=f"FST {r['fitzpatrick_skin_type']}",
                             filipino="Filipino" in str(r["self_described_ethnic_background"])))
    return pd.DataFrame(rows)

ext = pd.concat([d for d in [load_ddi(), load_ddi2()] if len(d)], ignore_index=True) if (find(CFG["input_root"], "ddi_metadata*.csv") or find(CFG["input_root"], "final_ddi2*.csv")) else pd.DataFrame()
ext_rows = []
if len(ext):
    ext["modality"] = "clinical"; ext["y"] = ext.label.map(CLASSES.index)
    with ThreadPoolExecutor(8) as ex: ext["cached"] = list(ex.map(cache_v2, ext.path, ext.modality))
    best = tf.keras.models.load_model(WORK / f"model_v2_seed{best_seed}.keras", compile=False)
    models = [("v2_best", best, T_best, tau_best)] + ([("v1_seed0_app_crop", v1, V1["T"], V1["tau"])] if v1 else [])
    for name, m, T, tau in models:
        pe = softmax(logits_of(m, ext.cached) / T, 1)
        ext[f"p_mal_{name}"] = pe[:, MAL]; ext[f"pred_{name}"] = pe.argmax(1)
        ext[f"tier_{name}"] = [triage(p, tau) for p in pe]
        for (src, grp), d in [((s, "all"), d) for s, d in ext.groupby("source")] + [((s, g), d) for (s, g), d in ext.groupby(["source", "group"])] + \
                             [((s, "self-identified Filipino"), d[d.filipino]) for s, d in ext.groupby("source")]:
            if len(d) < 10: continue
            two = d[d.y.isin([NEV, MAL])]; mal = d[d.y == MAL]
            ext_rows.append(dict(model=name, source=src, group=grp, n=len(d), n_malignant=len(mal),
                                 auc_malignant_vs_nevus=roc_auc_score(two.y == MAL, two[f"p_mal_{name}"]) if two.y.nunique() == 2 else np.nan,
                                 malignant_recall=float((mal[f"pred_{name}"] == MAL).mean()) if len(mal) else np.nan,
                                 malignant_urgent_plus=float(mal[f"tier_{name}"].isin(["urgent_referral", "emergency_referral"]).mean()) if len(mal) else np.nan,
                                 top1_accuracy=float((d[f"pred_{name}"] == d.y).mean())))
    ext.drop(columns=["cached"]).to_csv(OUT / "external_v1_v2_predictions.csv", index=False)
ext_table = pd.DataFrame(ext_rows); ext_table.to_csv(OUT / "external_v1_v2.csv", index=False)
print(ext_table.round(3).to_string())

res = pd.DataFrame(results); res.to_csv(OUT / "test_v1_v2.csv", index=False)
agg = res[res.model.str.startswith("v2_seed")].drop(columns="model").groupby("subset").agg(["mean", "std"])
agg.to_csv(OUT / "v2_across_seeds.csv")
key = ["accuracy", "f1_macro", "recall_macro", "auc_macro_ovr", "ece", "recall_tinea", "recall_suspicious_malignant",
       "malignant_self_manageable", "nevus_self_manageable"]
print(res[res.subset.isin(["all", "v1_sources", "SCIN", "FST_V-VI", "SCIN_FST_V-VI"])].set_index(["subset", "model"])[[k for k in key if k in res]].round(3).sort_index().to_string())

# %% [markdown]
# ## 9. Export the best v2 seed for the app (fp16 TFLite, two outputs) and check it against Keras

# %%
best = tf.keras.models.load_model(WORK / f"model_v2_seed{best_seed}.keras", compile=False)
two_out = tf.keras.Model(best.input, [best.get_layer("gap").input, best.output])
fixed_in = tf.keras.Input(shape=(IMG, IMG, 3), batch_size=1, name="image")
export_model = tf.keras.Model(fixed_in, two_out(fixed_in))
conv = tf.lite.TFLiteConverter.from_keras_model(export_model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]; conv.target_spec.supported_types = [tf.float16]
TFL = OUT / "tflite"; TFL.mkdir(exist_ok=True)
(TFL / "dermxplain_fp16.tflite").write_bytes(conv.convert())
dense_w, dense_b = best.get_layer("logits").get_weights()
json.dump(dict(classes=CLASSES, temperature=T_best, img_size=IMG, feature_shape=[7, 7, 960],
               dense_weights=dense_w.tolist(), dense_bias=dense_b.tolist(), nevus_malignant_refer=tau_best,
               version=f"{CFG['version']} ({time.strftime('%b %d, %Y')} · seed {best_seed} · fp16)",
               preprocessing="centre square -> 224 bilinear, raw 0-255 RGB"),
          open(TFL / "model_meta.json", "w"))

it = tf.lite.Interpreter(model_path=str(TFL / "dermxplain_fp16.tflite")); it.allocate_tensors()
inp = it.get_input_details()[0]; lo = sorted(it.get_output_details(), key=lambda d: len(d["shape"]))[0]
sample = test_df.sample(min(400, len(test_df)), random_state=0)
tfl = []
for p in sample.cached:
    x, _ = decode_eval(p, 0); it.set_tensor(inp["index"], x.numpy()[None].astype(np.float32)); it.invoke()
    tfl.append(it.get_tensor(lo["index"])[0])
kp = logits_of(best, sample.cached).argmax(1)
agree = float((np.array(tfl).argmax(1) == kp).mean())
print(f"fp16 TFLite vs Keras top-1 agreement on {len(sample)} test images: {agree:.4f}")
json.dump(dict(best_seed=best_seed, temperature=T_best, tau=tau_best, tflite_keras_agreement=agree,
               n_scin=int((corpus.source == "SCIN").sum())), open(OUT / "v2_summary.json", "w"), indent=2)
print("done: outputs in", OUT)
