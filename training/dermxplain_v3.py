# %% [markdown]
# # DermXplain model v3: distillation from a large teacher, full fine-tuning, balanced SCIN
#
# Run on Kaggle (GPU T4 x2, Internet ON) as a copy of "DermXplain V2", with the same inputs plus the
# OUTPUT of DermXplain V2 (for the v2 comparison). One cell:
#   !wget -q -O dermxplain_v3.py https://raw.githubusercontent.com/gabbyxiane/dermxplain/main/training/dermxplain_v3.py
#   %run dermxplain_v3.py
#
# What changes from v2 (training/dermxplain_v2.py), and why (v2 results, Dec 6):
# 1. SCIN eczema cap. SCIN added ~800 eczema photos (2/3 of SCIN); v2 lost eczema recall on the v1
#    sources (0.84 -> 0.63). SCIN atopic dermatitis is capped at CFG["scin_ad_cap"] TRAINING cases;
#    validation and test are untouched, so the test set is identical to v2's.
# 2. Knowledge distillation. An EfficientNetV2-S teacher (256 px, whole network fine-tuned, mixed
#    precision) is trained first; its softened outputs (T=2) are stored for every image. The MobileNetV3
#    student learns from 0.5 x hard labels (focal, class-weighted, label smoothing 0.1) + 0.5 x teacher.
#    The app model stays the same size and speed.
# 3. Student stage 2 fine-tunes the WHOLE backbone (v1/v2: from expanded_conv_9) with a cosine
#    learning-rate schedule and a short warm-up.
# 4. Stricter safety rule: the nevus->RHU threshold is tuned on validation for <= 1% of malignant
#    cases left self-manageable (v2: 2%, which gave 3.1% on test).
# 5. Everything logged: run_log.json (config, timings, counts), per-model metrics, v1 / v2 / teacher /
#    v3 on the same test set, SCIN, skin tone, DDI/DDI2, and label_audit_candidates.csv (images the
#    teacher and student both call confidently wrong) for the label-cleaning step.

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
    batch=32, lr1=1e-4, lr2=5e-5, lr2_min=1e-6, warmup_epochs=2, wd=1e-4, epochs1=15, epochs2=40, patience=8,
    focal_gamma=2.0, cutmix_p=0.5, label_smoothing=0.1,
    seeds=[int(s) for s in os.environ.get("DERMX_SEEDS", "0,1,2").split(",")],
    scin=True, scin_min_weight=0.5, scin_ad_cap=150, weights="imagenet", smoke_test=False,
    teacher="EfficientNetV2S", teacher_img=256, teacher_epochs1=3, teacher_epochs2=18, teacher_lr=1e-4,
    teacher_patience=5, kd_T=2.0, kd_alpha=0.5, tau_target=0.01,
    time_budget_h=11.0, version="v3.0",
)
CFG.update(json.loads(os.environ.get("DERMX_CFG", "{}")))
WORK = Path(CFG["work"]); WORK.mkdir(parents=True, exist_ok=True)
CACHE = Path(CFG.get("cache_dir", "/tmp/dermx_cache")); CACHE.mkdir(parents=True, exist_ok=True)   # not in /kaggle/working: keeps the saved output to models + results
OUT = WORK / "outputs_v3"; OUT.mkdir(exist_ok=True)
T0 = time.time()
RUN_LOG = dict(config=CFG, started=time.strftime("%Y-%m-%d %H:%M:%S"), events=[])
def log(event, **kw):
    """Print and keep a timestamped record of every step (saved to outputs_v3/run_log.json)."""
    kw = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in kw.items()}
    RUN_LOG["events"].append(dict(t_min=round((time.time() - T0) / 60, 1), event=event, **kw))
    print(f"[{(time.time() - T0) / 60:6.1f} min] {event}", kw if kw else "")
    json.dump(RUN_LOG, open(OUT / "run_log.json", "w"), indent=2, default=str)
print(tf.__version__, tf.config.list_physical_devices("GPU"), CFG["seeds"])
MIXED = "mixed_float16" if tf.config.list_physical_devices("GPU") else "float32"   # fp16 only helps on GPU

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
    ad_train_cases = scin[(scin.label == "atopic_dermatitis") & (scin.split == "train")].group.unique()
    if len(ad_train_cases) > CFG["scin_ad_cap"]:
        keep = set(np.random.default_rng(42).choice(ad_train_cases, CFG["scin_ad_cap"], replace=False))
        drop = (scin.label == "atopic_dermatitis") & (scin.split == "train") & ~scin.group.isin(keep)
        log("SCIN eczema cap", train_cases_before=len(ad_train_cases), kept=len(keep), images_dropped=int(drop.sum()))
        scin = scin[~drop].reset_index(drop=True)
    scin.drop(columns="scin_label").to_csv(OUT / "scin_manifest.csv", index=False)
    corpus = pd.concat([corpus, scin.drop(columns="scin_label")], ignore_index=True)

if CFG["smoke_test"]:
    corpus = pd.concat([g.sample(min(len(g), 30), random_state=0) for _, g in corpus.groupby(["label", "split"])], ignore_index=True)
corpus["y"] = corpus["label"].map(CLASSES.index)
assert corpus.groupby("group")["split"].nunique().max() == 1, "group leakage across splits"
print(pd.crosstab([corpus.source], [corpus.split])); print(pd.crosstab(corpus.label, corpus.split, margins=True))
pd.crosstab(corpus.label, [corpus.source, corpus.split]).to_csv(OUT / "class_split_counts_v3.csv")
log("corpus", images=len(corpus), by_split=corpus.split.value_counts().to_dict(),
    by_label=corpus.label.value_counts().to_dict(), scin_images=int((corpus.source == "SCIN").sum()))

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
corpus.to_csv(OUT / "manifest_v3.csv", index=False)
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

def decode_eval(path, y, size=IMG):   # the app: whole centre square -> 224
    return tf.image.resize(read(path), (size, size), antialias=True), y

def decode_train(path, y, size=IMG):
    img = read(path)
    s = tf.cast(tf.random.uniform([], 0.80, 1.0) * CACHE_SIDE, tf.int32)
    img = tf.image.random_crop(img, tf.stack([s, s, 3]))
    img = tf.image.resize(img, (size, size), antialias=True)
    return colour(img), y

def cutmix(images, labels, p):
    IMG_ = tf.shape(images)[1]
    b = tf.shape(images)[0]; idx = tf.random.shuffle(tf.range(b))
    lam = tf.random.uniform([], 0, 1); cut = tf.sqrt(1.0 - lam)
    ch = tf.cast(cut * tf.cast(IMG_, tf.float32), tf.int32)
    cy, cx = tf.random.uniform([], 0, IMG_, tf.int32), tf.random.uniform([], 0, IMG_, tf.int32)
    y1, y2 = tf.clip_by_value(cy - ch // 2, 0, IMG_), tf.clip_by_value(cy + ch // 2, 0, IMG_)
    x1, x2 = tf.clip_by_value(cx - ch // 2, 0, IMG_), tf.clip_by_value(cx + ch // 2, 0, IMG_)
    yy, xx = tf.meshgrid(tf.range(IMG_), tf.range(IMG_), indexing="ij")
    box = tf.cast((yy >= y1) & (yy < y2) & (xx >= x1) & (xx < x2), tf.float32)[None, :, :, None]
    area = tf.reduce_mean(box)
    mixed = (images * (1 - box) + tf.gather(images, idx) * box, labels * (1 - area) + tf.gather(labels, idx) * area)
    return tf.cond(tf.random.uniform([]) < p, lambda: mixed, lambda: (images, labels))

def targets(ys, soft=None):
    """Label rows: one-hot (6) + teacher probabilities (6; one-hot again when there is no teacher)."""
    hard = np.eye(NUM_CLASSES, dtype="float32")[np.asarray(ys)]
    return np.concatenate([hard, hard if soft is None else soft.astype("float32")], 1)

def make_ds(paths, ys, train, seed=0, soft=None, size=IMG):
    ds = tf.data.Dataset.from_tensor_slices((np.asarray(paths), targets(ys, soft)))
    if train: ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    dec = decode_train if train else decode_eval
    ds = ds.map(lambda p, y: dec(p, y, size), num_parallel_calls=tf.data.AUTOTUNE)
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
class AUC6(tf.keras.metrics.AUC):
    def update_state(self, y_true, y_pred, sample_weight=None):
        return super().update_state(y_true[:, :NUM_CLASSES], tf.nn.softmax(tf.cast(y_pred, tf.float32)), sample_weight)

def acc6(y_true, y_pred):
    return tf.keras.metrics.categorical_accuracy(y_true[:, :NUM_CLASSES], y_pred)

def kd_loss(alpha_w, gamma, smoothing, kd_alpha, T):
    """kd_alpha x class-weighted focal loss on smoothed hard labels + (1-kd_alpha) x T^2 KL(teacher || student)."""
    alpha_w = tf.constant(alpha_w)
    def loss(y_true, logits):
        logits = tf.cast(logits, tf.float32)
        hard = y_true[:, :NUM_CLASSES] * (1 - smoothing) + smoothing / NUM_CLASSES
        soft = y_true[:, NUM_CLASSES:]
        logp = tf.nn.log_softmax(logits); p = tf.exp(logp)
        focal = -tf.reduce_sum(alpha_w * hard * tf.pow(1.0 - p, gamma) * logp, axis=-1)
        if kd_alpha >= 1.0: return focal
        kl = tf.reduce_sum(soft * (tf.math.log(soft + 1e-8) - tf.nn.log_softmax(logits / T)), axis=-1) * T * T
        return kd_alpha * focal + (1 - kd_alpha) * kl
    return loss

def warmup_cosine(steps_per_epoch, epochs, peak, floor, warmup_epochs):
    total = steps_per_epoch * epochs
    warm = max(1, min(steps_per_epoch * warmup_epochs, total // 2))
    return tf.keras.optimizers.schedules.CosineDecay(floor, max(1, total - warm), alpha=floor / peak if peak else 0.0,
                                                     warmup_target=peak, warmup_steps=warm)

def build(arch, size):
    if arch == "MobileNetV3Large":
        base = tf.keras.applications.MobileNetV3Large(input_shape=(size, size, 3), include_top=False,
                                                      weights=CFG["weights"], include_preprocessing=True)
    else:
        base = getattr(tf.keras.applications, arch)(input_shape=(size, size, 3), include_top=False,
                                                    weights=CFG["weights"], include_preprocessing=True)
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = tf.keras.layers.Dropout(0.2)(x)
    return tf.keras.Model(base.input, tf.keras.layers.Dense(NUM_CLASSES, name="logits", dtype="float32")(x)), base

def compile_model(model, lr, kd_alpha):
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=CFG["wd"]),
                  loss=kd_loss(class_w, CFG["focal_gamma"], CFG["label_smoothing"], kd_alpha, CFG["kd_T"]),
                  metrics=[acc6, AUC6(name="auc", multi_label=True, num_labels=NUM_CLASSES)])

def fit_two_stage(name, arch, size, seed, soft_train=None, soft_val=None, kd_alpha=1.0,
                  epochs1=15, epochs2=40, lr1=1e-4, lr2=5e-5, patience=8):
    tf.keras.utils.set_random_seed(seed)
    model, base = build(arch, size)
    tr = make_ds(train_df.cached, train_df.y, True, seed, soft_train, size)
    va = make_ds(val_df.cached, val_df.y, False, 0, soft_val, size)
    if CFG["smoke_test"]: epochs1, epochs2 = 1, 1
    ckpt = str(WORK / f"model_{name}.keras")
    cbs = lambda extra=(): [tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=patience, restore_best_weights=True),
                            tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
                            tf.keras.callbacks.CSVLogger(str(OUT / f"history_{name}.csv"), append=True), *extra]
    base.trainable = False; compile_model(model, lr1, kd_alpha)
    h1 = model.fit(tr, validation_data=va, epochs=epochs1, verbose=2,
                   callbacks=cbs([tf.keras.callbacks.ReduceLROnPlateau("val_auc", mode="max", factor=0.5, patience=3, min_lr=1e-7)]))
    base.trainable = True
    for layer in base.layers:   # whole backbone; BatchNorm stays frozen
        if isinstance(layer, tf.keras.layers.BatchNormalization): layer.trainable = False
    steps = max(1, len(train_df) // CFG["batch"])
    compile_model(model, warmup_cosine(steps, epochs2, lr2, CFG["lr2_min"], CFG["warmup_epochs"]), kd_alpha)
    h2 = model.fit(tr, validation_data=va, epochs=epochs2, verbose=2, callbacks=cbs())
    model.save(ckpt)
    log(f"trained {name}", stage1_epochs=len(h1.history["loss"]), stage2_epochs=len(h2.history["loss"]),
        best_val_auc=max(h2.history["val_auc"] + h1.history["val_auc"]))
    return model

# %% [markdown]
# ## 6. Calibration, triage rule tuning (validation only), metrics

# %%
def logits_of(model, paths, size=IMG):
    return model.predict(make_ds(paths, np.zeros(len(paths), int), False, size=size), verbose=0)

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

def tune_tau(probs, y, target=CFG["tau_target"]):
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

# %% [markdown]
# ## 6b. Teacher (EfficientNetV2-S, 256 px, mixed precision) and its soft targets

# %%
results, seed_rows = [], []
TS = CFG["teacher_img"]
tf.keras.mixed_precision.set_global_policy(MIXED)
teacher = fit_two_stage("teacher", CFG["teacher"], TS, seed=0, kd_alpha=1.0,
                        epochs1=CFG["teacher_epochs1"], epochs2=CFG["teacher_epochs2"],
                        lr1=1e-3, lr2=CFG["teacher_lr"], patience=CFG["teacher_patience"])
tl = {k: logits_of(teacher, d.cached, TS).astype("float32") for k, d in [("train", train_df), ("val", val_df), ("test", test_df)]}
tf.keras.mixed_precision.set_global_policy("float32")
T_teacher = fit_temperature(tl["val"], val_df.y.values)
tp_teacher = softmax(tl["test"] / T_teacher, 1); vp_teacher = softmax(tl["val"] / T_teacher, 1)
tau_teacher = tune_tau(vp_teacher, val_df.y.values)
results += report("teacher", tp_teacher, test_df, tau_teacher)
for k, v in tl.items(): np.save(OUT / f"teacher_logits_{k}.npy", v)
soft = {k: softmax(v / CFG["kd_T"], 1) for k, v in tl.items()}
m_t = metrics(tp_teacher, test_df.y.values)
log("teacher done", temperature=T_teacher, test_accuracy=m_t["accuracy"], test_f1=m_t["f1_macro"], test_auc=m_t.get("auc_macro_ovr"))
tf.keras.backend.clear_session()

# %% [markdown]
# ## 6c. MobileNetV3-Large students, distilled (3 seeds unless the time budget runs out)

# %%
for seed in ([0] if CFG["smoke_test"] else CFG["seeds"]):
    if seed_rows and (time.time() - T0) / 3600 > CFG["time_budget_h"] - 2.2:
        log("time budget: remaining seeds skipped", seed=seed); break
    model = fit_two_stage(f"v3_seed{seed}", "MobileNetV3Large", IMG, seed, soft["train"], soft["val"],
                          kd_alpha=CFG["kd_alpha"], epochs1=CFG["epochs1"], epochs2=CFG["epochs2"],
                          lr1=CFG["lr1"], lr2=CFG["lr2"], patience=CFG["patience"])
    vl = logits_of(model, val_df.cached); T = fit_temperature(vl, val_df.y.values)
    vp = softmax(vl / T, 1); tau = tune_tau(vp, val_df.y.values)
    tp = softmax(logits_of(model, test_df.cached) / T, 1)
    np.save(OUT / f"val_probs_v3_seed{seed}.npy", vp); np.save(OUT / f"test_probs_v3_seed{seed}.npy", tp)
    val_auc = metrics(vp, val_df.y.values)["auc_macro_ovr"]
    seed_rows.append(dict(seed=seed, temperature=T, tau=tau, val_auc=val_auc))
    results += report(f"v3_seed{seed}", tp, test_df, tau)
    cm = confusion_matrix(test_df.y, tp.argmax(1), labels=range(NUM_CLASSES))
    json.dump(dict(seed=seed, temperature=T, tau=tau, val_auc=val_auc, confusion=cm.tolist(),
                   per_class=classification_report(test_df.y, tp.argmax(1), labels=range(NUM_CLASSES),
                                                   target_names=CLASSES, output_dict=True, zero_division=0)),
              open(OUT / f"metrics_v3_seed{seed}.json", "w"), indent=2, default=float)
    _r = pd.DataFrame(results); print(_r[_r.model == f"v3_seed{seed}"].round(3).to_string())
    m = metrics(tp, test_df.y.values)
    log(f"v3 seed {seed} done", val_auc=val_auc, tau=tau, test_accuracy=m["accuracy"], test_f1=m["f1_macro"],
        test_malignant_recall=m.get("recall_suspicious_malignant"), test_eczema_recall=m.get("recall_atopic_dermatitis"),
        malignant_self_manageable=triage_stats(tp, test_df.y.values, tau)["malignant_self_manageable"])
    tf.keras.backend.clear_session()

seeds_df = pd.DataFrame(seed_rows); seeds_df.to_csv(OUT / "v3_seeds.csv", index=False)
best_seed = int(seeds_df.loc[seeds_df.val_auc.idxmax(), "seed"])
T_best, tau_best = (float(seeds_df.loc[seeds_df.seed == best_seed, k].iloc[0]) for k in ["temperature", "tau"])
log("best v3 seed by validation AUC", seed=best_seed, temperature=T_best, tau=tau_best)

# %% [markdown]
# ## 6d. Label audit: training/validation images that teacher AND student call confidently wrong

# %%
best = tf.keras.models.load_model(WORK / f"model_v3_seed{best_seed}.keras", compile=False)
aud = pd.concat([train_df.assign(split="train"), val_df.assign(split="val")], ignore_index=True)
ps = softmax(logits_of(best, aud.cached) / T_best, 1)
pt = np.concatenate([softmax(tl["train"] / T_teacher, 1), softmax(tl["val"] / T_teacher, 1)])
wrong = (ps.argmax(1) != aud.y.values) & (pt.argmax(1) == ps.argmax(1)) & (ps.max(1) >= 0.9) & (pt.max(1) >= 0.9)
audit = aud[wrong].assign(predicted=[CLASSES[i] for i in ps.argmax(1)[wrong]], p_student=ps.max(1)[wrong], p_teacher=pt.max(1)[wrong])
audit[["path", "source", "label", "predicted", "p_student", "p_teacher", "split", "group"]].sort_values("p_student", ascending=False) \
    .to_csv(OUT / "label_audit_candidates.csv", index=False)
log("label audit", candidates=int(wrong.sum()), by_source=audit.source.value_counts().to_dict(),
    by_label=audit.label.value_counts().to_dict())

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

V2 = None
v2_seeds = find(CFG["input_root"], "v2_seeds.csv")
if v2_seeds:
    s2 = pd.read_csv(v2_seeds[0]); r2 = s2.loc[s2.val_auc.idxmax()]
    p2 = find(CFG["input_root"], f"model_v2_seed{int(r2.seed)}.keras")
    if p2:
        V2 = dict(model=tf.keras.models.load_model(p2[0], compile=False), T=float(r2.temperature), tau=float(r2.tau), seed=int(r2.seed))
        p_v2 = softmax(logits_of(V2["model"], test_df.cached) / V2["T"], 1)
        results += report("v2_best", p_v2, test_df, V2["tau"])
        np.save(OUT / "test_probs_v2_best.npy", p_v2)
log("baselines scored", v1=bool(v1_model_path), v2=bool(V2))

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
    models = [("v3_best", best, T_best, tau_best, IMG)] + ([("v1_seed0_app_crop", v1, V1["T"], V1["tau"], IMG)] if v1 else []) \
             + ([("v2_best", V2["model"], V2["T"], V2["tau"], IMG)] if V2 else [])
    tf.keras.mixed_precision.set_global_policy(MIXED)
    teacher = tf.keras.models.load_model(WORK / "model_teacher.keras", compile=False)
    tf.keras.mixed_precision.set_global_policy("float32")
    models.append(("teacher", teacher, T_teacher, tau_teacher, TS))
    for name, m, T, tau, size in models:
        pe = softmax(logits_of(m, ext.cached, size) / T, 1)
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
    ext.drop(columns=["cached"]).to_csv(OUT / "external_predictions.csv", index=False)
ext_table = pd.DataFrame(ext_rows); ext_table.to_csv(OUT / "external.csv", index=False)
print(ext_table.round(3).to_string())

res = pd.DataFrame(results); res.to_csv(OUT / "test_all_models.csv", index=False)
agg = res[res.model.str.startswith("v3_seed")].drop(columns="model").groupby("subset").agg(["mean", "std"])
agg.to_csv(OUT / "v3_across_seeds.csv")
key = ["accuracy", "f1_macro", "recall_macro", "auc_macro_ovr", "ece", "recall_tinea", "recall_suspicious_malignant",
       "malignant_self_manageable", "nevus_self_manageable"]
key += ["recall_atopic_dermatitis", "recall_psoriasis", "recall_scabies", "recall_melanocytic_nevus"]
cmp = res[res.subset.isin(["all", "v1_sources", "SCIN", "clinical", "FST_V-VI"])].set_index(["subset", "model"])[[k for k in key if k in res]].round(3).sort_index()
cmp.to_csv(OUT / "comparison_v1_v2_v3.csv"); print(cmp.to_string())

# %% [markdown]
# ## 9. Export the best v3 seed for the app (fp16 TFLite, two outputs) and check it against Keras

# %%
best = tf.keras.models.load_model(WORK / f"model_v3_seed{best_seed}.keras", compile=False)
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
               preprocessing="centre square -> 224 bilinear, raw 0-255 RGB",
               distilled_from=f"{CFG['teacher']} @ {CFG['teacher_img']} px"),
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
               n_scin=int((corpus.source == "SCIN").sum())), open(OUT / "v3_summary.json", "w"), indent=2)
log("export done", tflite_keras_agreement=agree, total_hours=round((time.time() - T0) / 3600, 2))
RUN_LOG["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
json.dump(RUN_LOG, open(OUT / "run_log.json", "w"), indent=2, default=str)
print("done: outputs in", OUT)
