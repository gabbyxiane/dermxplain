# %% [markdown]
# # DermXplain - data assembly, training, calibration, evaluation, export
#
# Runs as a Kaggle notebook (GPU T4 x1 or P100). Each `# %%` block is one cell.
# Kaggle: File > Import Notebook > upload this .py, or paste cell by cell.
#
# Pipeline (maps to proposal Chapter 3):
#   1. Assemble the six-class corpus from public datasets         (Obj. 1)
#   2. pHash de-duplication + stratified group 80/10/10 split    (Obj. 1)
#   3. Cache 224x224 images; DullRazor on dermoscopic images      (Obj. 1)
#   4. Two-stage MobileNetV3-Large fine-tuning, weighted focal    (Obj. 2)
#   5. Temperature scaling on the validation split                (Obj. 2)
#   6. Test metrics, confusion matrix, per-modality/Fitzpatrick   (Obj. 4)
#   7. TFLite float16 + full-INT8 export and re-evaluation        (Obj. 3)
#   8. Closed-form Grad-CAM++ + IoU vs HAM10000 masks             (Obj. 5-6)
#   9. Expert-review case packet                                  (Obj. 6)

# %%
import os, re, json, glob, math, random, hashlib, shutil
from pathlib import Path
import numpy as np
import pandas as pd
import cv2
import tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, accuracy_score,
                             precision_recall_fscore_support)

CLASSES = ["scabies", "tinea", "atopic_dermatitis", "psoriasis",
           "melanocytic_nevus", "suspicious_malignant"]
NUM_CLASSES = len(CLASSES)
IMG = 224

CFG = dict(
    # --- dataset roots: edit to match the names Kaggle gives your attached datasets ---
    isic2019_root="/kaggle/input/isic-2019",
    ham_root="/kaggle/input/skin-cancer-mnist-ham10000",       # for lesion_id + masks
    ham_masks_root="/kaggle/input/ham1000-segmentation-and-classification",
    dermnet_root="/kaggle/input/dermnet",
    fitz_csv="/kaggle/input/fitzpatrick17k/fitzpatrick17k.csv",
    fitz_img_root="/kaggle/input/fitzpatrick17k",
    scabatlas_root="/kaggle/working/ext/scabatlas",          # fetched from Mendeley below
    skindiseasebd_root="/kaggle/working/ext/skindiseasebd",  # fetched from Mendeley below
    work="/kaggle/working",
    # --- training (proposal Table 8) ---
    batch=32, lr1=1e-4, lr2=1e-5, wd=1e-4,
    epochs1=15, epochs2=100, patience=10,
    unfreeze_from="expanded_conv_9",  # stage 2 unfreezes this block and everything after
    focal_gamma=2.0, cutmix_p=0.5,
    seeds=[0, 1, 2],
    # cap the dermoscopic majority classes so one epoch stays ~4 min on a T4;
    # class weights still handle the remaining imbalance. None = no cap.
    cap_per_class_dermoscopic=6000,
    smoke_test=False,   # True = 500 images, 1 epoch per stage, to check the pipeline end to end
    weights="imagenet",
)
CFG.update(json.loads(os.environ.get("DERMX_CFG", "{}")))   # optional overrides for local testing
WORK = Path(CFG["work"]); WORK.mkdir(parents=True, exist_ok=True)
CACHE = WORK / "cache224"; CACHE.mkdir(exist_ok=True)
OUT = WORK / "outputs"; OUT.mkdir(exist_ok=True)
print(tf.__version__, tf.config.list_physical_devices("GPU"))

def find(root, pattern):
    return sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))

# On Kaggle, attach every public dataset from code (no "Add Input" clicks needed).
KAGGLE_DATASETS = dict(
    isic2019_root="andrewmvd/isic-2019",                     # ISIC 2019 training set (includes HAM10000)
    ham_root="kmader/skin-cancer-mnist-ham10000",             # HAM10000_metadata.csv for lesion_id
    ham_masks_root="tschandl/ham10000-lesion-segmentations",  # lesion masks by P. Tschandl, for IoU
    dermnet_root="shubhamgoel27/dermnet",                     # DermNet, 23 folders
    fitz_img_root="asosenge/fitzpatrick17k",                  # Fitzpatrick17k images + CSV
)
if os.path.exists("/kaggle") and not os.environ.get("DERMX_CFG"):
    import kagglehub
    for key, slug in KAGGLE_DATASETS.items():
        CFG[key] = kagglehub.dataset_download(slug)
        print(f"{key:16s} {slug:42s} -> {CFG[key]}")
    CFG["fitz_csv"] = (find(CFG["fitz_img_root"], "fitzpatrick17k*.csv") or [""])[0]

# %% [markdown]
# ## 0. Fetch the two Mendeley datasets straight into Kaggle (needs Settings > Internet: On)
# ScabAtlas (CC BY 4.0, doi:10.17632/6scrcbtzbx.1): the whole archive; the loader skips its "Augmented" folders.
# SkinDiseaseBD (CC BY-NC 4.0, doi:10.17632/9ggd3shdr7.3): Raw_Images.zip only. The dataset's other
# zips are augmented copies of these ~197 photos, which would leak between train and test.

# %%
import urllib.request, zipfile
MENDELEY = {
    "scabatlas": "https://data.mendeley.com/public-files/datasets/6scrcbtzbx/files/c6ceaf0e-88df-4856-96cc-b4b655e3a228/file_downloaded",
    "skindiseasebd": "https://data.mendeley.com/public-files/datasets/9ggd3shdr7/files/74a5952a-a325-48bc-90e5-b61de0fc6e5e/file_downloaded",
}
def fetch_unzip(name, url):
    dest = Path(CFG["work"]) / "ext" / name
    if dest.exists() and any(dest.rglob("*.*")): return
    dest.mkdir(parents=True, exist_ok=True)
    zpath = dest.with_suffix(".zip")
    urllib.request.urlretrieve(url, zpath)
    with zipfile.ZipFile(zpath) as z: z.extractall(dest)
    for inner in list(dest.rglob("*.zip")):          # archives that contain zips
        with zipfile.ZipFile(inner) as z: z.extractall(inner.with_suffix(""))
        inner.unlink()
    zpath.unlink()
    print(name, "->", sum(1 for _ in dest.rglob("*.jp*g")) + sum(1 for _ in dest.rglob("*.png")), "images")
if not os.environ.get("DERMX_CFG"):
    for k, u in MENDELEY.items(): fetch_unzip(k, u)

# %% [markdown]
# ## 1. Assemble the corpus
# Every loader returns columns: path, label, source, modality, group, fitz.
# `group` keeps images of the same lesion (or duplicate photos) in one split.

# %%
def load_isic2019():
    gt_csv = find(CFG["isic2019_root"], "*GroundTruth*.csv")[0]
    gt = pd.read_csv(gt_csv)
    meta_csvs = find(CFG["isic2019_root"], "*Metadata*.csv")
    meta = pd.read_csv(meta_csvs[0]) if meta_csvs else pd.DataFrame(columns=["image"])
    imgs = {Path(p).stem: p for p in find(CFG["isic2019_root"], "ISIC_*.jpg")}
    rows = []
    for _, r in gt.iterrows():
        if r.get("NV", 0) == 1: lab = "melanocytic_nevus"
        elif r.get("MEL", 0) == 1 or r.get("BCC", 0) == 1 or r.get("SCC", 0) == 1:
            lab = "suspicious_malignant"
        else: continue                       # AK, BKL, DF, VASC, UNK are out of scope
        name = r["image"].replace("_downsampled", "")
        p = imgs.get(r["image"]) or imgs.get(name)
        if p: rows.append(dict(path=p, label=lab, source="ISIC2019", modality="dermoscopic",
                               image_id=name, fitz=np.nan))
    df = pd.DataFrame(rows)
    # lesion_id: from ISIC 2019 metadata, filled from HAM10000 metadata where missing
    lid = {}
    if "lesion_id" in meta.columns:
        lid.update({str(i).replace("_downsampled", ""): l for i, l in zip(meta["image"], meta["lesion_id"]) if isinstance(l, str)})
    ham_meta = find(CFG["ham_root"], "HAM10000_metadata*.csv")
    if ham_meta:
        hm = pd.read_csv(ham_meta[0])
        for i, l in zip(hm["image_id"], hm["lesion_id"]): lid.setdefault(i, l)
    df["group"] = [lid.get(i, i) for i in df["image_id"]]
    return df.drop(columns="image_id")

# DermNet folders mix diseases, so keep only files whose names name the target disease.
DERMNET_RULES = {
    "scabies": ("Scabies Lyme", r"scabies"),
    "tinea": ("Tinea Ringworm", r"tinea|ringworm"),
    "atopic_dermatitis": ("Atopic Dermatitis|Eczema Photos", r"atopic|eczema"),
    "psoriasis": ("Psoriasis", r"psoria"),
    "melanocytic_nevus": ("Melanoma Skin Cancer Nevi", r"nev(us|i)|mole"),
    "suspicious_malignant": ("Melanoma Skin Cancer Nevi|Actinic Keratosis Basal Cell",
                             r"melanoma|basal-cell|bcc|squamous|scc"),
}
DERMNET_EXCLUDE = r"halo|becker|sebaceous|spitz|congenital|blue-nev|dysplastic|epidermal|seborrheic|actinic|keratoacanth|bowen"

def load_dermnet():
    rows = []
    for p in find(CFG["dermnet_root"], "*.jp*g"):
        folder, fname = Path(p).parent.name, Path(p).name.lower()
        for lab, (fpat, npat) in DERMNET_RULES.items():
            if re.search(fpat, folder) and re.search(npat, fname) and not re.search(DERMNET_EXCLUDE, fname):
                rows.append(dict(path=p, label=lab, source="DermNet", modality="clinical", fitz=np.nan,
                                 # DermNet names photos "<disease>-<n>.jpg"; no patient id exists,
                                 # so pHash grouping below is the leakage control
                                 group="dn_" + fname)); break
    return pd.DataFrame(rows)

FITZ_RULES = [  # (regex on Fitzpatrick17k `label`, target class)
    (r"^scabies$", "scabies"),
    (r"tinea|dermatophyt", "tinea"),
    (r"atopic|^eczema", "atopic_dermatitis"),
    (r"^psoriasis$", "psoriasis"),
    (r"^melanocytic nev", "melanocytic_nevus"),
    (r"melanoma|basal cell carcinoma|squamous cell carcinoma", "suspicious_malignant"),
]

def load_fitzpatrick():
    if not os.path.exists(CFG["fitz_csv"]): print("Fitzpatrick17k CSV missing - skipped"); return pd.DataFrame()
    f = pd.read_csv(CFG["fitz_csv"])
    imgs = {}
    for p in find(CFG["fitz_img_root"], "*.jp*g") + find(CFG["fitz_img_root"], "*.png"):
        imgs[Path(p).stem] = p; imgs[Path(p).name] = p
    rows = []
    for _, r in f.iterrows():
        lab = next((c for pat, c in FITZ_RULES if re.search(pat, str(r["label"]))), None)
        alt = str(r.get("url_alphanum", ""))   # some mirrors name files after the source URL
        p = imgs.get(r["md5hash"]) or imgs.get(alt) or imgs.get(alt.rsplit(".", 1)[0])
        if lab and p:
            fz = r["fitzpatrick_scale"] if r["fitzpatrick_scale"] in range(1, 7) else np.nan
            rows.append(dict(path=p, label=lab, source="Fitzpatrick17k", modality="clinical",
                             fitz=fz, group="fz_" + r["md5hash"]))
    df = pd.DataFrame(rows)
    print("Fitzpatrick17k labels matched:\n", f[f["label"].str.contains("|".join(p for p, _ in FITZ_RULES), regex=True)]["label"].value_counts())
    return df

def load_folder_dataset(root, name, label_map, skip=r"augment"):
    rows = []
    for p in find(root, "*.jp*g") + find(root, "*.png"):
        if re.search(skip, p, re.I): continue   # use original images only
        parent = Path(p).parent.name.lower()
        lab = next((c for pat, c in label_map if re.search(pat, parent)), None)
        if lab: rows.append(dict(path=p, label=lab, source=name, modality="clinical", fitz=np.nan,
                                 group=f"{name}_{Path(p).stem}"))
    return pd.DataFrame(rows)

parts = [load_isic2019(), load_dermnet(), load_fitzpatrick()]
if os.path.exists(CFG["scabatlas_root"]):
    parts.append(load_folder_dataset(CFG["scabatlas_root"], "ScabAtlas", [(r"scabies", "scabies")]))
if os.path.exists(CFG["skindiseasebd_root"]):
    parts.append(load_folder_dataset(CFG["skindiseasebd_root"], "SkinDiseaseBD",
                                     [(r"scabies", "scabies"), (r"tinea|ringworm", "tinea"), (r"eczema", "atopic_dermatitis")]))
corpus = pd.concat([p for p in parts if len(p)], ignore_index=True)
print(pd.crosstab(corpus["label"], corpus["source"], margins=True))

# %% [markdown]
# ## 2. De-duplicate (perceptual hash), cap, and split 80/10/10 by group

# %%
def dhash(path, size=8):
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None: return None
    im = cv2.resize(im, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (im[:, 1:] > im[:, :-1]).flatten()
    return "".join("1" if b else "0" for b in bits)

clin = corpus["modality"] == "clinical"
corpus.loc[clin, "phash"] = [dhash(p) for p in corpus.loc[clin, "path"]]
corpus = corpus[~(clin & corpus["phash"].isna())]
# the same photo under two different labels is ambiguous: drop all copies
conflict = corpus[clin].groupby("phash")["label"].nunique()
bad = set(conflict[conflict > 1].index)
corpus = corpus[~corpus["phash"].isin(bad)]
# copies with the same label: keep one image, so the same photo cannot sit in train and test
corpus = pd.concat([corpus[corpus["modality"] == "dermoscopic"],
                    corpus[corpus["modality"] == "clinical"].drop_duplicates("phash")], ignore_index=True)
print(f"dropped {len(bad)} cross-label duplicate hashes")

if CFG["cap_per_class_dermoscopic"]:
    cap = CFG["cap_per_class_dermoscopic"]
    keep = []
    for lab, g in corpus.groupby("label"):
        derm = g[g["modality"] == "dermoscopic"]
        if len(derm) > cap:   # sample whole lesions so groups stay intact
            groups = derm["group"].drop_duplicates().sample(frac=1, random_state=0)
            n, chosen = 0, []
            for gr in groups:
                k = (derm["group"] == gr).sum()
                if n + k > cap: continue
                chosen.append(gr); n += k
            derm = derm[derm["group"].isin(chosen)]
        keep.append(pd.concat([derm, g[g["modality"] != "dermoscopic"]]))
    corpus = pd.concat(keep, ignore_index=True)

if CFG["smoke_test"]:
    corpus = pd.concat([g.sample(min(len(g), 84), random_state=0) for _, g in corpus.groupby("label")],
                       ignore_index=True)

corpus["y"] = corpus["label"].map(CLASSES.index)
sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
folds = np.zeros(len(corpus), int)
for k, (_, idx) in enumerate(sgkf.split(corpus, corpus["y"], corpus["group"])): folds[idx] = k
corpus["split"] = np.where(folds == 0, "test", np.where(folds == 1, "val", "train"))
assert corpus.groupby("group")["split"].nunique().max() == 1, "group leakage across splits"
split_table = pd.crosstab(corpus["label"], corpus["split"], margins=True)
print(split_table)
split_table.to_csv(OUT / "class_split_counts.csv")

# %% [markdown]
# ## 3. Cache 224x224 images (bilinear), DullRazor on dermoscopic images

# %%
def dullrazor(img):
    """Hair removal (Lee et al., 1997): black-hat morphology finds dark thin hairs, inpainting fills them."""
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(cv2.GaussianBlur(blackhat, (3, 3), 0), 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(img, mask, 1, cv2.INPAINT_TELEA)

def cache_one(path, modality):
    out = CACHE / (hashlib.md5(path.encode()).hexdigest() + ".jpg")
    if not out.exists():
        im = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (IMG * 2, IMG * 2), interpolation=cv2.INTER_LINEAR)
        if modality == "dermoscopic": im = dullrazor(im)
        im = cv2.resize(im, (IMG, IMG), interpolation=cv2.INTER_LINEAR)
        cv2.imwrite(str(out), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    return str(out)

from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(8) as ex:
    corpus["cached"] = list(ex.map(cache_one, corpus["path"], corpus["modality"]))
corpus.to_csv(OUT / "manifest.csv", index=False)   # full provenance of every image used

# %% [markdown]
# ## 4. tf.data pipeline: augmentation + CutMix

# %%
AUG = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal_and_vertical"),
    tf.keras.layers.RandomRotation(0.25, fill_mode="reflect"),           # +/-90 degrees
    tf.keras.layers.RandomZoom((-0.1, 0.1), fill_mode="reflect"),
    tf.keras.layers.RandomTranslation(0.1, 0.1, fill_mode="reflect"),
])

def decode(path, y):
    img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    img = tf.cast(tf.image.resize(img, (IMG, IMG)), tf.float32)   # 0-255; the model rescales internally
    return img, tf.one_hot(y, NUM_CLASSES)

def cutmix(images, labels, p):
    """Yun et al., 2019: paste a box from a shuffled partner; mix labels by box area."""
    b = tf.shape(images)[0]
    idx = tf.random.shuffle(tf.range(b))
    lam = tf.random.uniform([], 0, 1)
    cut = tf.sqrt(1.0 - lam)
    ch, cw = tf.cast(cut * IMG, tf.int32), tf.cast(cut * IMG, tf.int32)
    cy, cx = tf.random.uniform([], 0, IMG, tf.int32), tf.random.uniform([], 0, IMG, tf.int32)
    y1, y2 = tf.clip_by_value(cy - ch // 2, 0, IMG), tf.clip_by_value(cy + ch // 2, 0, IMG)
    x1, x2 = tf.clip_by_value(cx - cw // 2, 0, IMG), tf.clip_by_value(cx + cw // 2, 0, IMG)
    yy, xx = tf.meshgrid(tf.range(IMG), tf.range(IMG), indexing="ij")
    box = tf.cast((yy >= y1) & (yy < y2) & (xx >= x1) & (xx < x2), tf.float32)[None, :, :, None]
    area = tf.reduce_mean(box)
    mixed_img = images * (1 - box) + tf.gather(images, idx) * box
    mixed_lab = labels * (1 - area) + tf.gather(labels, idx) * area
    apply = tf.random.uniform([]) < p
    return tf.cond(apply, lambda: (mixed_img, mixed_lab), lambda: (images, labels))

def make_ds(df, train, seed=0):
    ds = tf.data.Dataset.from_tensor_slices((df["cached"].values, df["y"].values))
    if train: ds = ds.shuffle(len(df), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(decode, num_parallel_calls=tf.data.AUTOTUNE)
    if train:
        ds = ds.map(lambda x, y: (AUG(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(CFG["batch"], drop_remainder=train)
    if train:
        ds = ds.map(lambda x, y: cutmix(x, y, CFG["cutmix_p"]), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)

train_df, val_df, test_df = (corpus[corpus.split == s].reset_index(drop=True) for s in ["train", "val", "test"])
counts = train_df["y"].value_counts().reindex(range(NUM_CLASSES)).values
class_w = (counts.sum() / (NUM_CLASSES * counts)).astype("float32")   # inverse frequency
print("class weights:", dict(zip(CLASSES, class_w.round(3))))

# %% [markdown]
# ## 5. Model, loss, two-stage training

# %%
def weighted_focal_loss(alpha, gamma):
    """Class-weighted focal loss (Lin et al., 2017) on logits; works with CutMix soft labels."""
    alpha = tf.constant(alpha)
    def loss(y_true, logits):
        logp = tf.nn.log_softmax(logits)
        p = tf.exp(logp)
        return -tf.reduce_sum(alpha * y_true * tf.pow(1.0 - p, gamma) * logp, axis=-1)
    return loss

def build_model():
    base = tf.keras.applications.MobileNetV3Large(
        input_shape=(IMG, IMG, 3), include_top=False, weights=CFG["weights"],
        include_preprocessing=True)               # expects raw 0-255 RGB
    x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(base.output)
    x = tf.keras.layers.Dropout(0.2)(x)
    logits = tf.keras.layers.Dense(NUM_CLASSES, name="logits")(x)   # softmax applied after temperature scaling
    return tf.keras.Model(base.input, logits), base

def compile_model(model, lr):
    model.compile(
        optimizer=tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=CFG["wd"]),
        loss=weighted_focal_loss(class_w, CFG["focal_gamma"]),
        metrics=[tf.keras.metrics.CategoricalAccuracy(name="acc"),
                 tf.keras.metrics.AUC(name="auc", multi_label=True, num_labels=NUM_CLASSES, from_logits=True)])

def train_one(seed):
    tf.keras.utils.set_random_seed(seed)
    model, base = build_model()
    tr, va = make_ds(train_df, True, seed), make_ds(val_df, False)
    ep1 = 1 if CFG["smoke_test"] else CFG["epochs1"]
    ep2 = 1 if CFG["smoke_test"] else CFG["epochs2"]
    ckpt = str(WORK / f"model_seed{seed}.keras")
    cbs = lambda: [
        tf.keras.callbacks.EarlyStopping("val_auc", mode="max", patience=CFG["patience"], restore_best_weights=True),
        tf.keras.callbacks.ReduceLROnPlateau("val_auc", mode="max", factor=0.5, patience=4, min_lr=1e-7),
        tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_auc", mode="max", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(OUT / f"history_seed{seed}.csv"), append=True)]
    # Stage 1: frozen backbone, train the new head
    base.trainable = False
    compile_model(model, CFG["lr1"])
    model.fit(tr, validation_data=va, epochs=ep1, callbacks=cbs(), verbose=2)
    # Stage 2: unfreeze the upper blocks; BatchNorm stays frozen to protect pretrained statistics
    base.trainable = True
    unfreeze = False
    for layer in base.layers:
        if layer.name.startswith(CFG["unfreeze_from"]): unfreeze = True
        layer.trainable = unfreeze and not isinstance(layer, tf.keras.layers.BatchNormalization)
    compile_model(model, CFG["lr2"])
    model.fit(tr, validation_data=va, epochs=ep2, callbacks=cbs(), verbose=2)
    model.save(ckpt)
    return model

# %% [markdown]
# ## 6. Temperature scaling, metrics, triage

# %%
from scipy.optimize import minimize_scalar
from scipy.special import softmax, log_softmax
from scipy import stats

def predict_logits(model, df):
    return model.predict(make_ds(df, False), verbose=0)

def fit_temperature(logits, y):
    nll = lambda T: -log_softmax(logits / T, axis=1)[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)

def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    edges = np.linspace(0, 1, bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

INFLAMMATORY = {"scabies", "tinea", "atopic_dermatitis", "psoriasis"}
def triage(probs):
    """Proposal Table 10. Gaps the table leaves open are filled toward over-referral (marked *)."""
    order = np.argsort(probs)[::-1]
    c1, p1, p2 = CLASSES[order[0]], probs[order[0]], probs[order[1]]
    if p1 < 0.5 or (p1 - p2) < 0.10: return "urgent_referral"            # uncertain case
    if c1 == "suspicious_malignant": return "emergency_referral" if p1 >= 0.7 else "urgent_referral"
    if c1 == "melanocytic_nevus": return "self_manageable" if p1 >= 0.7 else "prompt_rhu"   # * 50-70%
    return "prompt_rhu"                                                   # * inflammatory 50-70% included

def metrics(probs, y):
    pred = probs.argmax(1)
    out = dict(accuracy=accuracy_score(y, pred))
    for avg in ["macro", "weighted"]:
        p, r, f, _ = precision_recall_fscore_support(y, pred, average=avg, zero_division=0)
        out.update({f"precision_{avg}": p, f"recall_{avg}": r, f"f1_{avg}": f})
    out["auc_macro_ovr"] = roc_auc_score(y, probs, multi_class="ovr", average="macro")
    out["auc_weighted_ovr"] = roc_auc_score(y, probs, multi_class="ovr", average="weighted")
    out["ece"] = ece(probs, y)
    return out

def evaluate(model, seed):
    T = fit_temperature(predict_logits(model, val_df), val_df["y"].values)
    logits = predict_logits(model, test_df)
    raw, cal = softmax(logits, 1), softmax(logits / T, 1)
    y = test_df["y"].values
    res = dict(seed=seed, temperature=T, ece_uncalibrated=ece(raw, y), **metrics(cal, y))
    report = classification_report(y, cal.argmax(1), target_names=CLASSES, output_dict=True, zero_division=0)
    per_auc = {c: roc_auc_score((y == i).astype(int), cal[:, i]) for i, c in enumerate(CLASSES)}
    # subgroup checks: modality shortcut and skin tone
    sub = {}
    for name, mask in [("dermoscopic", test_df.modality == "dermoscopic"), ("clinical", test_df.modality == "clinical"),
                       ("fitz_I-II", test_df.fitz.isin([1, 2])), ("fitz_III-IV", test_df.fitz.isin([3, 4])),
                       ("fitz_V-VI", test_df.fitz.isin([5, 6]))]:
        m = mask.values
        if m.sum() >= 20: sub[name] = dict(n=int(m.sum()), accuracy=accuracy_score(y[m], cal[m].argmax(1)))
    tiers = pd.Series([triage(p) for p in cal]).value_counts().to_dict()
    cm = confusion_matrix(y, cal.argmax(1), labels=range(NUM_CLASSES))
    json.dump(dict(summary=res, per_class=report, per_class_auc=per_auc, subgroups=sub, triage=tiers, confusion=cm.tolist()),
              open(OUT / f"metrics_seed{seed}.json", "w"), indent=2, default=float)
    np.save(OUT / f"test_probs_seed{seed}.npy", cal)
    return res, cm, T

# %%
all_res = []
for seed in ([0] if CFG["smoke_test"] else CFG["seeds"]):
    model = train_one(seed)
    res, cm, T = evaluate(model, seed)
    all_res.append(res); print(res)

summary = pd.DataFrame(all_res)
agg = summary.drop(columns="seed").agg(["mean", "std"]).T
n = len(summary)
if n > 1:
    h = stats.t.ppf(0.975, n - 1) * agg["std"] / math.sqrt(n)
    agg["ci95_low"], agg["ci95_high"] = agg["mean"] - h, agg["mean"] + h
agg.to_csv(OUT / "metrics_across_seeds.csv"); print(agg)

# %%
import matplotlib.pyplot as plt, seaborn as sns
best_seed = int(summary.loc[summary["auc_macro_ovr"].idxmax(), "seed"])
best = tf.keras.models.load_model(WORK / f"model_seed{best_seed}.keras", compile=False)
T_best = float(summary.loc[summary.seed == best_seed, "temperature"].iloc[0])
cm = np.array(json.load(open(OUT / f"metrics_seed{best_seed}.json"))["confusion"])
plt.figure(figsize=(7, 6))
sns.heatmap(cm / cm.sum(1, keepdims=True), annot=cm, fmt="d", cmap="Blues",
            xticklabels=CLASSES, yticklabels=CLASSES, cbar=False)
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title(f"Confusion matrix (seed {best_seed}, test set)")
plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=200)

# %% [markdown]
# ## 6b. External skin-tone test: DDI and DDI2 (Stanford AIMI, never used for training)
# Clinical (non-dermoscopic), biopsy-confirmed photos. They cover two of our classes (nevus, malignant),
# so the main numbers are: AUC for malignant vs nevus, malignant recall, and the share of malignant
# cases that triage sends to urgent or emergency referral, per skin-tone group. DDI2 is all Asian
# patients, 22 of them self-identified Filipino. Private Kaggle datasets: attached by slug below.

# %%
EXTERNAL = CFG.get("external", dict(ddi="gabxiane/ddi-stanford", ddi2="gabxiane/ddi2-stanford"))
FST_DDI = {12: "FST I-II", 34: "FST III-IV", 56: "FST V-VI"}
DDI2_NEVUS = {"Benign nevus", "Benign acral nevus", "Irritated benign nevus", "Inflamed benign nevus"}
DDI2_MALIGNANT = {"Squamous cell carcinoma", "Basal cell carcinoma", "Melanoma"}
DDI2_OTHER = {"Psoriasis": "psoriasis", "Atopic dermatitis": "atopic_dermatitis", "Tinea corporis": "tinea"}

def ext_root(slug):
    if os.path.isdir(slug): return slug      # local folder (testing)
    try:
        import kagglehub
        return kagglehub.dataset_download(slug)
    except Exception as e:
        print(f"{slug}: not available ({e})"); return None

def load_ddi(root):
    meta = pd.read_csv(find(root, "ddi_metadata*.csv")[0])
    imgs = {Path(p).name: p for p in find(root, "*.png") + find(root, "*.jp*g")}
    rows = []
    for _, r in meta.iterrows():
        d = str(r["disease"])
        if d == "melanocytic-nevi": lab = "melanocytic_nevus"
        elif re.match(r"(melanoma|basal-cell-carcinoma|squamous-cell-carcinoma)", d): lab = "suspicious_malignant"
        else: continue      # DDI's other benign conditions are outside the six classes
        if r["DDI_file"] in imgs:
            rows.append(dict(path=imgs[r["DDI_file"]], label=lab, diagnosis=d, source="DDI",
                             group=FST_DDI.get(int(r["skin_tone"]), "unknown"), filipino=False))
    return pd.DataFrame(rows)

def load_ddi2(root):
    meta = pd.read_csv(find(root, "final_ddi2*.csv")[0])
    imgs = {}
    for p in find(root, "*.png") + find(root, "*.jp*g"):
        imgs[Path(p).stem] = p
    rows = []
    for _, r in meta.iterrows():
        g = str(r["diagnosis_general"]).strip()
        lab = ("melanocytic_nevus" if g in DDI2_NEVUS else "suspicious_malignant" if g in DDI2_MALIGNANT
               else DDI2_OTHER.get(g))
        if lab is None: continue
        pid = str(r["photo_id"]).strip()
        p = imgs.get(pid) or imgs.get(pid.replace("_cropped", ""))
        if p:
            fst = str(r["fitzpatrick_skin_type"])
            rows.append(dict(path=p, label=lab, diagnosis=g, source="DDI2", group=f"FST {fst}",
                             filipino="Filipino" in str(r["self_described_ethnic_background"])))
    out = pd.DataFrame(rows)
    print(f"DDI2: {len(out)} of the in-scope rows matched an image file")
    return out

ext_parts = []
r1, r2 = ext_root(EXTERNAL["ddi"]), ext_root(EXTERNAL["ddi2"])
if r1: ext_parts.append(load_ddi(r1))
if r2: ext_parts.append(load_ddi2(r2))
ext = pd.concat(ext_parts, ignore_index=True) if ext_parts else pd.DataFrame()

if len(ext):
    ext["modality"] = "clinical"
    with ThreadPoolExecutor(8) as ex:
        ext["cached"] = list(ex.map(cache_one, ext["path"], ext["modality"]))
    ext["y"] = ext["label"].map(CLASSES.index)
    pe = softmax(predict_logits(best, ext) / T_best, 1)
    ext["pred"] = [CLASSES[i] for i in pe.argmax(1)]
    ext["p_malignant"] = pe[:, CLASSES.index("suspicious_malignant")]
    ext["tier"] = [triage(p) for p in pe]
    ext.drop(columns=["cached"]).to_csv(OUT / "external_ddi_predictions.csv", index=False)

    def ext_summary(df):
        two = df[df.label.isin(["melanocytic_nevus", "suspicious_malignant"])]
        mal = two[two.label == "suspicious_malignant"]
        out = dict(n=len(df), n_nevus=int((two.label == "melanocytic_nevus").sum()), n_malignant=len(mal),
                   top1_accuracy=float((df.pred == df.label).mean()))
        if two.label.nunique() == 2:
            out["auc_malignant_vs_nevus"] = float(roc_auc_score(two.label == "suspicious_malignant", two.p_malignant))
        if len(mal):
            out["malignant_recall"] = float((mal.pred == "suspicious_malignant").mean())
            out["malignant_referred_urgent_or_emergency"] = float(mal.tier.isin(["urgent_referral", "emergency_referral"]).mean())
        return out

    rows = []
    for src, d in ext.groupby("source"):
        rows.append(dict(source=src, group="all", **ext_summary(d)))
        for grp, dg in d.groupby("group"):
            if len(dg) >= 10: rows.append(dict(source=src, group=grp, **ext_summary(dg)))
        if d.filipino.any():
            rows.append(dict(source=src, group="self-identified Filipino", **ext_summary(d[d.filipino])))
    ext_table = pd.DataFrame(rows)
    ext_table.to_csv(OUT / "external_skin_tone_results.csv", index=False)
    print(ext_table.round(3).to_string())
else:
    print("No external test sets attached; skipping 6b.")

# %% [markdown]
# ## 7. TFLite export: two outputs (feature map, logits) for on-device Grad-CAM++

# %%
base_out = best.get_layer("gap").input              # 7x7x960 last conv feature map
two_out = tf.keras.Model(best.input, [base_out, best.output])
# Fixed batch of 1: LiteRT.js needs static shapes, and the phone analyses one photo at a time.
fixed_in = tf.keras.Input(shape=(IMG, IMG, 3), batch_size=1, name="image")
export_model = tf.keras.Model(fixed_in, two_out(fixed_in))
rep_paths = val_df.sample(min(300, len(val_df)), random_state=0)["cached"].tolist()
def rep_data():
    for p in rep_paths:
        img, _ = decode(p, 0)
        yield [img[None]]

def convert(int8):
    conv = tf.lite.TFLiteConverter.from_keras_model(export_model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    if int8:
        conv.representative_dataset = rep_data
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.uint8         # raw camera pixels go straight in
    else:
        conv.target_spec.supported_types = [tf.float16]
    return conv.convert()

TFL = OUT / "tflite"; TFL.mkdir(exist_ok=True)
(TFL / "dermxplain_int8.tflite").write_bytes(convert(True))
(TFL / "dermxplain_fp16.tflite").write_bytes(convert(False))

dense_w, dense_b = best.get_layer("logits").get_weights()
json.dump(dict(classes=CLASSES, temperature=T_best, img_size=IMG,
               feature_shape=list(base_out.shape[1:]),
               dense_weights=dense_w.tolist(), dense_bias=dense_b.tolist()),
          open(TFL / "model_meta.json", "w"))

def tflite_eval(path, df):
    it = tf.lite.Interpreter(model_path=str(path)); it.allocate_tensors()
    inp = it.get_input_details()[0]
    outs = sorted(it.get_output_details(), key=lambda d: len(d["shape"]))  # logits (2-D) first
    logits = []
    for p in df["cached"]:
        img, _ = decode(p, 0)
        x = img.numpy()[None].astype(inp["dtype"])
        it.set_tensor(inp["index"], x); it.invoke()
        o = outs[0]; v = it.get_tensor(o["index"]).astype(np.float32)
        if o["dtype"] != np.float32:
            s, z = o["quantization"]; v = (v - z) * s
        logits.append(v[0])
    return softmax(np.array(logits) / T_best, 1)

y = test_df["y"].values
keras_probs = softmax(predict_logits(best, test_df) / T_best, 1)
size = {k: os.path.getsize(TFL / f"dermxplain_{k}.tflite") / 1e6 for k in ["int8", "fp16"]}
quant = {"keras_fp32": metrics(keras_probs, y)}
for k in ["int8", "fp16"]:
    pr = tflite_eval(TFL / f"dermxplain_{k}.tflite", test_df)
    quant[k] = metrics(pr, y)
    quant[k]["malignant_recall"] = float(((pr.argmax(1) == 5) & (y == 5)).sum() / max((y == 5).sum(), 1))
    quant[k]["size_mb"] = size[k]
quant["keras_fp32"]["malignant_recall"] = float(((keras_probs.argmax(1) == 5) & (y == 5)).sum() / max((y == 5).sum(), 1))
pd.DataFrame(quant).T.to_csv(OUT / "quantization_comparison.csv"); print(pd.DataFrame(quant).T)

# %% [markdown]
# ## 8. Grad-CAM++ (closed form for a GAP -> Dense head) and IoU
# For logits S_c = sum_k w_kc * mean_ij(A_ij^k) + b_c, the gradient dS_c/dA_ij^k = w_kc / Z is the same
# at every cell. With the exponential score of Chattopadhay et al. (2018), the higher-order terms are
# powers of that gradient, which gives alpha_k = 1 / (2 + g_k * sum_ab A_ab^k). The browser uses the same formula.

# %%
def gradcampp_closed_form(feats, w, c):
    """feats: (H, W, K) feature map; w: (K, C) dense weights; returns an (H, W) map scaled to [0, 1]."""
    Z = feats.shape[0] * feats.shape[1]
    g = w[:, c] / Z
    denom = 2.0 + g * feats.sum((0, 1))
    alpha = np.where(np.abs(denom) > 1e-8, 1.0 / denom, 0.0)
    weights = alpha * np.maximum(g, 0)
    cam = np.maximum((feats * weights).sum(-1), 0)
    return cam / cam.max() if cam.max() > 0 else cam

def gradcampp_autodiff(model_fm, img, c):
    """Reference Grad-CAM++ with GradientTape (exp score, eq. 19 of Chattopadhay et al.) for validation."""
    with tf.GradientTape() as t3:
        with tf.GradientTape() as t2:
            with tf.GradientTape() as t1:
                A, logits = model_fm(img[None], training=False)
                t1.watch(A); t2.watch(A); t3.watch(A)
                S = logits[0, c]
            g1 = t1.gradient(S, A)
    # S is linear in A, so second and third derivatives of S vanish; Grad-CAM++ uses exp(S), whose
    # k-th derivative is exp(S) * g1^k. Implement eq. 19 directly from g1.
    A, g = A[0].numpy(), g1[0].numpy()
    num = g ** 2
    den = 2 * g ** 2 + A.sum((0, 1), keepdims=True) * g ** 3
    alpha = np.where(den != 0, num / np.where(den != 0, den, 1), 0)
    w = (alpha * np.maximum(g, 0)).sum((0, 1))
    cam = np.maximum((A * w).sum(-1), 0)
    return cam / cam.max() if cam.max() > 0 else cam

fm_model = tf.keras.Model(best.input, [base_out, best.output])
check = []
for p in test_df.sample(min(50, len(test_df)), random_state=1)["cached"]:
    img, _ = decode(p, 0)
    A, lg = fm_model(img[None], training=False)
    c = int(np.argmax(lg[0]))
    a = gradcampp_closed_form(A[0].numpy(), dense_w, c)
    b = gradcampp_autodiff(fm_model, img, c)
    check.append(np.corrcoef(a.ravel(), b.ravel())[0, 1] if a.std() > 0 and b.std() > 0 else 1.0)
print("closed-form vs autodiff Grad-CAM++ correlation: min %.5f mean %.5f" % (np.min(check), np.mean(check)))

def upsample(cam): return cv2.resize(cam.astype(np.float32), (IMG, IMG), interpolation=cv2.INTER_LINEAR)

# IoU against HAM10000 lesion masks, test images of the dermoscopic classes that have a mask
masks = {Path(m).stem.replace("_segmentation", ""): m for m in find(CFG["ham_masks_root"], "*_segmentation.png")}
iou_rows = []
for _, r in test_df[test_df.source == "ISIC2019"].iterrows():
    key = Path(r["path"]).stem.replace("_downsampled", "")
    if key not in masks: continue
    img, _ = decode(r["cached"], 0)
    A, lg = fm_model(img[None], training=False)
    cam = upsample(gradcampp_closed_form(A[0].numpy(), dense_w, int(r["y"])))   # explain the true class
    gt = cv2.resize(cv2.imread(masks[key], 0), (IMG, IMG), interpolation=cv2.INTER_NEAREST) > 127
    row = dict(image=key, label=r["label"])
    for thr in [0.3, 0.5, 0.7]:
        pr = cam >= thr
        row[f"iou@{thr}"] = (pr & gt).sum() / max((pr | gt).sum(), 1)
    top = cam >= np.quantile(cam, 1 - gt.mean())          # same area as the lesion
    row["iou@lesion_area"] = (top & gt).sum() / max((top | gt).sum(), 1)
    row["pointing_game"] = bool(gt.ravel()[cam.argmax()])  # does the hottest pixel land on the lesion?
    iou_rows.append(row)
iou = pd.DataFrame(iou_rows)
if len(iou):
    iou.to_csv(OUT / "gradcampp_iou.csv", index=False)
    print(iou.groupby("label").mean(numeric_only=True)); print("n =", len(iou))

# %% [markdown]
# ## 9. Expert-review packet: 4 cases per class, half high and half low confidence

# %%
def jet_overlay(img, cam, alpha=0.45):
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[:, :, ::-1]
    return (img * (1 - alpha) + heat * alpha).astype(np.uint8)

PK = OUT / "expert_packet"; PK.mkdir(exist_ok=True)
probs = np.load(OUT / f"test_probs_seed{best_seed}.npy")
rows = []
rng = np.random.default_rng(0)
for ci, cname in enumerate(CLASSES):
    idx = np.where(test_df["y"].values == ci)[0]
    if not len(idx): continue
    conf = probs[idx].max(1)
    hi, lo = idx[conf >= np.median(conf)], idx[conf < np.median(conf)]
    pick = list(rng.choice(hi, min(2, len(hi)), replace=False)) + list(rng.choice(lo, min(2, len(lo)), replace=False))
    for i in pick:
        r = test_df.iloc[i]; img, _ = decode(r["cached"], 0)
        A, _ = fm_model(img[None], training=False)
        pred = int(probs[i].argmax())
        cam = upsample(gradcampp_closed_form(A[0].numpy(), dense_w, pred))
        case = f"case_{len(rows) + 1:02d}"
        im = img.numpy().astype(np.uint8)
        cv2.imwrite(str(PK / f"{case}_image.jpg"), im[:, :, ::-1])
        cv2.imwrite(str(PK / f"{case}_heatmap.jpg"), jet_overlay(im, cam)[:, :, ::-1])
        top3 = np.argsort(probs[i])[::-1][:3]
        rows.append(dict(case=case, true_label=cname,
                         top1=CLASSES[top3[0]], top1_conf=round(float(probs[i][top3[0]]), 3),
                         top2=CLASSES[top3[1]], top2_conf=round(float(probs[i][top3[1]]), 3),
                         top3=CLASSES[top3[2]], top3_conf=round(float(probs[i][top3[2]]), 3),
                         triage_tier=triage(probs[i]),
                         plausibility_1to4="", heatmap_relevance_1to4="", trust_1to4="",
                         clinician_tier="", comments=""))
pd.DataFrame(rows).to_csv(PK / "expert_review_sheet.csv", index=False)
# the reviewer sees true_label only after rating; hide that column in the sheet you send

# %%
shutil.make_archive(str(WORK / "dermxplain_outputs"), "zip", OUT)
print("Download /kaggle/working/dermxplain_outputs.zip (metrics, tflite, packet, manifest)")
