# DermXplain - triage safety rule tuning (runs on Kaggle, CPU is enough).
#
# Problem (Dec 5 full run, seed 0): 67 of 805 malignant test cases were triaged "self-manageable",
# almost all because the model called them a nevus with >= 70% confidence.
# Rule tested: if the top class is nevus but P(malignant) >= tau, send the case to at least
# Prompt RHU consultation instead of self-manageable.
# tau is chosen on the VALIDATION split only, then reported once on the test split (no test-set tuning).
#
# Inputs attached to the notebook:
#   - the output of the "DermXplain pipeline" notebook (model_seed*.keras, outputs/manifest.csv, metrics_seed*.json)
#   - scabatlas (private dataset); the public sources are fetched with kagglehub as in the pipeline.
# Output: /kaggle/working/triage_tuning/ (val/test probabilities, threshold sweep, chosen tau, summary.json)

import glob, hashlib, json, os
from pathlib import Path
import numpy as np, pandas as pd, cv2, tensorflow as tf, keras

IMG = 224
CLASSES = ["scabies", "tinea", "atopic_dermatitis", "psoriasis", "melanocytic_nevus", "suspicious_malignant"]
NEV, MAL = 4, 5
OUT = Path("/kaggle/working/triage_tuning"); OUT.mkdir(parents=True, exist_ok=True)
CACHE = Path("/kaggle/working/cache224"); CACHE.mkdir(parents=True, exist_ok=True)

def find(pattern):
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True))
    if not hits: raise FileNotFoundError(f"{pattern} not found under /kaggle/input: attach the pipeline output")
    return hits[0]

# The manifest holds the original paths, mounted where kagglehub put them in the pipeline run.
import kagglehub
for slug in ["andrewmvd/isic-2019", "shubhamgoel27/dermnet", "asosenge/fitzpatrick17k", "gabxiane/scabatlas"]:
    try: print(slug, "->", kagglehub.dataset_download(slug))
    except Exception as e: print("WARNING", slug, e)

manifest = pd.read_csv(find("manifest.csv"))
df = manifest[manifest.split.isin(["val", "test"])].reset_index(drop=True)
print(df.split.value_counts())

# Same preprocessing as pipeline step 3 (cache) and step 4 (decode).
def dullrazor(img):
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
    df["cached"] = list(ex.map(cache_one, df["path"], df["modality"]))

def decode(path):
    img = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.cast(tf.image.resize(img, (IMG, IMG)), tf.float32)

def logits_for(model, paths):
    ds = tf.data.Dataset.from_tensor_slices(paths).map(decode).batch(64)
    return model.predict(ds, verbose=0)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

# Triage as in app/src/ml/triage.js, with the optional nevus rule.
def triage(p, tau=None):
    order = np.argsort(-p); a, b = p[order[0]], p[order[1]]; top = order[0]
    if a < 0.5 or a - b < 0.10: return "urgent_referral"
    if top == MAL: return "emergency_referral" if a >= 0.7 else "urgent_referral"
    if top == NEV:
        if tau is not None and p[MAL] >= tau: return "prompt_rhu"
        return "self_manageable" if a >= 0.7 else "prompt_rhu"
    return "prompt_rhu"

def rates(P, y, tau):
    t = np.array([triage(p, tau) for p in P])
    mal, nev = y == MAL, y == NEV
    return dict(
        tau=tau,
        malignant_self_manageable=float((t[mal] == "self_manageable").mean()),
        malignant_self_manageable_n=int((t[mal] == "self_manageable").sum()),
        malignant_seen_by_clinician=float((t[mal] != "self_manageable").mean()),
        nevus_self_manageable=float((t[nev] == "self_manageable").mean()),
        all_self_manageable=float((t == "self_manageable").mean()),
    )

TARGET = 0.02            # at most 2% of malignant validation cases left self-manageable
GRID = [None] + [round(x, 3) for x in np.arange(0.01, 0.301, 0.005)]
summary = []
for seed in [0, 1, 2]:
    model = keras.saving.load_model(find(f"model_seed{seed}.keras"), compile=False)
    T = json.load(open(find(f"metrics_seed{seed}.json")))["summary"]["temperature"]
    for split in ["val", "test"]:
        part = df[df.split == split]
        P = softmax(logits_for(model, part.cached.tolist()) / T)
        np.save(OUT / f"{split}_probs_seed{seed}.npy", P)
    yv = df[df.split == "val"].y.values; yt = df[df.split == "test"].y.values
    Pv = np.load(OUT / f"val_probs_seed{seed}.npy"); Pt = np.load(OUT / f"test_probs_seed{seed}.npy")
    try:   # consistency check against the probabilities the pipeline saved
        ref = np.load(find(f"test_probs_seed{seed}.npy"))
        print(f"seed {seed}: max |p - pipeline p| = {np.abs(ref - Pt).max():.4f}, top-1 agreement {(ref.argmax(1) == Pt.argmax(1)).mean():.4f}")
    except FileNotFoundError:
        pass
    sweep = pd.DataFrame([rates(Pv, yv, tau) for tau in GRID]); sweep.to_csv(OUT / f"sweep_val_seed{seed}.csv", index=False)
    ok = sweep[(sweep.tau.notna()) & (sweep.malignant_self_manageable <= TARGET)]
    tau = float(ok.tau.max()) if len(ok) else float(sweep.tau.dropna().min())   # largest tau that meets the target
    before, after = rates(Pt, yt, None), rates(Pt, yt, tau)
    row = dict(seed=seed, temperature=T, tau=tau,
               test_malignant_self_manageable_before=before["malignant_self_manageable"],
               test_malignant_self_manageable_after=after["malignant_self_manageable"],
               test_malignant_self_manageable_n_before=before["malignant_self_manageable_n"],
               test_malignant_self_manageable_n_after=after["malignant_self_manageable_n"],
               test_nevus_self_manageable_before=before["nevus_self_manageable"],
               test_nevus_self_manageable_after=after["nevus_self_manageable"])
    print(row); summary.append(row)

S = pd.DataFrame(summary); S.to_csv(OUT / "summary_by_seed.csv", index=False)
print(S.describe().T[["mean", "std"]])
json.dump(dict(target=TARGET, tau_seed0=float(S.loc[S.seed == 0, "tau"].iloc[0]),
               tau_mean=float(S.tau.mean()), by_seed=summary), open(OUT / "summary.json", "w"), indent=2)
import shutil; shutil.make_archive("/kaggle/working/triage_tuning", "zip", OUT)
print("Download /kaggle/working/triage_tuning.zip")
