# DermXplain v3.0 - re-tune the nevus safety threshold (tau) for the shipped seed. CPU only, ~1 min.
#
# Why: v3 seed 0 (chosen on validation AUC) left 13/805 malignant test cases "self-manageable"
# vs v1's 11/805. Its tau (0.025) was tuned for <= 1% on validation. Decision (Dec 7): keep seed 0
# and re-tune tau on VALIDATION ONLY with a stricter, pre-stated target of <= 0.5%, then report
# test once. No retraining; the model weights do not change.
#
# Input: attach the output of the "DermXplain V3" notebook (Add Input -> Your Work -> Notebooks).
# Output: /kaggle/working/retune/ (sweep_val.csv, sweep_test.csv, summary.json, external_retuned.csv,
#         model_meta.json = v3 meta with the new tau, ready for app/public/model/)

import glob, json
from pathlib import Path
import numpy as np, pandas as pd

CLASSES = ["scabies", "tinea", "atopic_dermatitis", "psoriasis", "melanocytic_nevus", "suspicious_malignant"]
NEV, MAL = 4, 5
SEED, OLD_TAU, TARGET = 0, 0.025, 0.005          # target fixed before looking at test
V1_TAU = 0.165
OUT = Path("/kaggle/working/retune"); OUT.mkdir(parents=True, exist_ok=True)

def find(name):
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits: raise FileNotFoundError(f"{name} not found: attach the DermXplain V3 output as an input")
    return hits[0]

def triage(p, tau):  # identical to dermxplain_v3.py and app/src/ml/triage.js
    o = np.argsort(p)[::-1]; c1, p1, p2 = CLASSES[o[0]], p[o[0]], p[o[1]]
    if p1 < 0.5 or (p1 - p2) < 0.10: return "urgent_referral"
    if c1 == "suspicious_malignant": return "emergency_referral" if p1 >= 0.7 else "urgent_referral"
    if c1 == "melanocytic_nevus":
        if p[MAL] >= tau: return "prompt_rhu"
        return "self_manageable" if p1 >= 0.7 else "prompt_rhu"
    return "prompt_rhu"

def stats(probs, y, tau):
    t = np.array([triage(p, tau) for p in probs]); mal, nev = y == MAL, y == NEV
    return dict(tau=tau,
                malignant_self_manageable=int((t[mal] == "self_manageable").sum()), n_malignant=int(mal.sum()),
                malignant_self_manageable_rate=float((t[mal] == "self_manageable").mean()),
                malignant_urgent_plus=float(np.isin(t[mal], ["urgent_referral", "emergency_referral"]).mean()),
                nevus_self_manageable=int((t[nev] == "self_manageable").sum()), n_nevus=int(nev.sum()),
                nevus_self_manageable_rate=float((t[nev] == "self_manageable").mean()),
                all_self_manageable_rate=float((t == "self_manageable").mean()))

man = pd.read_csv(find("manifest_v3.csv"))
y_val = man[man.split == "val"].label.map(CLASSES.index).values
y_test = man[man.split == "test"].label.map(CLASSES.index).values
vp = np.load(find(f"val_probs_v3_seed{SEED}.npy")); tp = np.load(find(f"test_probs_v3_seed{SEED}.npy"))
assert len(vp) == len(y_val) and len(tp) == len(y_test), (len(vp), len(y_val), len(tp), len(y_test))
v1_sources_test = (man[man.split == "test"].source != "SCIN").values

grid = np.round(np.arange(0.050, 0.0009, -0.001), 3)
sweep_val = pd.DataFrame([stats(vp, y_val, t) for t in grid]); sweep_val.to_csv(OUT / "sweep_val.csv", index=False)
ok = sweep_val[sweep_val.malignant_self_manageable_rate <= TARGET]
new_tau = float(ok.tau.max()) if len(ok) else float(grid.min())
print(f"validation: largest tau with <= {TARGET:.1%} malignant self-manageable = {new_tau}")
print(sweep_val[sweep_val.tau.isin([OLD_TAU, new_tau])].to_string(index=False))

# Test, reported once (both the full test set and the v1-sources subset used for v1 comparisons)
sweep_test = pd.DataFrame([stats(tp, y_test, t) for t in grid]); sweep_test.to_csv(OUT / "sweep_test.csv", index=False)
rows = []
for name, probs, tau in [("v3_seed0_old_tau", tp, OLD_TAU), ("v3_seed0_new_tau", tp, new_tau)]:
    for sub, m in [("all", np.ones(len(y_test), bool)), ("v1_sources", v1_sources_test)]:
        rows.append(dict(model=name, subset=sub, **stats(probs[m], y_test[m], tau)))
try:
    p1 = np.load(find("test_probs_v1_crop.npy"))
    for sub, m in [("all", np.ones(len(y_test), bool)), ("v1_sources", v1_sources_test)]:
        rows.append(dict(model="v1_app", subset=sub, **stats(p1[m], y_test[m], V1_TAU)))
except FileNotFoundError: print("v1 test probs not found; skipping v1 row")
test_tbl = pd.DataFrame(rows); test_tbl.to_csv(OUT / "test_triage.csv", index=False)
print(test_tbl.round(4).to_string(index=False))

# DDI / DDI2: a lower tau only moves "self_manageable" nevus calls with P(mal) >= new tau to prompt_rhu.
ext_tbl = None
try:
    ex = pd.read_csv(find("external_predictions.csv"))
    tier_new = np.where((ex.tier_v3_best == "self_manageable") & (ex.p_mal_v3_best >= new_tau), "prompt_rhu", ex.tier_v3_best)
    ex["tier_v3_new_tau"] = tier_new
    r = []
    for src, d in ex.groupby("source"):
        mal = d[d.y == MAL]
        for col in ["tier_v1_seed0_app_crop", "tier_v3_best", "tier_v3_new_tau"]:
            if col in d:
                r.append(dict(source=src, model=col.replace("tier_", ""), n_malignant=len(mal),
                              malignant_self_manageable=int((mal[col] == "self_manageable").sum()),
                              malignant_urgent_plus=float(mal[col].isin(["urgent_referral", "emergency_referral"]).mean()),
                              nevus_self_manageable=float((d[d.y == NEV][col] == "self_manageable").mean())))
    ext_tbl = pd.DataFrame(r); ext_tbl.to_csv(OUT / "external_retuned.csv", index=False)
    print(ext_tbl.round(3).to_string(index=False))
except FileNotFoundError: print("external_predictions.csv not found; skipping DDI")

meta = json.load(open(find("model_meta.json")))
meta["nevus_malignant_refer"] = new_tau
meta["nevus_malignant_refer_rule"] = f"largest tau with <= {TARGET:.1%} malignant self-manageable on validation (v3 seed {SEED})"
json.dump(meta, open(OUT / "model_meta.json", "w"))
json.dump(dict(seed=SEED, old_tau=OLD_TAU, new_tau=new_tau, target=TARGET,
               test=test_tbl.to_dict("records"), external=None if ext_tbl is None else ext_tbl.to_dict("records")),
          open(OUT / "summary.json", "w"), indent=2)
print("done:", sorted(p.name for p in OUT.iterdir()))
