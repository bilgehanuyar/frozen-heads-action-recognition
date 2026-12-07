"""Paired comparisons between heads (same dataset, encoder, split, seed, test videos).

For each comparison A - B the script reports:
  diff      mean over runs of (acc_A - acc_B), in accuracy points
  ci_low/ci_high  95% bootstrap CI: test videos are resampled (2000x, same resample for every run of a split),
            so the interval reflects test-set sampling as well as run-to-run variation
  runs_pos  number of paired runs in which A > B (out of n_runs)
  p_wilcoxon  Wilcoxon signed-rank on the run-level differences (only meaningful for n_runs = 9)
Comparisons: every head vs meanpool; transformer_pe vs transformer_nope; for ssv2t also on temporal/static classes.
Holm correction is applied within each (dataset, encoder) family of "vs meanpool" tests (CI-based decisions are
reported as is; p_holm is given for the Wilcoxon p-values).
"""
import argparse, glob, json, os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ap = argparse.ArgumentParser()
ap.add_argument("--exp", default="v1")
ap.add_argument("--root", default="/arf/scratch/buyar/var_action_recognition")
ap.add_argument("--B", type=int, default=2000)
a = ap.parse_args()
R = os.path.join(a.root, "runs", a.exp)
groups = json.load(open(os.path.join(a.root, "manifests", "ssv2t_groups.json")))
names = json.load(open(os.path.join(a.root, "manifests", "ssv2t_classes.json")))


def load(ds, enc, head, mode="clean"):
    out = {}
    for f in sorted(glob.glob(os.path.join(R, ds, enc, head, "*.npz"))):
        k = os.path.basename(f)[:-4]  # split1_seed0
        z = np.load(f)
        out[k] = (z["y"], (z[mode] == z["y"]).astype(np.float32))
    return out


def compare(ds, enc, hA, hB, subset=None, modeA="clean", modeB="clean", seed=0):
    A, Bd = load(ds, enc, hA, modeA), load(ds, enc, hB, modeB)
    keys = sorted(set(A) & set(Bd))
    if not keys:
        return None
    rng = np.random.default_rng(seed)
    splits = sorted({k.split("_")[0] for k in keys})
    y0 = {s: A[[k for k in keys if k.startswith(s)][0]][0] for s in splits}
    mask = {}
    for s in splits:
        m = np.ones_like(y0[s], dtype=bool)
        if subset:
            m = np.array([groups[names[i]] == subset for i in y0[s]])
        mask[s] = np.where(m)[0]
    run_d = np.array([100 * (A[k][1][mask[k.split('_')[0]]].mean() - Bd[k][1][mask[k.split('_')[0]]].mean()) for k in keys])
    boots = np.empty(a.B)
    for b in range(a.B):
        idx = {s: rng.choice(mask[s], size=len(mask[s]), replace=True) for s in splits}
        boots[b] = np.mean([100 * (A[k][1][idx[k.split('_')[0]]].mean() - Bd[k][1][idx[k.split('_')[0]]].mean()) for k in keys])
    p = wilcoxon(run_d).pvalue if len(keys) >= 6 and np.any(run_d != 0) else np.nan
    return dict(dataset=ds, encoder=enc, A=hA, B=hB, subset=subset or "all", n_runs=len(keys),
                diff=round(run_d.mean(), 2), ci_low=round(np.percentile(boots, 2.5), 2),
                ci_high=round(np.percentile(boots, 97.5), 2), runs_pos=int((run_d > 0).sum()), p_wilcoxon=p)


heads = ["bilstm", "transformer_pe", "transformer_nope", "tcn", "temporal_gcn", "simtopk_gcn_k3", "randomk_gcn_k3"]
rows = []
for ds in ("ucf101", "hmdb51", "ssv2t"):
    for enc in ("effnet_b3", "dinov3_vits16", "siglip2_b16", "vjepa2_vitl"):
        subsets = [None, "temporal", "static"] if ds == "ssv2t" else [None]
        for sub in subsets:
            fam = []
            for h in heads:
                r = compare(ds, enc, h, "meanpool", sub)
                if r:
                    fam.append(r)
            # Holm within family
            ps = [(i, r["p_wilcoxon"]) for i, r in enumerate(fam) if not np.isnan(r["p_wilcoxon"])]
            ps.sort(key=lambda t: t[1])
            m = len(ps)
            run_max = 0
            for rank, (i, p) in enumerate(ps):
                run_max = max(run_max, min(1.0, (m - rank) * p))
                fam[i]["p_holm"] = run_max
            rows += fam
            r = compare(ds, enc, "transformer_pe", "transformer_nope", sub)
            if r:
                rows.append(r)
df = pd.DataFrame(rows)
for c in ("p_wilcoxon", "p_holm"):
    if c in df:
        df[c] = df[c].astype(float).round(4)
df["ci_excludes_0"] = (df.ci_low > 0) | (df.ci_high < 0)
os.makedirs(os.path.join(a.root, "results"), exist_ok=True)
df.to_csv(os.path.join(a.root, "results", f"{a.exp}_paired_stats.csv"), index=False)
pd.set_option("display.width", 250, "display.max_rows", 500)
print(df.drop(columns=["p_wilcoxon"]).to_string(index=False))
