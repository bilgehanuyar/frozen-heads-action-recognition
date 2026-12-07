"""Collect run results into one CSV and print summary tables.

results/<exp>_runs.csv     one row per run (dataset, split, encoder, head, seed, metrics)
results/<exp>_summary.csv  mean / SD over all split x seed runs per dataset x encoder x head
For ssv2t, accuracy is also computed separately on temporal and static classes (from saved predictions).
"""
import argparse, glob, json, os
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--root", default="/arf/scratch/buyar/var_action_recognition")
a = ap.parse_args()

groups = json.load(open(os.path.join(a.root, "manifests", "ssv2t_groups.json")))
cls_names = {}
rows = []
for f in sorted(glob.glob(os.path.join(a.root, "runs", a.exp, "*", "*", "*", "*.json"))):
    r = json.load(open(f))
    r.pop("history", None)
    if r["dataset"] == "ssv2t":
        if "ssv2t" not in cls_names:
            cls_names["ssv2t"] = json.load(open(os.path.join(a.root, "manifests", "ssv2t_classes.json")))
        names = cls_names["ssv2t"]
        z = np.load(f[:-5] + ".npz")
        y = z["y"]
        is_t = np.array([groups[names[i]] == "temporal" for i in y])
        for mode in ("clean", "shuffled", "reversed"):
            p = z[mode]
            r[f"acc_temporal_{mode}"] = round(100 * (p[is_t] == y[is_t]).mean(), 2)
            r[f"acc_static_{mode}"] = round(100 * (p[~is_t] == y[~is_t]).mean(), 2)
    rows.append(r)
df = pd.DataFrame(rows)
os.makedirs(os.path.join(a.root, "results"), exist_ok=True)
df.to_csv(os.path.join(a.root, "results", f"{a.exp}_runs.csv"), index=False)
metrics = [c for c in df.columns if c.startswith(("test_acc", "acc_temporal", "acc_static", "test_macro"))]
g = df.groupby(["dataset", "encoder", "head"])
s = g[metrics].agg(["mean", "std"]).round(2)
s.columns = [f"{m}_{k}" for m, k in s.columns]
s["n_runs"] = g.size()
s.reset_index().to_csv(os.path.join(a.root, "results", f"{a.exp}_summary.csv"), index=False)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 500)
for ds, d in s.reset_index().groupby("dataset"):
    cols = ["encoder", "head", "n_runs", "test_acc_clean_mean", "test_acc_clean_std",
            "test_acc_shuffled_mean", "test_acc_reversed_mean"]
    if ds == "ssv2t":
        cols += ["acc_temporal_clean_mean", "acc_static_clean_mean", "acc_temporal_reversed_mean"]
    print(f"\n== {ds}")
    print(d[cols].to_string(index=False))
