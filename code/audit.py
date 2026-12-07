"""Completeness / sanity audit of experiment v1."""
import glob, json, os, sys, collections
import numpy as np, pandas as pd
P = "/arf/scratch/buyar/var_action_recognition"
exp = sys.argv[1] if len(sys.argv) > 1 else "v1"
ENC = ["effnet_b3", "dinov3_vits16", "siglip2_b16", "vjepa2_vitl"]
HEADS = ["meanpool", "bilstm", "transformer_pe", "transformer_nope", "tcn", "temporal_gcn", "simtopk_gcn_k3", "randomk_gcn_k3"]
exp_runs = {"ucf101": [f"split{s}_seed{k}" for s in (1, 2, 3) for k in (0, 1, 2)],
            "hmdb51": [f"split{s}_seed{k}" for s in (1, 2, 3) for k in (0, 1, 2)],
            "ssv2t": [f"split1_seed{k}" for k in (0, 1, 2)]}
print("== 1. eksik / fazla kosular")
miss, tot = [], 0
for ds, keys in exp_runs.items():
    for e in ENC:
        for h in HEADS:
            for k in keys:
                tot += 1
                f = f"{P}/runs/{exp}/{ds}/{e}/{h}/{k}"
                if not (os.path.exists(f + ".json") and os.path.exists(f + ".npz")):
                    miss.append(f"{ds}/{e}/{h}/{k}")
print("beklenen", tot, "eksik", len(miss), miss[:10])
rows = [json.load(open(f)) for f in glob.glob(f"{P}/runs/{exp}/*/*/*/*.json")]
df = pd.DataFrame(rows)
print("== 2. NaN / imkansiz degerler")
for c in ["test_acc_clean", "test_acc_shuffled", "test_acc_reversed", "val_acc"]:
    print(c, "NaN", df[c].isna().sum(), "min", df[c].min(), "max", df[c].max())
print("transformer_nope/meanpool: clean==shuffled==reversed olmali ->",
      int(((df["head"].isin(["meanpool", "transformer_nope"])) & ((df.test_acc_clean != df.test_acc_shuffled) | (df.test_acc_clean != df.test_acc_reversed))).sum()), "ihlal")
print("== 3. test boyutu tutarliligi (dataset,split -> n_test tek deger)")
print(df.groupby(["dataset", "split"]).n_test.nunique().max(), "(1 olmali)")
print(df.groupby(["dataset", "split"])[["n_train", "n_val", "n_test"]].first())
print("== 4. best_epoch: son 3 epoch (>=28) orani -> yuksekse 30 epoch yetmiyor olabilir")
df["late"] = df.best_epoch >= 28
t = df.groupby(["dataset", "head"]).late.mean().unstack(0).round(2)
print(t)
print("== 5. cihaz / commit dagilimi")
print(df.get("device", pd.Series(["(yok: eski kod, GPU)"] * len(df))).fillna("(yok: eski kod, GPU)").value_counts())
print(df.get("code_commit", pd.Series([""] * len(df))).fillna("").value_counts())
print("== 6. ozellik dosyalari: NaN/Inf, sekil, video sayisi")
for ds in exp_runs:
    for e in ENC:
        X = np.load(f"{P}/features/{ds}/{e}.npy", mmap_mode="r")
        idx = json.load(open(f"{P}/features/{ds}/{e}.index.json"))
        bad = 0
        for s in range(0, len(X), 4000):
            bad += int((~np.isfinite(np.asarray(X[s:s + 4000], dtype=np.float32))).sum())
        nf = np.array(idx["n_frames"])
        print(f"{ds:7s} {e:14s} {X.shape} nonfinite={bad} kare<16 olan video={int((nf < 16).sum())} min_kare={nf.min()}")
print("== 7. manifest SHA")
os.system(f"cd {P}/manifests && sha256sum -c SHA256SUMS_manifests.txt 2>&1 | tail -3")
