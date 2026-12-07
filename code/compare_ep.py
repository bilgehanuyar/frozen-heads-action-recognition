import glob, json, pandas as pd
P = "/arf/scratch/buyar/var_action_recognition/runs"
def load(exp):
    r = [json.load(open(f)) for f in glob.glob(f"{P}/{exp}/*/*/*/split1_seed*.json")]
    d = pd.DataFrame(r)[["dataset", "encoder", "head", "seed", "test_acc_clean", "best_epoch", "epochs"]]
    return d
a, b = load("v1"), load("v1_ep60")
m = b.merge(a, on=["dataset", "encoder", "head", "seed"], suffixes=("_60", "_30"))
m["d"] = m.test_acc_clean_60 - m.test_acc_clean_30
m["late60"] = m.best_epoch_60 >= 58
pd.set_option("display.width", 220, "display.max_rows", 200)
g = m.groupby(["dataset", "head"]).agg(n=("d", "size"), diff=("d", "mean"), absmax=("d", lambda x: x.abs().max()), late60=("late60", "mean"),
                                       acc30=("test_acc_clean_30", "mean"), acc60=("test_acc_clean_60", "mean")).round(2)
print(g)
print("\n== encoder x head farki (ortalama, 60-30)")
print(m.pivot_table(index=["dataset", "encoder"], columns="head", values="d", aggfunc="mean").round(2))
print("\n== siralama: her (dataset,encoder) icin en iyi basliklar 30 vs 60")
for (ds, e), x in m.groupby(["dataset", "encoder"]):
    s30 = x.groupby("head").test_acc_clean_30.mean().sort_values(ascending=False)
    s60 = x.groupby("head").test_acc_clean_60.mean().sort_values(ascending=False)
    print(f"{ds:7s} {e:14s} 30:{list(s30.index[:3])} 60:{list(s60.index[:3])} meanpool rank30={list(s30.index).index('meanpool')+1} rank60={list(s60.index).index('meanpool')+1}")
