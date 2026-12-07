"""Train classification heads on cached frozen features.

One run = (dataset, split, encoder, head, seed). Each run writes runs/<exp>/<dataset>/<encoder>/<head>/<split>_seed<k>.json
(+ .npz with test predictions under clean / shuffled / reversed frame order). Existing results are skipped.
Model selection: best validation accuracy over EPOCHS (validation = fixed carved subset of the official train list).
"""
import argparse, glob, json, os, time, zlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
HEADS = ["meanpool", "bilstm", "transformer_pe", "transformer_nope", "tcn",
         "temporal_gcn", "simtopk_gcn_k3", "randomk_gcn_k3"]
LR = {"meanpool": 1e-3, "tcn": 1e-3, "temporal_gcn": 1e-3, "simtopk_gcn_k3": 1e-3, "randomk_gcn_k3": 1e-3,
      "bilstm": 1e-4, "transformer_pe": 1e-4, "transformer_nope": 1e-4}
EPOCHS, BATCH = 30, 32


def seed_all(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False


# ---------------- graphs (dense, symmetric-normalised with self loops = GCNConv) ----------------
def chain(T):
    A = torch.zeros(T, T)
    i = torch.arange(T - 1)
    A[i, i + 1] = A[i + 1, i] = 1
    return A


def adjacency(x, kind, k, key):
    """x: T,D (cpu). Returns T,T adjacency (no self loops)."""
    T = x.shape[0]
    A = chain(T)
    if kind == "sim":
        xn = F.normalize(x.float(), dim=1)
        S = xn @ xn.t()
        S.fill_diagonal_(-1.0)
        i = torch.arange(T - 1)
        S[i, i + 1] = S[i + 1, i] = -1.0
        top = S.topk(k, dim=1).indices
        A[torch.arange(T).repeat_interleave(k), top.reshape(-1)] = 1
    elif kind == "random":
        g = torch.Generator().manual_seed(zlib.crc32(key.encode()))
        for n in range(T):
            cand = [j for j in range(T) if abs(j - n) > 1]
            for p in torch.randperm(len(cand), generator=g)[:k].tolist():
                A[n, cand[p]] = 1
    A = ((A + A.t()) > 0).float()
    A = A + torch.eye(T)
    d = A.sum(1).pow(-0.5)
    return d[:, None] * A * d[None, :]


def graph_kind(h):
    if h == "temporal_gcn":
        return "temporal", 0
    if h.startswith("simtopk_gcn_k"):
        return "sim", int(h.split("_k")[-1])
    if h.startswith("randomk_gcn_k"):
        return "random", int(h.split("_k")[-1])
    return None, 0


def build_adj(X, head, keys):
    kind, k = graph_kind(head)
    if kind is None:
        return None
    return torch.stack([adjacency(X[i], kind, k, keys[i]) for i in range(len(X))])


# ---------------- heads ----------------
class MeanPool(nn.Module):
    def __init__(s, d, c, T): super().__init__(); s.drop = nn.Dropout(0.3); s.fc = nn.Linear(d, c)
    def forward(s, x, A=None): return s.fc(s.drop(x.mean(1)))


class BiLSTM(nn.Module):
    def __init__(s, d, c, T, h=256):
        super().__init__()
        s.lstm = nn.LSTM(d, h, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
        s.fc = nn.Linear(2 * h, c)
    def forward(s, x, A=None):
        _, (h, _) = s.lstm(x)
        return s.fc(torch.cat([h[-2], h[-1]], 1))


class Transformer(nn.Module):
    def __init__(s, d, c, T, pe=True, w=256):
        super().__init__()
        s.proj = nn.Linear(d, w)
        s.pos = nn.Parameter(torch.zeros(1, T, w)) if pe else None
        if pe:
            nn.init.trunc_normal_(s.pos, std=0.02)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(w, 8, 512, 0.3, batch_first=True), 2)
        s.fc = nn.Linear(w, c)
    def forward(s, x, A=None):
        h = s.proj(x)
        if s.pos is not None:
            h = h + s.pos
        return s.fc(s.enc(h).mean(1))


class TCN(nn.Module):
    def __init__(s, d, c, T, h=256):
        super().__init__()
        s.net = nn.Sequential(nn.Conv1d(d, h, 3, padding=1), nn.ReLU(), nn.Dropout(0.3),
                              nn.Conv1d(h, h, 3, padding=1), nn.ReLU())
        s.fc = nn.Linear(h, c)
    def forward(s, x, A=None): return s.fc(s.net(x.transpose(1, 2)).mean(2))


class GCN(nn.Module):
    def __init__(s, d, c, T, h=256):
        super().__init__(); s.w1 = nn.Linear(d, h); s.w2 = nn.Linear(h, h); s.fc = nn.Linear(h, c)
    def forward(s, x, A):
        h = F.relu(A @ s.w1(x))
        h = F.dropout(h, 0.3, s.training)
        h = F.relu(A @ s.w2(h))
        return s.fc(h.mean(1))


def make(head, d, c, T):
    if graph_kind(head)[0]:
        return GCN(d, c, T)
    return {"meanpool": lambda: MeanPool(d, c, T), "bilstm": lambda: BiLSTM(d, c, T),
            "transformer_pe": lambda: Transformer(d, c, T, True), "transformer_nope": lambda: Transformer(d, c, T, False),
            "tcn": lambda: TCN(d, c, T)}[head]()


# ---------------- data ----------------
def load(feat_dir, dataset, encoder, manifest):
    idx = json.load(open(os.path.join(feat_dir, dataset, f"{encoder}.index.json")))
    X = np.load(os.path.join(feat_dir, dataset, f"{encoder}.npy"), mmap_mode="r")
    pos = {p: i for i, p in enumerate(idx["paths"])}
    parts = {}
    rows = [json.loads(l) for l in open(manifest)]
    for role in ("train", "val", "test"):
        r = [x for x in rows if x["role"] == role]
        ii = np.array([pos[x["path"]] for x in r])
        parts[role] = (torch.from_numpy(np.asarray(X[ii], dtype=np.float32)),
                       torch.tensor([x["label"] for x in r]), [x["path"] for x in r])
    return parts


def perturb(X, mode, seed):
    if mode == "clean":
        return X
    if mode == "reversed":
        return X.flip(1)
    g = torch.Generator().manual_seed(seed + 1)
    return torch.stack([x[torch.randperm(x.shape[0], generator=g)] for x in X])


def run(a, dataset, split, encoder, head, seed, parts, out):
    seed_all(seed)
    dev = a.device
    Xtr, ytr, ptr = parts["train"]
    T, D = Xtr.shape[1:]
    nc = int(max(int(parts[r][1].max()) for r in parts) + 1)
    key = lambda paths: [f"{seed}|{p}" for p in paths]
    A = {r: build_adj(parts[r][0], head, key(parts[r][2])) for r in ("train", "val")}
    # keep data on the GPU (identical computation, avoids per-batch host->device copies)
    Xtr_d, ytr_d = Xtr.to(dev), ytr.to(dev)
    A = {r: (v.to(dev) if v is not None else None) for r, v in A.items()}
    model = make(head, D, nc, T).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR[head])
    crit = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(seed)

    def predict(X, Ad, bs=256):
        model.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(X), bs):
                a_ = Ad[s:s + bs].to(dev) if Ad is not None else None  # no-op if already on GPU
                out.append(model(X[s:s + bs].to(dev), a_).argmax(1).cpu())
        return torch.cat(out)

    best, best_state, best_ep, hist, t0 = -1, None, 0, [], time.time()
    for ep in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(len(ytr), generator=gen)
        tl, n = 0.0, 0
        for s in range(0, len(perm), BATCH):
            i = perm[s:s + BATCH]
            i = i.to(dev)
            a_ = A["train"][i] if A["train"] is not None else None
            loss = crit(model(Xtr_d[i], a_), ytr_d[i])
            opt.zero_grad(); loss.backward(); opt.step()
            tl += loss.item() * len(i); n += len(i)
        va = (predict(parts["val"][0], A["val"]) == parts["val"][1]).float().mean().item()
        hist.append([ep, round(tl / n, 4), round(va, 4)])
        if va > best:
            best, best_ep = va, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)

    from sklearn.metrics import f1_score
    Xte, yte, pte = parts["test"]
    res, preds = {}, {}
    for mode in ("clean", "shuffled", "reversed"):
        Xp = perturb(Xte, mode, seed)
        p = predict(Xp, build_adj(Xp, head, key(pte)))
        preds[mode] = p.numpy().astype(np.int16)
        res[f"test_acc_{mode}"] = round(100 * (p == yte).float().mean().item(), 2)
    if getattr(a, "extra_test", ""):  # e.g. features extracted from backwards-played test videos
        idx = json.load(open(os.path.join(a.root, "features", dataset, f"{encoder}{a.extra_test}.index.json")))
        Xe_all = np.load(os.path.join(a.root, "features", dataset, f"{encoder}{a.extra_test}.npy"), mmap_mode="r")
        pos = {p: i for i, p in enumerate(idx["paths"])}
        Xe = torch.from_numpy(np.asarray(Xe_all[np.array([pos[p] for p in pte])], dtype=np.float32))
        tag = a.extra_test.strip("_")
        for mode in ("clean", "reversed"):  # reversed here = reversed video AND reversed feature order (= forward order)
            Xp = perturb(Xe, mode, seed)
            p = predict(Xp, build_adj(Xp, head, key(pte)))
            preds[f"{tag}_{mode}"] = p.numpy().astype(np.int16)
            res[f"test_acc_{tag}_{mode}"] = round(100 * (p == yte).float().mean().item(), 2)
    res["test_macro_f1"] = round(100 * f1_score(yte.numpy(), preds["clean"], average="macro"), 2)
    row = dict(dataset=dataset, split=split, encoder=encoder, head=head, seed=seed, T=int(T), D=int(D),
               n_train=len(ytr), n_val=len(parts["val"][1]), n_test=len(yte), epochs=EPOCHS, batch=BATCH,
               lr=LR[head], best_epoch=best_ep, val_acc=round(100 * best, 2), **res,
               n_params=sum(p.numel() for p in model.parameters()), train_sec=round(time.time() - t0, 1),
               history=hist, torch=torch.__version__, code_commit=os.environ.get("CODE_COMMIT", ""), device=(torch.cuda.get_device_name() if dev == "cuda" else "cpu"))
    json.dump(row, open(out + ".json.tmp", "w"))
    np.savez_compressed(out + ".npz", y=yte.numpy().astype(np.int16), **preds)
    os.replace(out + ".json.tmp", out + ".json")
    return row


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--root", default="/arf/scratch/buyar/var_action_recognition")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--splits", default="split1,split2,split3")
    ap.add_argument("--encoders", required=True)
    ap.add_argument("--heads", default=",".join(HEADS))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--extra_test", default="", help="feature-file suffix of an additional test set, e.g. _revvideo")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    EPOCHS = a.epochs
    for split in a.splits.split(","):
        man = os.path.join(a.root, "manifests", f"{a.dataset}_{split}.jsonl")
        for enc in a.encoders.split(","):
            parts = None
            for head in a.heads.split(","):
                for seed in map(int, a.seeds.split(",")):
                    od = os.path.join(a.root, "runs", a.exp, a.dataset, enc, head)
                    os.makedirs(od, exist_ok=True)
                    out = os.path.join(od, f"{split}_seed{seed}")
                    if os.path.exists(out + ".json"):
                        continue
                    if parts is None:
                        parts = load(os.path.join(a.root, "features"), a.dataset, enc, man)
                    r = run(a, a.dataset, split, enc, head, seed, parts, out)
                    print(f"{a.dataset} {split} {enc:14s} {head:17s} s{seed} | val {r['val_acc']:6.2f} test "
                          f"{r['test_acc_clean']:6.2f} shuf {r['test_acc_shuffled']:6.2f} rev {r['test_acc_reversed']:6.2f} "
                          f"ep {r['best_epoch']:2d} {r['train_sec']:.0f}s", flush=True)
