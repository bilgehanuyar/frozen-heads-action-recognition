"""Build split manifests (official splits) for UCF101, HMDB51 and the SSv2 temporal/static subset.

Every manifest row: video path (relative to data/raw extracted root), label index, class name, split role.
A fixed, stratified validation subset (VAL_FRAC of each class, seed 0) is carved from each official
training list and written to disk, so that every later run uses exactly the same validation videos.
"""
import argparse, json, os, random, re
from collections import defaultdict

VAL_FRAC = 0.15
VAL_SEED = 0


def carve_val(train_rows, frac=VAL_FRAC, seed=VAL_SEED):
    by_c = defaultdict(list)
    for r in train_rows:
        by_c[r["label"]].append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for c in sorted(by_c):
        rows = sorted(by_c[c], key=lambda r: r["path"])
        rng.shuffle(rows)
        k = max(1, round(frac * len(rows)))
        va += [dict(r, role="val") for r in rows[:k]]
        tr += [dict(r, role="train") for r in rows[k:]]
    return tr, va


def carve_val_groups(train_rows, frac=VAL_FRAC, seed=VAL_SEED):
    """UCF101: hold out whole groups (same actor/scene, _gXX_) so validation clips never share a group
    with training clips, matching the group-disjoint design of the official train/test lists."""
    groups = sorted({group_of(r["path"]) for r in train_rows})
    rng = random.Random(seed)
    k = max(1, round(frac * len(groups)))
    gval = set(rng.sample(groups, k))
    tr = [dict(r, role="train") for r in train_rows if group_of(r["path"]) not in gval]
    va = [dict(r, role="val") for r in train_rows if group_of(r["path"]) in gval]
    return tr, va


def hmdb_source(path, cls):
    """HMDB51 clip -> source video id: the part of the file name before '_<action>_'. Several clips are cut
    from one source video; the official splits keep a source on one side, so validation does too."""
    n = os.path.basename(path)
    i = n.rfind(f"_{cls}_")
    return n[:i] if i > 0 else n


def carve_val_hmdb(train_rows, frac=VAL_FRAC, seed=VAL_SEED):
    by_c = defaultdict(lambda: defaultdict(list))
    for r in train_rows:
        by_c[r["label"]][hmdb_source(r["path"], r["cls"])].append(r)
    rng = random.Random(seed)
    tr, va = [], []
    for c in sorted(by_c):
        srcs = sorted(by_c[c])
        rng.shuffle(srcs)
        n_target, n = round(frac * sum(len(v) for v in by_c[c].values())), 0
        for s in srcs:
            take = n < n_target
            for r in by_c[c][s]:
                (va if take else tr).append(dict(r, role="val" if take else "train"))
            n += len(by_c[c][s]) if take else 0
    return tr, va


def group_of(path):
    """UCF101/HMDB51 group id (same actor/scene) to keep val videos disjoint from train groups is not
    required by the official protocol; kept for reporting only."""
    m = re.search(r"_g(\d+)_c\d+", path)
    return m.group(1) if m else ""


def ucf101(root, split_dir):
    classes = {}
    for line in open(os.path.join(split_dir, "classInd.txt")):
        i, name = line.split()
        classes[name] = int(i) - 1
    out = {}
    for s in (1, 2, 3):
        train = []
        for line in open(os.path.join(split_dir, f"trainlist0{s}.txt")):
            p = line.split()[0]
            c = p.split("/")[0]
            train.append({"path": os.path.join(root, p), "label": classes[c], "cls": c})
        test = []
        for line in open(os.path.join(split_dir, f"testlist0{s}.txt")):
            p = line.strip()
            if not p:
                continue
            c = p.split("/")[0]
            test.append({"path": os.path.join(root, p), "label": classes[c], "cls": c, "role": "test"})
        tr, va = carve_val_groups(train)
        out[f"split{s}"] = tr + va + test
    return out, sorted(classes, key=classes.get)


def hmdb51(root, split_dir):
    files = sorted(f for f in os.listdir(split_dir) if f.endswith(".txt"))
    names = sorted({re.sub(r"_test_split\d\.txt$", "", f) for f in files})
    classes = {c: i for i, c in enumerate(names)}
    out = {}
    for s in (1, 2, 3):
        train, test = [], []
        for c in names:
            for line in open(os.path.join(split_dir, f"{c}_test_split{s}.txt")):
                parts = line.split()
                if len(parts) != 2:
                    continue
                v, tag = parts
                row = {"path": os.path.join(root, c, v), "label": classes[c], "cls": c}
                if tag == "1":
                    train.append(row)
                elif tag == "2":
                    test.append(dict(row, role="test"))
        tr, va = carve_val_hmdb(train)
        out[f"split{s}"] = tr + va + test
    return out, names


def ssv2_subset(root, label_dir, class_file=None):
    """Temporal + static classes of Sevilla-Lara et al. (WACV 2021). Official train list -> train/val,
    official (labelled) validation list -> test. Classes matched by name; the class listed in both groups is excluded."""
    import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from ssv2_classes import TEMPORAL, STATIC, OVERLAP
    labels = json.load(open(os.path.join(label_dir, "labels.json")))  # template -> "id"
    key = lambda s: " ".join(s.lower().replace("\ufb01", "fi").replace("\ufb02", "fl").split())
    lk = {key(k): k for k in labels}
    missing = [c for c in TEMPORAL + STATIC if key(c) not in lk]
    if missing:
        raise SystemExit(f"paper class names not found in labels.json: {missing}")
    wanted = [lk[key(c)] for c in TEMPORAL + STATIC]
    group = {lk[key(c)]: ("temporal" if c in TEMPORAL else "static") for c in TEMPORAL + STATIC}
    print("excluded overlap:", OVERLAP)
    classes = {c: i for i, c in enumerate(wanted)}
    norm = lambda s: s.replace("[", "").replace("]", "")
    def rows(js, role=None):
        out = []
        for e in json.load(open(os.path.join(label_dir, js))):
            t = norm(e["template"])
            if t in classes:
                r = {"path": os.path.join(root, f"{e['id']}.webm"), "label": classes[t], "cls": t, "group": group[t]}
                if role:
                    r["role"] = role
                out.append(r)
        return out
    tr, va = carve_val(rows("train.json"))
    te = rows("validation.json", "test")
    json.dump(group, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ssv2t_groups.json"), "w"), indent=0)
    return {"split1": tr + va + te}, wanted


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["ucf101", "hmdb51", "ssv2t"])
    ap.add_argument("--root", required=True)
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--class_file", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.dataset == "ucf101":
        sp, names = ucf101(a.root, a.split_dir)
    elif a.dataset == "hmdb51":
        sp, names = hmdb51(a.root, a.split_dir)
    else:
        sp, names = ssv2_subset(a.root, a.split_dir, a.class_file)
    os.makedirs(a.out, exist_ok=True)
    json.dump(names, open(os.path.join(a.out, f"{a.dataset}_classes.json"), "w"), indent=0)
    for s, rows in sp.items():
        miss = [r["path"] for r in rows if not os.path.exists(r["path"])]
        with open(os.path.join(a.out, f"{a.dataset}_{s}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = defaultdict(int)
        for r in rows:
            n[r["role"]] += 1
        print(a.dataset, s, dict(n), "classes", len(names), "missing_files", len(miss), miss[:3])
