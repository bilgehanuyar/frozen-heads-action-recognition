"""Frozen-encoder feature extraction.

Each video is decoded once per encoder with PyAV; T frames are taken at the centres of T equal temporal
segments (deterministic, identical for every encoder). Frames are resized (short side) and centre-cropped
to the encoder's input size and normalised with the encoder's own statistics.

Output: features/<dataset>/<encoder>.npy  float16 [N, T_out, D]  and  <encoder>.index.json (video order).
Resumable: work is written in shards; finished shards are skipped.
"""
import argparse, json, os, sys, time, glob
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import av

T = 16


def sample_indices(n, t=T):
    return [min(n - 1, int((i + 0.5) * n / t)) for i in range(t)]


def read_frames(path, t=T, reverse=False):
    with av.open(path, metadata_errors="ignore") as c:
        s = c.streams.video[0]
        s.thread_type = "AUTO"
        frames = [f.to_ndarray(format="rgb24") for f in c.decode(s)]
    if not frames:
        raise RuntimeError(f"no frames: {path}")
    if reverse:  # play the video backwards BEFORE sampling/encoding
        frames = frames[::-1]
    idx = sample_indices(len(frames), t)
    return np.stack([frames[i] for i in idx]), len(frames)


class VideoSet(Dataset):
    def __init__(self, paths, size, reverse=False):
        self.paths, self.size, self.reverse = paths, size, reverse

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        x, n = read_frames(self.paths[i], reverse=self.reverse)
        x = torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255.0  # T,C,H,W
        h, w = x.shape[-2:]
        s = self.size / min(h, w)
        x = F.interpolate(x, size=(max(self.size, round(h * s)), max(self.size, round(w * s))),
                          mode="bilinear", align_corners=False, antialias=True)
        h, w = x.shape[-2:]
        t0, l0 = (h - self.size) // 2, (w - self.size) // 2
        return x[..., t0:t0 + self.size, l0:l0 + self.size].contiguous(), n, i


IMNET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def build(name, dev):
    if name == "effnet_b3":
        import torchvision
        m = torchvision.models.efficientnet_b3(weights=torchvision.models.EfficientNet_B3_Weights.IMAGENET1K_V1)
        body = torch.nn.Sequential(m.features, m.avgpool, torch.nn.Flatten()).eval().to(dev)
        mean, std, size = IMNET[0], IMNET[1], 224
        fwd = lambda x: body(x)
        video = False
    elif name == "dinov3_vits16":
        from transformers import AutoModel, AutoImageProcessor
        rid = "facebook/dinov3-vits16-pretrain-lvd1689m"
        p = AutoImageProcessor.from_pretrained(rid)
        m = AutoModel.from_pretrained(rid).eval().to(dev)
        mean, std, size = p.image_mean, p.image_std, 224
        fwd = lambda x: m(pixel_values=x).pooler_output
        video = False
    elif name == "siglip2_b16":
        from transformers import AutoModel, AutoImageProcessor
        rid = "google/siglip2-base-patch16-224"
        p = AutoImageProcessor.from_pretrained(rid)
        m = AutoModel.from_pretrained(rid).eval().to(dev)
        mean, std, size = p.image_mean, p.image_std, 224
        def fwd(x):
            o = m.get_image_features(pixel_values=x)
            return o.pooler_output if hasattr(o, "pooler_output") else o
        video = False
    elif name == "vjepa2_vitl":
        from transformers import AutoModel, AutoVideoProcessor
        rid = "facebook/vjepa2-vitl-fpc64-256"
        p = AutoVideoProcessor.from_pretrained(rid)
        m = AutoModel.from_pretrained(rid).eval().to(dev)
        mean, std = p.image_mean, p.image_std
        size = 256
        tub = m.config.tubelet_size
        def fwd(x):  # x: B,T,C,H,W
            h = m(pixel_values_videos=x, skip_predictor=True).last_hidden_state  # B, (T/tub)*P, D
            b, n, d = h.shape
            tt = x.shape[1] // tub
            return h.view(b, tt, n // tt, d).mean(2)  # B, T/tub, D (spatial mean per time step)
        video = True
    else:
        raise ValueError(name)
    mean = torch.tensor(mean, device=dev).view(1, 3, 1, 1)
    std = torch.tensor(std, device=dev).view(1, 3, 1, 1)
    return fwd, mean, std, size, video


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--manifests", required=True, help="glob of manifest jsonl files")
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--role", default="", help="only videos with this manifest role (e.g. test)")
    ap.add_argument("--reverse_video", action="store_true", help="decode the video backwards before encoding")
    ap.add_argument("--suffix", default="", help="appended to the encoder name in output files")
    a = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    dev = "cuda"
    paths = sorted({r["path"] for f in sorted(glob.glob(a.manifests)) for r in map(json.loads, open(f))
                    if not a.role or r["role"] == a.role})
    name = a.encoder + a.suffix
    if a.limit:
        paths = paths[:a.limit]
    od = os.path.join(a.out, a.dataset)
    os.makedirs(od, exist_ok=True)
    fwd, mean, std, size, video = build(a.encoder, dev)
    nsh = (len(paths) + a.shard - 1) // a.shard
    print(f"{a.dataset} {name}: {len(paths)} videos, {nsh} shards", flush=True)
    t0 = time.time()
    for s in range(nsh):
        fo = os.path.join(od, f"{name}.shard{s:03d}.npz")
        if os.path.exists(fo):
            continue
        part = paths[s * a.shard:(s + 1) * a.shard]
        dl = DataLoader(VideoSet(part, size, a.reverse_video), batch_size=a.bs, num_workers=a.workers, shuffle=False)
        feats, nfr = [None] * len(part), [0] * len(part)
        for x, n, i in dl:
            x = x.to(dev, non_blocking=True)
            x = (x - mean.unsqueeze(0)) / std.unsqueeze(0)  # B,T,C,H,W
            with torch.autocast("cuda", dtype=torch.float16):
                if video:
                    f = fwd(x)
                else:
                    b, t = x.shape[:2]
                    f = fwd(x.flatten(0, 1)).view(b, t, -1)
            f = f.float().cpu().numpy().astype(np.float16)
            for k, j in enumerate(i.tolist()):
                feats[j], nfr[j] = f[k], int(n[k])
        np.savez(fo + ".tmp.npz", x=np.stack(feats), n=np.array(nfr), paths=np.array(part))
        os.replace(fo + ".tmp.npz", fo)
        print(f"shard {s+1}/{nsh} done  {time.time()-t0:.0f}s", flush=True)
    X, N, P = [], [], []
    for s in range(nsh):
        z = np.load(os.path.join(od, f"{name}.shard{s:03d}.npz"))
        X.append(z["x"]); N.append(z["n"]); P += z["paths"].tolist()
    np.save(os.path.join(od, f"{name}.npy"), np.concatenate(X))
    json.dump({"paths": P, "n_frames": np.concatenate(N).tolist(), "T": T, "encoder": a.encoder,
               "frame_rule": "centre of T equal segments over all decoded frames", "reverse_video": a.reverse_video},
              open(os.path.join(od, f"{name}.index.json"), "w"))
    print("DONE", np.concatenate(X).shape, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
