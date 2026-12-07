# When Does Temporal Order Help? Frozen Visual Encoders and Temporal Heads

Code, data splits and results for a controlled study of temporal classification heads on frozen visual encoders
(B. Uyar, Ege University; manuscript in preparation). Everything in `code/`, `manifests/`, `results/` and `runs/`
belongs to the final experiment **v2**. Older material is kept in `preliminary/` (see below).

## Design

| Item | Setting |
|---|---|
| Datasets | UCF101 (official splits 1–3), HMDB51 (official splits 1–3), Something-Something V2 temporal/static subset |
| SSv2 subset | 17 temporal + 17 static classes of Sevilla-Lara et al., WACV 2021 (arXiv:1907.08340, appendix), matched **by class name**: the appendix indices do not follow the SSv2 `labels.json` ids. The class listed in both groups ("Lifting up one end of something, then letting it drop down") is excluded. Official train list → train/val, official (labelled) validation list → test. |
| Validation | 15% of each official training list, seed 0. UCF101: whole groups (`_gXX_`) held out; HMDB51: whole source videos held out; SSv2: video level. No train/val/test overlap (checked). |
| Frames | 16 frames at the centres of 16 equal temporal segments; identical frames for every encoder. |
| Encoders (frozen) | EfficientNet-B3 (torchvision, ImageNet), DINOv3 ViT-S/16 (CLS), SigLIP 2 ViT-B/16 (image embedding), V-JEPA 2 ViT-L (spatial mean per time step; tubelet 2 → 8 time steps) |
| Heads | mean-pool + linear; BiLSTM; Transformer with / without positional encoding; 1-D temporal convolution (TCN); temporal-chain GCN; similarity top-k GCN; random-k GCN (control) |
| Training | Adam (lr 1e-3: mean-pool, TCN, GCNs; 1e-4: BiLSTM, Transformers), batch 32, 60 epochs, validation-best checkpoint |
| Runs | UCF101/HMDB51: 3 splits × 3 seeds; SSv2: 3 seeds → 672 runs |
| Order tests | test set evaluated with clean, shuffled and reversed frame order |
| Statistics | paired differences per run; 95% bootstrap CI over test videos (2,000 resamples); Wilcoxon signed-rank with Holm correction where 9 paired runs exist |

All 672 runs were trained on CPU nodes of TRUBA (TÜBİTAK ULAKBİM) with code commit `42b00cb`; device and commit are
stored in every result row. Features were extracted once on V100 GPUs.

## Results (v2)

**UCF101 (101 classes, official splits 1-3 x 3 seeds)** — test accuracy %, mean ± SD over 9 runs

| Head | EfficientNet-B3 | DINOv3 ViT-S/16 | SigLIP 2 ViT-B/16 | V-JEPA 2 ViT-L |
|---|---|---|---|---|
| Mean-pool | 80.50 ± 0.28 | 86.14 ± 0.46 | 92.58 ± 0.47 | 89.89 ± 0.50 |
| Transf. (no PE) | 79.85 ± 0.88 | 86.49 ± 0.45 | 93.34 ± 0.35 | 92.49 ± 0.70 |
| Transf. (PE) | 80.01 ± 0.58 | 86.48 ± 0.58 | 93.48 ± 0.44 | 92.42 ± 0.69 |
| BiLSTM | 78.76 ± 0.47 | 84.41 ± 0.58 | 92.23 ± 0.51 | 90.47 ± 0.60 |
| TCN | 76.42 ± 0.73 | 82.76 ± 0.60 | 90.91 ± 0.67 | 86.66 ± 0.44 |
| Temporal GCN | 78.33 ± 1.22 | 83.63 ± 0.95 | 91.81 ± 0.32 | 89.02 ± 0.47 |
| Sim. top-k GCN | 78.20 ± 0.87 | 83.79 ± 0.90 | 91.51 ± 0.44 | 88.81 ± 0.96 |
| Random-k GCN | 77.87 ± 1.43 | 84.00 ± 0.87 | 91.26 ± 0.60 | 88.32 ± 1.40 |

**HMDB51 (51 classes, official splits 1-3 x 3 seeds)** — test accuracy %, mean ± SD over 9 runs

| Head | EfficientNet-B3 | DINOv3 ViT-S/16 | SigLIP 2 ViT-B/16 | V-JEPA 2 ViT-L |
|---|---|---|---|---|
| Mean-pool | 45.98 ± 1.53 | 54.33 ± 1.88 | 65.82 ± 1.84 | 59.59 ± 0.96 |
| Transf. (no PE) | 44.90 ± 1.53 | 53.65 ± 2.07 | 65.79 ± 1.45 | 63.98 ± 1.27 |
| Transf. (PE) | 45.00 ± 1.21 | 53.95 ± 2.45 | 65.77 ± 1.50 | 64.71 ± 1.01 |
| BiLSTM | 44.91 ± 1.59 | 51.68 ± 1.50 | 65.76 ± 1.69 | 59.36 ± 1.48 |
| TCN | 43.54 ± 1.73 | 51.37 ± 2.36 | 63.99 ± 2.33 | 56.08 ± 1.51 |
| Temporal GCN | 43.70 ± 1.55 | 51.42 ± 2.24 | 63.51 ± 2.00 | 57.85 ± 1.31 |
| Sim. top-k GCN | 43.80 ± 1.28 | 51.39 ± 2.27 | 63.91 ± 2.04 | 58.46 ± 1.29 |
| Random-k GCN | 44.31 ± 1.17 | 51.80 ± 2.07 | 63.11 ± 2.03 | 58.10 ± 1.77 |

**SSv2 temporal/static subset (34 classes, official train/validation, 3 seeds)** — test accuracy %, mean ± SD over 3 runs

| Head | EfficientNet-B3 | DINOv3 ViT-S/16 | SigLIP 2 ViT-B/16 | V-JEPA 2 ViT-L |
|---|---|---|---|---|
| Mean-pool | 32.53 ± 0.45 | 38.51 ± 0.40 | 43.41 ± 0.27 | 70.56 ± 0.55 |
| Transf. (no PE) | 39.20 ± 0.28 | 51.13 ± 0.13 | 57.27 ± 0.56 | 80.38 ± 0.53 |
| Transf. (PE) | 48.31 ± 0.65 | 61.55 ± 0.60 | 66.09 ± 0.52 | 80.98 ± 0.57 |
| BiLSTM | 43.22 ± 0.89 | 54.56 ± 1.15 | 59.66 ± 0.59 | 76.37 ± 0.43 |
| TCN | 40.21 ± 0.73 | 49.80 ± 0.69 | 56.86 ± 0.69 | 77.14 ± 0.48 |
| Temporal GCN | 33.29 ± 0.75 | 41.76 ± 0.66 | 46.78 ± 0.39 | 74.44 ± 0.69 |
| Sim. top-k GCN | 32.77 ± 1.03 | 40.94 ± 0.61 | 45.41 ± 0.99 | 69.73 ± 1.06 |
| Random-k GCN | 32.00 ± 0.66 | 39.95 ± 0.83 | 44.62 ± 0.70 | 70.15 ± 0.14 |

**SSv2 subset by class group** — accuracy % on temporal classes / static classes; last column: temporal classes with reversed frame order

| Encoder | Head | Temporal | Static | Temporal, reversed |
|---|---|---|---|---|
| EfficientNet-B3 | Mean-pool | 26.89 | 40.08 | 26.89 |
| EfficientNet-B3 | Transf. (no PE) | 34.60 | 45.36 | 34.60 |
| EfficientNet-B3 | Transf. (PE) | 49.40 | 46.85 | 12.84 |
| DINOv3 ViT-S/16 | Mean-pool | 31.26 | 48.22 | 31.26 |
| DINOv3 ViT-S/16 | Transf. (no PE) | 47.15 | 56.47 | 47.15 |
| DINOv3 ViT-S/16 | Transf. (PE) | 63.16 | 59.40 | 16.30 |
| SigLIP 2 ViT-B/16 | Mean-pool | 34.11 | 55.86 | 34.11 |
| SigLIP 2 ViT-B/16 | Transf. (no PE) | 52.23 | 64.01 | 52.23 |
| SigLIP 2 ViT-B/16 | Transf. (PE) | 65.82 | 66.46 | 13.25 |
| V-JEPA 2 ViT-L | Mean-pool | 69.64 | 71.80 | 69.64 |
| V-JEPA 2 ViT-L | Transf. (no PE) | 81.11 | 79.40 | 81.11 |
| V-JEPA 2 ViT-L | Transf. (PE) | 82.03 | 79.59 | 82.09 |

Paired comparisons with confidence intervals: `results/v2_paired_stats.csv`.

## Repository layout

```
code/                 extraction, manifests, training, aggregation, statistics, audit (+ SLURM scripts as run)
manifests/            exact split membership for every video (paths relative to the extracted dataset root),
                      class lists, SSv2 temporal/static groups, SHA256SUMS
results/              v2_runs.csv (one row per run), v2_summary.csv, v2_paired_stats.csv, v2_audit.txt
results/sensitivity/  v1: identical protocol with 30 epochs (v2 − v1: mean +0.06, largest 1.05 accuracy points)
runs/v2/              per-run JSON (metrics, training curve) and NPZ (test labels and predictions: clean/shuffled/reversed)
env/                  pip freeze and conda package list of the environment used
preliminary/          earlier notebooks on custom class-balanced subsets (not used for the reported results)
```

## Reproducing

1. Create the environment (Python 3.11; `env/pip_freeze.txt`, `env/conda_list.txt`; PyAV 12.3 with FFmpeg 6 from conda-forge).
2. Download the data:
   UCF101 and its official split lists, HMDB51 (`hmdb51_org`) and `test_train_splits`, Something-Something V2 (Qualcomm; research licence).
   DINOv3 is a gated model on Hugging Face (accept its licence and provide a token).
3. Build manifests: `python code/manifests.py --dataset ucf101|hmdb51|ssv2t ...` (see the script). The files in
   `manifests/` record the exact membership used here; paths are relative to the extracted dataset root.
4. Extract features: `python code/extract.py --dataset <ds> --manifests "<manifest glob>" --encoder <enc> --out <features dir>`.
5. Train heads: `python code/train.py --exp v2 --dataset <ds> --encoders <enc> --epochs 60 --device cpu`.
6. Summaries and statistics: `code/aggregate.py`, `code/stats.py`, `code/audit.py`.

The scripts are the exact versions that produced the results; default paths point to the TRUBA project directory
and must be changed (`--root`, `P=` in the SLURM files).

## Notes and limitations

- SSv2 has a single official split; variability is reported over seeds and test-video bootstrap.
- V-JEPA 2 was pre-trained (without labels) on data that include the SSv2 training videos and Kinetics; the SSv2 test set used here is the official validation set.
- For V-JEPA 2, shuffling or reversing the 8 time-step features tests only order use by the head, not order information inside the encoder.
- 171 of 45,614 SSv2 videos have fewer than 16 frames; sampled frames repeat for these.
- An undirected chain graph is invariant to frame reversal by construction, so the reversal test is uninformative for the GCN heads.

## Preliminary work

`preliminary/` contains the notebooks of the earlier study (2D CNN–LSTM, 3D CNNs, Transformers, Swin3D-T and graph
heads on custom class-balanced UCF101/HMDB51 subsets, and the first DINOv3/SigLIP 2 comparison). Those runs used a
different protocol and are not part of the reported results; see `preliminary/README_preliminary.md`.
