> **Preliminary material.** These notebooks belong to the earlier version of the study (custom class-balanced subsets of UCF101/HMDB51). They are kept for transparency and are **not** used for the results reported in the main README, which come from the official-split experiment (v2).

# When Do Temporal and Graph-Based Heads Help?

Code accompanying the manuscript **"When Do Temporal and Graph-Based Heads Help? A Multi-Backbone Analysis of Video Action Recognition with Frozen Visual Representations"** (B. Uyar, Ege University; submitted to *The Visual Computer*).

The study has two parts:

- **Study A** is a broad architectural comparison of CNN–LSTM/BiLSTM pipelines, 3D CNNs, frame-feature Transformers, Swin3D-T and several graph-based heads (Temporal, Adaptive, Attention-pool GCN, GAT, Similarity Top-k GCN).
- **Study B** is a controlled analysis. Three frozen image encoders (EfficientNet-B3, DINOv3 ViT-S/16, SigLIP 2 ViT-B/16) are paired with six matched heads (mean-pool, Temporal GCN, Similarity GCN, Random-k GCN, Transformer, BiLSTM) and evaluated over 3 seeds on 2 datasets, for 108 runs in total.

## Repository layout

```
study_a/
  ucf101/   recurrent/  cnn3d/  graph/  transformer/
  hmdb51/   recurrent/  cnn3d/  graph/  transformer/
study_b/
  study_b_frozen_encoders_six_heads.ipynb
results/
  study_b_runs.csv       # one row per Study B run (108 rows)
  study_b_summary.csv    # mean / std per dataset x encoder x head
```

All notebooks were run on Google Colab (T4 GPU). Cell outputs have been cleared.

## Data and splits

| Dataset | Source used | Classes | Videos / class | Train / Val / Test |
|---|---|---|---|---|
| UCF101 subset | UCF101 (official `UCF101.rar`; HF mirror `MichiganNLP/ucf-101` used for Study B) | 40 | 90 | 2,400 / 600 / 600 (60/15/15 per class) |
| HMDB51 | Kaggle `easonlll/hmdb51` (JPEG frame folders) | 51 | 100 | 3,570 / 765 / 765 (70/15/15 per class) |

- The partitions are **custom and class-balanced**. They are not the official benchmark splits.
- The video selection and split are generated in each notebook from the seed (42, 2026, 3047). The class lists appear in the notebooks.
- The Study B notebook reproduces the Study A selection and split code exactly.
- No video data is included in this repository.
- HMDB51 download requires your own `kaggle.json`. **Never commit it.**

## Study B usage

1. Open `study_b/study_b_frozen_encoders_six_heads.ipynb` in Colab.
2. Add an `HF_TOKEN` secret. DINOv3 is a gated model on Hugging Face, so you also need to accept its licence first.
3. Set `BACKBONES` (`effnet_b3`, `dinov3_vits16`, `siglip2_b16`) and `DATASETS` (`ucf101`, `hmdb51k`) in the configuration cell.
4. Run all cells.

How the notebook runs:

- Frame features are cached once to Google Drive, and the heads are then trained on the cached features.
- Runs are resumable: finished runs are skipped.

## Study B results (test accuracy %, mean ± SD over 3 seeds)

**UCF101 (40 classes)**

| Encoder | Mean-pool | Temporal GCN | Similarity GCN | Random-k GCN | Transformer | BiLSTM |
|---|---|---|---|---|---|---|
| EfficientNet-B3 | 96.39 ± 0.77 | 95.39 ± 0.98 | 95.22 ± 1.02 | 96.00 ± 1.32 | 96.61 ± 0.70 | 96.39 ± 0.59 |
| DINOv3 ViT-S/16 | 97.67 ± 0.17 | 97.22 ± 0.63 | 97.39 ± 0.38 | 96.28 ± 0.42 | 97.22 ± 0.63 | 96.67 ± 0.67 |
| SigLIP 2 ViT-B/16 | 98.83 ± 0.34 | 98.22 ± 0.35 | 98.61 ± 0.26 | 98.28 ± 1.18 | 98.89 ± 0.10 | 98.89 ± 0.35 |

**HMDB51 (51 classes)**

| Encoder | Mean-pool | Temporal GCN | Similarity GCN | Random-k GCN | Transformer | BiLSTM |
|---|---|---|---|---|---|---|
| EfficientNet-B3 | 68.06 ± 1.40 | 64.97 ± 0.82 | 65.32 ± 0.60 | 65.05 ± 0.87 | 66.58 ± 1.71 | 66.93 ± 0.13 |
| DINOv3 ViT-S/16 | 72.42 ± 1.81 | 71.72 ± 1.84 | 71.98 ± 0.42 | 71.07 ± 0.79 | 72.68 ± 1.71 | 73.33 ± 0.23 |
| SigLIP 2 ViT-B/16 | 79.30 ± 1.37 | 77.82 ± 1.33 | 77.47 ± 2.50 | 76.60 ± 1.07 | 79.96 ± 1.78 | 77.47 ± 1.51 |

Main finding: neither GCN head outperforms mean-pooling in any of the six encoder–dataset conditions. The choice of encoder dominates performance.

## Study A notes

- Frame sampling and optimisation settings differ between model families. See Section 4.3 of the manuscript.
- **Checkpoint selection differs between notebooks:**
  - All HMDB51 notebooks restore the validation-best checkpoint. So do the UCF101 recurrent, 3D CNN, Transformer and Swin3D-T notebooks.
  - The single-run UCF101 graph notebooks evaluate the final-epoch model.
- Known issue (pending re-run): for **UCF101 EfficientNet-B3 + Temporal GCN** and **EfficientNet-B3 + Attention-pool GCN**, the recorded test output matches the ResNet18 run exactly. It is most likely a stale cell output. Both runs will be repeated.

## Requirements

See `requirements.txt`. The notebooks install their own dependencies with `pip` in the first cell.

## Citation

The manuscript is under review; a citation will be added after publication.
