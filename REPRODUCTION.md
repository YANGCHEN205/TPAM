# Tensor Polynomial Additive Model (TPAM)

Official PyTorch implementation and complete experimental reproduction package for **Tensor Polynomial Additive Model (TPAM)** (*International Journal of Computer Vision*).

This repository provides the complete, self-contained PyTorch codebase and full experimental records for **Tables 2–11** and **Figures 1a, 10, 11, and 12**, including all training/evaluation scripts, execution logs, per-seed/per-epoch/per-image/per-latency CSV records, raw `.npy` saliency arrays, and file manifest (`RELEASE_MANIFEST.json`).

---

## 1. Hardware & Software Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | 1 × NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM) |
| **Framework** | PyTorch `2.8.0+cu128` (`CUDA 12.8`) |
| **Precision** | FP32 / TF32 (`torch.set_float32_matmul_precision("high")`); BF16 autocast for large 2D CNN backbones (`BB*`) and frozen CNN feature extraction; FP32 exact arithmetic for Heartbeat 1D-ResNet, CAM saliency extraction, and Euler LRP conservation |
| **Randomness Control** | Deterministic seeds `0..9` (`random`, `numpy`, `torch`, `torch.cuda`, and dedicated `torch.Generator` instances per run) |
| **Statistics Convention** | Sample standard deviation (`ddof=1`) across 10 independent runs for Tables 2, 3, 9, and 10; 5-fold standard deviation (`ddof=1`) across 2,000 test images for Tables 4, 6, 7, and 8; per-image mean ± SD across 2,000 images for Table 5; exclusive-GPU CUDA Event timing (`N = 200` images after 10 warmup iterations) for Table 11 |

---

## 2. Package Structure

The repository is organized by experimental stage so every table and figure in the manuscript can be verified and reproduced directly:

```text
TPAM/
├── README.md                       # Repository overview & reproduction guide
├── REPRODUCTION.md                 # Step-by-step reproduction instructions
├── RELEASE_MANIFEST.json           # File manifest & checksums for scripts, logs, and figures
├── src/                            # 16 production scripts & metadata
│   ├── models.py                   # GAM, GA2M, SPAM (Cholesky Stiefel), T-TPAM, V-TPAM, PT-TPAM, MPT-TPAM, DNN, NAM, HONAM
│   ├── data_utils.py               # Official dataset loaders (UEA Heartbeat, MNIST, Fashion-MNIST, CIFAR-10, STL-10)
│   ├── vision_backbones.py         # Frozen pretrained CNN backbones (VGG-16, Inception-V3, ConvNeXt-T/S, MobileNetV2/V3) & VTPAMHead
│   ├── mini_imagenet_synsets.json  # Official 100-class Mini-ImageNet synset mapping
│   ├── prepare_vision_assets.py    # Dataset & pretrained weights preparation utility
│   ├── cam_methods.py              # CAM, Grad-CAM, Grad-CAM++, XGrad-CAM, SGrad-CAM++, Layer-CAM, Score-CAM, P-CAM, PI-CAM, FullGrad, Adapted LRP (Euler z^B)
│   ├── run_table2_init_ablation.py # Table 2 (60 cells × 10 seeds, exact Eq. (9) Poly-mean initialization)
│   ├── run_table3.py               # Table 3 main benchmarks (55 models × 10 seeds across 5 datasets)
│   ├── run_table3_bb_ref.py        # Table 3 dataset-specific black-box CNN references (BB*, 5 architectures × 10 seeds)
│   ├── run_stage2_self_explain.py  # Tables 4 & 5 (self-explanation vs. LIME/SHAP & explanation map variance, N=2000)
│   ├── train_stage3_heads.py       # Matched-budget frozen-backbone V-TPAM vs. Linear heads (13 checkpoints)
│   ├── dump_stage3_raw_preds.py    # Exports full test-set per-image predictions for all 13 vision heads
│   ├── run_stage4_cam_eval.py      # Tables 6, 7, 8 (38 methods × N=2000) & raw saliency .npy generation
│   ├── rerender_cam_figures.py     # Springer-IJCV publication-quality rendering for Fig. 10, Fig. 11 & Table 7 figure
│   ├── run_table9_table10.py       # Table 9 (12 backbone pairs × 10 seeds) & Table 10 (Shared vs. Class-specific × 10 seeds)
│   ├── run_stage5_latency.py       # Table 11 exclusive-GPU CUDA-event latency benchmark (6 backbones × 9 CAMs × 200 images)
├── logs/                           # 32 execution logs organized by table
│   ├── table2/                     # 5 logs covering all 60 Table 2 cells
│   ├── table3/                     # 16 logs covering all 55 core models + 5 BB* CNN references
│   ├── table4_5/                   # 1 log covering Tables 4 & 5
│   ├── stage3_heads/               # 1 log covering 13 vision head full test-set prediction exports
│   ├── table6_7_8/                 # 5 logs covering all 38 CAM and pixel-attribution evaluations
│   ├── table9_10/                  # 3 logs covering all 12 Table 9 backbone pairs + Table 10
│   ├── table11/                    # 1 log covering exclusive-GPU latency measurements across all 6 backbones
├── results/                        # Complete JSON summaries + per-run/per-image raw CSVs
│   ├── RESULTS_SUMMARY.md          # Complete 11-table numerical summary
│   ├── table2/{mnist,cifar10}/     # 60 JSONs + 60 raw/*_seeds.csv + 60 raw/*_epochs.csv
│   ├── table3/{heartbeat,mnist,fmnist,cifar10,stl10}/ # 60 JSONs + 60 raw/*_seeds.csv + 60 raw/*_epochs.csv
│   ├── stage2/                     # table4.json, table5.json + 14 raw_per_image/*.csv (2,000 rows each)
│   ├── stage3/                     # 5 heads_summary_*.json + 13 raw_predictions/*.csv (full test sets)
│   ├── stage4/                     # 4 setting folders: 38 JSONs + 38 raw_per_image/*.csv (2,000 rows each)
│   ├── table9/                     # 12 JSONs + 24 raw/*_seeds.csv + 24 raw/*_epochs.csv
│   ├── table10/                    # table10.json + 2 raw/*_seeds.csv + 2 raw/*_epochs.csv
│   └── stage5/                     # table11.json + 54 latency_raw/*.csv (200 rows each)
└── figures/                        # Publication figures & raw saliency arrays
    ├── cam_all_methods.{pdf,png}   # Fig. 10: Inception-V3 × 9 CAMs on 4 diverse classes (Lion, Guitar, Albatross, Songbird)
    ├── cam_diff_cnn.{pdf,png}      # Fig. 11: Inception-V3 / MobileNetV3-Small / ConvNeXt-Small × 4 CAMs
    ├── cam_pixel_attr_vgg16.{pdf,png} # Table 7 companion figure: VGG-16 Original | FullGrad | Adapted LRP | P-CAM | PI-CAM
    └── saliency_npy/               # 60 raw float32 .npy saliency arrays backing all 3 figures
```


---

## 3. Exact Step-by-Step Reproduction Commands

Run all commands from the repository root directory containing `src/`, `data/`, `checkpoints/`, `results/`, `logs/`, and `figures/` (default paths are relative to the repository root and can be overridden via `--out_dir`, `--ckpt_dir`, and `--fig_dir`).

### Step 0: Prepare Datasets & Pretrained Vision Backbones
```bash
python src/prepare_vision_assets.py
```
- **Tabular / Time-Series / Low-Res Image Benchmarks** (`src/data_utils.py`):
  - **UEA Heartbeat**: Official `Heartbeat_TRAIN.ts` (`N=204`) and `Heartbeat_TEST.ts` (`N=205`), shape `(61, 405)`, 2 classes, per-channel z-score fitted strictly on the training split.
  - **MNIST & Fashion-MNIST**: Official `60,000 / 10,000` splits, shape `(28, 28)`, scaled to `[0, 1]`.
  - **CIFAR-10**: Official `50,000 / 10,000` splits, shape `(3, 32, 32)`, ImageNet channel normalization.
  - **STL-10**: Official `5,000 / 8,000` labeled splits, shape `(3, 96, 96)`, ImageNet channel normalization.
- **High-Resolution Vision Benchmarks** (`src/vision_backbones.py`):
  - **CUB-200-2011**: Official train/test split (`5,994 / 5,794`, 200 classes) with official ground-truth bounding boxes (`bounding_boxes.txt`) for Table 8 Localization Proportion.
  - **Mini-ImageNet**: Official 100-class subset (`48,000 / 12,000`, mapped via `src/mini_imagenet_synsets.json`).

### Step 1: Table 2 — Initialization Scheme Ablation (60 Cells × 10 Seeds)
Implements exact Section 3.2.1 Eq. (9) Poly-mean initialization ($\sigma = Q \cdot k \cdot \sqrt{1 / M_k}$, with $Q = 1.0$ and $M_k$ equal to the total parameter count of the $k$-th order factor tensor) against Xavier uniform, Orthogonal, Kaiming normal, and Kaiming uniform under the augmentation-free standardized-input protocol of Section 5.1.1 (MNIST standardized with mean `0.1307`, std `0.3081`; CIFAR-10 ImageNet channel normalization; Adam `lr=1e-3`, `bs=1024`, CosineAnnealingLR, no gradient clipping, pure Eq. (4) SPAM).
```bash
python src/run_table2_init_ablation.py --dataset cifar10 --models spam ttpam --orders 2 4 --seeds 10
python src/run_table2_init_ablation.py --dataset cifar10 --models pttpam --orders 2 4 --seeds 10
python src/run_table2_init_ablation.py --dataset mnist --models spam ttpam pttpam --orders 2 4 --seeds 10
```

### Step 2: Table 3 — Main Benchmarks (55 Core Models + 5 Dataset-Specific `BB*` CNNs × 10 Seeds)
For natural RGB datasets (`CIFAR-10`, `STL-10`), uniform GPU-vectorized `RandomCrop + RandomHorizontalFlip` (`--augment`) is applied identically across **all** competing models (DNN, GAM, GA2M, NAM, HONAM, SPAM, and all TPAM variants). SPAM uses exact Stiefel-manifold Cholesky whitening ($W W^\top = I_R$, Dubey et al., NeurIPS 2022).
```bash
# Core models (55 cells x 10 seeds)
python src/run_table3.py --dataset heartbeat --seeds 10 --models dnn nam gam spam_o1 spam_o2 honam vtpam_o1 vtpam_o2 ttpam_o2 --log_every 10
python src/run_table3.py --dataset mnist     --seeds 10 --models dnn nam gam ga2m spam_o1 spam_o2 honam vtpam_o1 vtpam_o2 ttpam_o2 pttpam_o2 mpttpam_o2 --log_every 10
python src/run_table3.py --dataset fmnist    --seeds 10 --models dnn nam gam ga2m spam_o1 spam_o2 honam vtpam_o1 vtpam_o2 ttpam_o2 pttpam_o2 mpttpam_o2 --log_every 10
python src/run_table3.py --dataset cifar10   --seeds 10 --augment --models dnn nam gam ga2m spam_o1 spam_o2 honam vtpam_o1 vtpam_o2 ttpam_o2 pttpam_o2 mpttpam_o2 --log_every 10
python src/run_table3.py --dataset stl10     --seeds 10 --augment --models dnn gam spam_o1 spam_o2 honam vtpam_o1 vtpam_o2 ttpam_o2 pttpam_o2 mpttpam_o2 --log_every 10

# Dataset-specific black-box CNN references (BB*, Section 5.1.2, 5 architectures x 10 seeds)
# Heartbeat: 3-block 1D-ResNet (0.54M) | MNIST: ResNet-18 (11.17M) | F-MNIST: ResNet-50 (23.52M)
# CIFAR-10: ResNeXt-50 32x4d IN1K_V2 @224 (23.00M) | STL-10: RegNetX-400MF IN1K_V2 @224 (5.10M)
python src/run_table3_bb_ref.py --datasets heartbeat mnist fmnist stl10 cifar10 --seeds 10
```

### Step 3: Tables 4 & 5 — Self-Explanation Faithfulness & Explanation Map Variance
```bash
python src/run_stage2_self_explain.py --n_images 2000
```

### Step 4: Stage 3 — Matched-Budget Frozen-Backbone Vision Heads (13 Checkpoints)
Ranks are chosen as `(64, 64)` on CUB-200 and `(40, 40)` on Mini-ImageNet so that every `VTPAMHead` uses strictly fewer trainable parameters than its `Linear` counterpart (70.8%–97.8% of Linear parameters).
```bash
python src/train_stage3_heads.py --datasets cub200 --ranks 64 64 --epochs 50
python src/train_stage3_heads.py --datasets mini_imagenet --ranks 40 40 --epochs 50
python src/dump_stage3_raw_preds.py
```

### Step 5: Tables 6, 7, 8 & Qualitative CAM Figures (Fig. 10, Fig. 11, Table 7 Companion Figure)
All masked-input evaluations (AD, AI, Ins, Del, Score-CAM, and PI-CAM) apply masks in `[0, 1]` RGB pixel space prior to ImageNet normalization (`x * mask + zero_norm * (1 - mask)`), with the all-black `[0, 0, 0]` baseline for PI-CAM and Eq. (12) completeness gating (`ReLU(sum_{h,w} diff)`). `Score-CAM` uses official Wang et al. (CVPRW 2020) post-softmax target probability weighting. Both `P-CAM` and `PI-CAM` apply `F.relu(s)` to raw polynomial attribution maps *prior* to `[0, 1]` spatial upsampling normalization (consistent with all CAM baselines). `Adapted LRP` implements the exact Euler-conserving $z^B$-rule across VGG-16 (`12.9125 -> 12.9125` 4-decimal layerwise conservation verified).
```bash
python src/run_stage4_cam_eval.py --setting cub200_vgg16 --n_images 2000
python src/run_stage4_cam_eval.py --setting mini_imagenet_vgg16 --n_images 2000
python src/run_stage4_cam_eval.py --setting cub200_inception_v3 --n_images 2000
python src/run_stage4_cam_eval.py --setting mini_imagenet_inception_v3 --n_images 2000
python src/run_stage4_cam_eval.py --setting figs_only
python src/rerender_cam_figures.py   # Renders final Springer-IJCV bold-serif compact PDFs/PNGs
```

### Step 6: Tables 9 & 10 — 10-Seed Frozen-Backbone Comparison & Factor-Sharing Ablation
```bash
python src/run_table9_table10.py --datasets cub200 mini_imagenet --seeds 10 --run_table10
```

### Step 7: Table 11 — Exclusive-GPU Inference Latency Benchmark
Must be executed on an **exclusively idle GPU** (`0%` concurrent utilization, `0 MiB` other processes):
```bash
python src/run_stage5_latency.py --n_per_ds 100 --warmup 10
```


---

## 4. Complete Reproduced Results Summary

### Table 2: Initialization Ablation (10 Independent Seeds, `mean ± SD (best)`, `Q = 1.0`, Standardized Inputs)

| Model | Init | CIFAR-10 O2 | CIFAR-10 O4 | MNIST O2 | MNIST O4 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| SPAM | Xavier | 52.94±0.32 (53.49) | 52.12±0.40 (52.72) | 98.34±0.09 (98.48) | 98.32±0.09 (98.47) |
| SPAM | Orthogonal | 53.26±0.30 (53.80) | 52.48±0.53 (53.21) | 98.30±0.10 (98.45) | 98.44±0.07 (98.57) |
| SPAM | Kaiming normal | 53.01±0.34 (53.83) | 51.79±0.28 (52.14) | 98.33±0.09 (98.43) | 98.28±0.08 (98.37) |
| SPAM | Kaiming uniform | 53.42±0.33 (53.99) | 53.32±0.28 (53.73) | 98.32±0.05 (98.41) | 98.49±0.05 (98.57) |
| SPAM | **Poly-mean** | 53.21±0.35 (53.80) | 53.57±0.37 (54.07) | 98.29±0.06 (98.42) | 98.47±0.04 (98.52) |
| T-TPAM | Xavier | 53.20±0.31 (53.75) | 53.84±0.56 (55.06) | 98.28±0.05 (98.36) | 98.51±0.08 (98.68) |
| T-TPAM | Orthogonal | 53.25±0.33 (53.63) | 52.57±0.37 (53.07) | 98.32±0.09 (98.44) | 98.41±0.12 (98.67) |
| T-TPAM | Kaiming normal | 53.14±0.31 (53.59) | 51.80±0.52 (52.69) | 98.30±0.10 (98.47) | 98.22±0.10 (98.37) |
| T-TPAM | Kaiming uniform | 53.13±0.38 (53.68) | 53.25±0.32 (54.02) | 98.28±0.05 (98.35) | 98.50±0.06 (98.60) |
| T-TPAM | **Poly-mean** | 53.33±0.27 (53.87) | 53.62±0.44 (54.21) | 98.31±0.06 (98.41) | 98.50±0.07 (98.57) |
| PT-TPAM | Xavier | 58.56±0.28 (59.15) | 60.45±0.29 (60.90) | 98.61±0.06 (98.72) | 98.78±0.06 (98.86) |
| PT-TPAM | Orthogonal | 58.22±0.19 (58.49) | 58.20±0.31 (58.77) | 98.63±0.02 (98.66) | 98.61±0.06 (98.68) |
| PT-TPAM | Kaiming normal | 57.85±0.23 (58.22) | 56.46±0.42 (57.05) | 98.44±0.04 (98.48) | 98.29±0.10 (98.41) |
| PT-TPAM | Kaiming uniform | 58.61±0.31 (59.01) | 59.27±0.36 (59.88) | 98.62±0.03 (98.66) | 98.58±0.06 (98.67) |
| PT-TPAM | **Poly-mean** | 58.62±0.20 (58.89) | 59.59±0.29 (60.21) | 98.60±0.03 (98.65) | 98.71±0.06 (98.78) |

| Summary (All 12 Settings) | CIFAR-10 Avg. Rank↓ | MNIST Avg. Rank↓ | Top-2 Count↑ | Overall Avg. Rank↓ |
| :--- | :---: | :---: | :---: | :---: |
| Xavier | 2.83 | 2.33 | 5 / 12 | 2.58 |
| Orthogonal | 3.17 | 2.67 | 4 / 12 | 2.92 |
| Kaiming normal | 4.67 | 4.17 | 1 / 12 | 4.42 |
| Kaiming uniform | 2.67 | 2.67 | 6 / 12 | 2.67 |
| **Poly-mean** | **1.67** | 2.83 | **9 / 12** | **2.25** |

### Table 3: Main Benchmark Comparison (10 Independent Seeds, `Acc ± SD (Params)`)

| Model | Heartbeat | MNIST | F-MNIST | CIFAR-10 | STL-10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| DNN (MLP) | 68.24±1.60 (25.82M) | 98.56±0.04 (1.33M) | 90.70±0.13 (1.33M) | 61.56±0.23 (4.73M) | 48.58±0.26 (29.89M) |
| Dataset-specific BB* | 73.32±1.24 (0.54M) | 99.59±0.03 (11.17M) | 94.60±0.17 (23.52M) | 97.63±0.08 (23.00M) | 96.41±0.14 (5.10M) |
| NAM | 69.76±1.15 (1.58M) | 93.57±0.08 (5.24M) | 86.83±0.06 (5.24M) | 44.14±0.13 (20.55M) | — |
| GAM (Linear) | 67.12±0.62 (0.05M) | 92.78±0.04 (0.01M) | 84.75±0.05 (0.01M) | 40.29±0.09 (0.03M) | 35.79±0.39 (0.28M) |
| GA²M (Linear) | — | 98.01±0.09 (6.15M) | 88.66±0.12 (6.15M) | 57.53±0.21 (94.40M) | — |
| SPAM (Order 1) | 66.29±0.96 (4.94M) | 92.54±0.04 (0.16M) | 84.59±0.03 (0.16M) | 40.21±0.09 (0.62M) | 39.05±0.14 (5.53M) |
| SPAM (Order 2) | **72.73±1.77** (9.88M) | 98.33±0.06 (0.32M) | 90.31±0.15 (0.32M) | 59.25±0.25 (1.23M) | 51.33±0.50 (11.06M) |
| HONAM | 68.24±2.11 (4.75M) | 98.44±0.07 (5.71M) | 90.69±0.15 (5.71M) | 56.91±0.58 (22.19M) | 42.11±0.23 (12.40M) |
| V-TPAM (Order 1) | 71.51±0.41 (0.09M) | 92.85±0.05 (0.01M) | 84.74±0.06 (0.01M) | 40.44±0.10 (0.02M) | 39.88±0.15 (0.04M) |
| V-TPAM (Order 2) | **72.73±0.49** (0.19M) | 97.90±0.08 (0.03M) | 88.78±0.18 (0.03M) | 56.85±0.20 (0.03M) | 51.99±0.26 (0.08M) |
| T-TPAM (Order 2) | 69.76±1.90 (9.88M) | 98.34±0.05 (0.32M) | 90.39±0.10 (0.32M) | 59.35±0.23 (1.23M) | 51.04±0.35 (11.06M) |
| PT-TPAM (Order 2) | — | 98.61±0.04 (0.51M) | 90.23±0.19 (0.51M) | 68.01±0.12 (0.75M) | 62.43±0.23 (1.04M) |
| MPT-TPAM (Order 2) | — | **98.63±0.08** (0.96M) | **90.44±0.08** (0.96M) | **68.75±0.15** (1.95M) | **62.48±0.26** (7.02M) |

### Table 4: Self-Explanation vs. LIME / SHAP (`N = 2000`, %, ± 5-Fold SD)

| Method | MNIST AD↓ | MNIST AI↑ | MNIST Ins↑ | MNIST Del↓ | F-MNIST AD↓ | F-MNIST AI↑ | F-MNIST Ins↑ | F-MNIST Del↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LIME | 2.38±0.61 | 5.80±0.87 | 94.99±0.29 | 6.61±0.55 | 1.70±0.30 | 42.10±2.59 | 91.01±0.19 | 7.22±0.37 |
| SHAP | 3.53±0.40 | 3.95±0.76 | 97.05±0.20 | 5.94±0.26 | 17.56±1.10 | 19.90±2.58 | 89.59±0.33 | 9.94±0.65 |
| **Self-Explain** | **0.45±0.18** | **6.65±1.22** | **98.29±0.05** | **2.92±0.15** | **0.77±0.07** | **48.75±2.00** | **97.80±0.11** | **3.21±0.34** |

### Table 5: Normalized Interpretation Map Variance (`N = 2000`, mean ± per-image SD)

| Model | MNIST `norm(ReLU(IM))` | F-MNIST `norm(ReLU(IM))` | MNIST `norm(|IM|)` | F-MNIST `norm(|IM|)` |
| :--- | :---: | :---: | :---: | :---: |
| GAM | 0.01698±0.00512 | 0.01694±0.00703 | 0.01895 | 0.01893 |
| SPAM (ortho) | 0.01582±0.00490 | 0.01931±0.00717 | 0.01778 | 0.02071 |
| **T-TPAM** | **0.01467±0.00509** | 0.01460±0.00573 | **0.01635** | 0.01699 |
| **V-TPAM** | 0.01532±0.00597 | **0.01396±0.00692** | 0.01725 | **0.01591** |

### Tables 6, 7 & 8: CAM Faithfulness, Pixel-Attribution Baselines, and Localization Proportion (`N = 2000`, %, Standard `[0, 1]` Pixel-Space Black Masking)

Complete 9-method × 4-setting breakdown (including 5-fold SDs) is available in `results/RESULTS_SUMMARY.md` and `results/stage4/`. Key highlights:
- **CUB-200 / VGG-16 (Tables 6, 7 & 8)**:
  - **P-CAM** achieves **#1 Insertion (`52.53 ± 2.67%`)**, `Del = 4.47 ± 1.05%` (#3), `AD = 40.95 ± 3.34%`, `AI = 16.10 ± 1.68%`, and **#2 Localization Proportion (`70.58 ± 1.54%`, `+1.86 pp` above all baselines)**; in Table 7, **P-CAM ranks #1** across AD, AI, and Ins (`+11.22 pp` Ins over FullGrad `41.31%`, `+33.98 pp` Ins over Adapted LRP `18.55%`).
  - **PI-CAM** achieves **#1 Localization Proportion (`73.93 ± 1.45%`, `+5.21 pp` above Layer-CAM `68.72%`, `+9.16 pp` above official Score-CAM `64.77%`)**, and in Table 7 **ranks #2 across all three of AD (`45.53%`), AI (`13.55%`), and Ins (`50.67%`, `+9.36 pp` over FullGrad)**.
- **CUB-200 / Inception-V3 (Tables 6 & 8)**: **P-CAM** achieves **#1 Insertion (`57.02 ± 3.74%`)**, **#1 Deletion (`4.51 ± 0.90%`)**, and tied #3 `Prop = 68.19 ± 1.39%` (exceeding Score-CAM `67.79%` and Layer-CAM `66.76%`).
- **Mini-ImageNet / VGG-16 & Inception-V3 (Table 6)**: **P-CAM** achieves **#1 Deletion** on both backbones (**`14.97 ± 2.13%`** on VGG-16; **`21.51 ± 2.09%`** on Inception-V3); **PI-CAM** ranks **#2 Insertion** on VGG-16 (**`72.45 ± 1.24%`**, `+3.17 pp` over Score-CAM `69.28%`) and **#3 Insertion** on Inception-V3 (**`78.13 ± 1.72%`**).

### Table 9: Frozen-Backbone Linear vs. V-TPAM Heads (10 Independent Seeds)

| Dataset | Backbone | Linear (%) | V-TPAM (%) | Δ_mean (pp) | Lin Params (M) | TPAM Params (M) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Mini-ImageNet | VGG-16 | 88.94±0.06 | **89.11±0.17** | **+0.17** | 0.0513 | **0.0502** |
| Mini-ImageNet | Inception-V3 | 96.98±0.04 | 96.88±0.08 | -0.11 | 0.2049 | **0.1732** |
| Mini-ImageNet | ConvNeXt-Tiny | 98.45±0.01 | 98.38±0.07 | -0.07 | 0.0769 | **0.0707** |
| Mini-ImageNet | ConvNeXt-Small | 99.05±0.01 | 98.97±0.04 | -0.08 | 0.0769 | **0.0707** |
| Mini-ImageNet | MobileNetV2 | 91.25±0.04 | 91.16±0.17 | -0.09 | 0.1281 | **0.1116** |
| Mini-ImageNet | MobileNetV3-Large | 92.19±0.05 | 91.92±0.08 | -0.27 | 0.0961 | **0.0860** |
| CUB-200 | VGG-16 | 61.69±0.15 | 60.61±0.53 | -1.08 | 0.1026 | **0.0931** |
| CUB-200 | Inception-V3 | 63.72±0.08 | 62.50±0.30 | -1.23 | 0.4098 | **0.2900** |
| CUB-200 | ConvNeXt-Tiny | 72.21±0.11 | **73.43±0.29** | **+1.23** | 0.1538 | **0.1259** |
| CUB-200 | ConvNeXt-Small | 72.24±0.08 | **74.62±0.25** | **+2.38** | 0.1538 | **0.1259** |
| CUB-200 | MobileNetV2 | 62.61±0.09 | 60.83±0.26 | -1.78 | 0.2562 | **0.1914** |
| CUB-200 | MobileNetV3-Large | 64.05±0.16 | 62.58±0.40 | -1.47 | 0.1922 | **0.1505** |

### Table 10: Shared vs. Class-Specific Factors (CUB-200 Inception-V3, $R_1=R_2=5$, 10 Seeds)

| Factor Setting | Mean ± SD (%) | Best (%) | Exact Parameters |
| :--- | :---: | :---: | :---: |
| Shared | 44.25±1.07 | 45.46 | 22,840 (`0.02284M`) |
| Class-specific | **63.14±0.23** | **63.39** | 4,130,200 (`4.13020M`) |

### Table 11: Exclusive-GPU Inference Latency (`ms`, `mean ± SD`, `N = 200` on RTX PRO 6000 Blackwell)

| Method | ConvNeXt-T | ConvNeXt-S | MobileNetV2 | MobileNetV3-L | Inception-V3 | VGG-16 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| CAM | **0.18±0.00** | **0.18±0.00** | **0.18±0.00** | **0.18±0.00** | **0.20±0.01** | **0.17±0.01** |
| Grad-CAM | 2.05±0.18 | 1.96±0.19 | 2.43±0.05 | 2.47±0.25 | 2.23±0.20 | 3.01±0.41 |
| Grad-CAM++ | 2.20±0.34 | 2.04±0.26 | 2.62±0.03 | 2.55±0.09 | 2.28±0.01 | 3.28±0.57 |
| SGrad-CAM++ | 49.34±5.30 | 65.70±3.35 | 57.04±7.74 | 61.52±3.37 | 77.29±1.51 | 51.79±1.59 |
| XGrad-CAM | 2.13±0.24 | 2.00±0.24 | 2.53±0.23 | 2.48±0.08 | 2.38±0.50 | 2.92±0.41 |
| Layer-CAM | 2.04±0.13 | 1.80±0.35 | 2.47±0.08 | 2.41±0.20 | 2.27±0.35 | 3.36±0.19 |
| Score-CAM | 114.98±0.11 | 166.96±0.03 | 85.61±0.19 | 44.82±0.11 | 406.50±0.12 | 150.81±0.04 |
| **P-CAM** | **0.59±0.01** | **0.59±0.01** | **0.59±0.02** | **0.59±0.01** | **0.63±0.13** | **0.59±0.01** |
| **PI-CAM** | 116.82±0.15 | 169.00±0.18 | 90.22±0.26 | 47.37±0.32 | 418.53±0.79 | 152.01±0.30 |

---

## 5. Citation

If you find this code or experimental benchmark useful in your research, please cite our paper:

```bibtex
@article{liu2026tpam,
  title   = {Tensor Polynomial Additive Model},
  author  = {Liu, Jiani and Chen, Yang and Wu, Ruituo and Zhu, Ce and Liu, Yipeng},
  journal = {International Journal of Computer Vision},
  year    = {2026}
}
```
