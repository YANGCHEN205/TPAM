import argparse
import csv
import datetime
import json
import os
import time
from typing import Dict, Any, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from cam_methods import (
    cam_baseline,
    grad_cam,
    grad_cam_pp,
    xgrad_cam,
    sgrad_cam_pp,
    layer_cam,
    score_cam,
    p_cam,
    pi_cam,
    fullgrad_vgg16,
    adapted_lrp_vgg16,
)
from vision_backbones import (
    CUB200Dataset,
    MiniImageNetDataset,
    FrozenCNNBackbone,
    VTPAMHead,
    FrozenBackboneTPAMClassifier,
    IMAGENET_MEAN,
    IMAGENET_STD,
)


ALL_9_CAMS = [
    "CAM",
    "Grad-CAM",
    "Grad-CAM++",
    "XGrad-CAM",
    "SGrad-CAM++",
    "Layer-CAM",
    "Score-CAM",
    "P-CAM",
    "PI-CAM",
]


def load_classifier(ds_name: str, bb_name: str, ckpt_dir: str, device: torch.device):
    ckpt_path = os.path.join(ckpt_dir, f"{ds_name}_{bb_name}_tpam.pt")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    bb = FrozenCNNBackbone(bb_name).to(device)
    head = VTPAMHead(tuple(ck["feature_shape"]), int(ck["num_classes"]), ranks=tuple(ck["ranks"]), dropout=0.0).to(device)
    head.load_state_dict(ck["tpam_state_dict"])
    head.eval()
    lin_fc = nn.Linear(ck["feature_shape"][0], int(ck["num_classes"])).to(device)
    # linear_state_dict has keys fc.weight, fc.bias
    lin_sd = {k.replace("fc.", ""): v for k, v in ck["linear_state_dict"].items()}
    lin_fc.load_state_dict(lin_sd)
    lin_fc.eval()
    clf = FrozenBackboneTPAMClassifier(bb, head).to(device)
    clf.eval()
    return clf, lin_fc, ck


def run_single_method(method: str, clf: FrozenBackboneTPAMClassifier, lin_fc: nn.Linear,
                      x: torch.Tensor, target: torch.Tensor, feat: torch.Tensor,
                      baseline_feat: torch.Tensor, chunk_size: int = 256) -> torch.Tensor:
    if method == "CAM":
        return cam_baseline(clf, x, target, feat=feat, linear_fc=lin_fc)
    elif method == "Grad-CAM":
        return grad_cam(clf, x, target, feat=feat)
    elif method == "Grad-CAM++":
        return grad_cam_pp(clf, x, target, feat=feat)
    elif method == "XGrad-CAM":
        return xgrad_cam(clf, x, target, feat=feat)
    elif method == "SGrad-CAM++":
        return sgrad_cam_pp(clf, x, target, n_samples=10)
    elif method == "Layer-CAM":
        return layer_cam(clf, x, target, feat=feat)
    elif method == "Score-CAM":
        return score_cam(clf, x, target, feat=feat, chunk_size=chunk_size)
    elif method == "P-CAM":
        return p_cam(clf, x, target, feat=feat)
    elif method == "PI-CAM":
        return pi_cam(clf, x, target, feat=feat, chunk_size=chunk_size, baseline_feat=baseline_feat)
    elif method == "FullGrad":
        return fullgrad_vgg16(clf, x, target)
    elif method == "Adapted LRP":
        return adapted_lrp_vgg16(clf, x, target)
    else:
        raise ValueError(f"Unknown method: {method}")


@torch.no_grad()
def eval_batch_metrics(clf: FrozenBackboneTPAMClassifier, x: torch.Tensor,
                       target: torch.Tensor, sal_maps: torch.Tensor,
                       bboxes: torch.Tensor = None, n_steps: int = 20) -> Dict[str, np.ndarray]:
    """Compute per-image AD(%), AI(%), Ins(%), Del(%), and optional Proportion(%)."""
    B, _, H, W = x.shape
    D = H * W
    device = x.device

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        orig_probs = F.softmax(clf(x).float(), dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        masked_probs = F.softmax(clf(x * sal_maps.unsqueeze(1)).float(), dim=1).gather(1, target.unsqueeze(1)).squeeze(1)

    ad = (torch.clamp(orig_probs - masked_probs, min=0.0) / (orig_probs + 1e-8)) * 100.0
    ai = (masked_probs > orig_probs).float() * 100.0

    # Insertion & Deletion (n_steps+1 points from 0% to 100%)
    order = sal_maps.flatten(1).argsort(dim=1, descending=True)  # (B, H*W)
    step_sizes = np.linspace(0, D, n_steps + 1, dtype=int)
    ins_curves = torch.zeros((B, n_steps + 1), device=device)
    del_curves = torch.zeros((B, n_steps + 1), device=device)
    b_idx = torch.arange(B, device=device).unsqueeze(1)

    for s_i, k in enumerate(step_sizes):
        mask = torch.zeros((B, D), device=device)
        if k > 0:
            mask[b_idx, order[:, :k]] = 1.0
        mask_img = mask.view(B, 1, H, W)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            p_ins = F.softmax(clf(x * mask_img).float(), dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
            p_del = F.softmax(clf(x * (1.0 - mask_img)).float(), dim=1).gather(1, target.unsqueeze(1)).squeeze(1)
        ins_curves[:, s_i] = p_ins
        del_curves[:, s_i] = p_del

    xs = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    ins_auc = torch.trapz(ins_curves, xs, dim=1) * 100.0
    del_auc = torch.trapz(del_curves, xs, dim=1) * 100.0

    out = {
        "AD": ad.cpu().numpy(),
        "AI": ai.cpu().numpy(),
        "Ins": ins_auc.cpu().numpy(),
        "Del": del_auc.cpu().numpy(),
    }

    if bboxes is not None:
        props = np.zeros(B, dtype=np.float64)
        maps_np = sal_maps.cpu().numpy()
        bb_np = bboxes.cpu().numpy()
        for i in range(B):
            x1 = int(round(bb_np[i, 0] * W))
            y1 = int(round(bb_np[i, 1] * H))
            x2 = max(x1 + 1, int(round(bb_np[i, 2] * W)))
            y2 = max(y1 + 1, int(round(bb_np[i, 3] * H)))
            m = np.maximum(maps_np[i], 0.0)
            tot = float(m.sum())
            in_box = float(m[y1:y2, x1:x2].sum())
            props[i] = 100.0 * (in_box / (tot + 1e-8))
        out["Proportion"] = props

    return out


def summarize_array(arr: np.ndarray) -> Dict[str, float]:
    folds = np.array_split(arr, 5)
    fmeans = np.array([f.mean() for f in folds], dtype=np.float64)
    return {
        "mean": round(float(arr.mean()), 4),
        "sd_5fold": round(float(fmeans.std(ddof=1)), 4),
        "se": round(float(arr.std(ddof=1) / np.sqrt(len(arr))), 4),
        "n": int(len(arr)),
    }


def evaluate_setting(ds_name: str, bb_name: str, methods: List[str], n_images: int,
                     ckpt_dir: str, out_dir: str, device: torch.device, force: bool = False):
    clf, lin_fc, ck = load_classifier(ds_name, bb_name, ckpt_dir, device)
    input_size = clf.backbone.input_size

    if ds_name == "cub200":
        full_ds = CUB200Dataset(train=False, input_size=input_size, return_bbox=True)
        has_bbox = True
    else:
        full_ds = MiniImageNetDataset(train=False, input_size=input_size, return_path=False)
        has_bbox = False

    rng = np.random.RandomState(42)
    sel_idx = sorted(rng.choice(len(full_ds), size=min(n_images, len(full_ds)), replace=False).tolist())
    sub_ds = Subset(full_ds, sel_idx)

    xb_ones = torch.ones((1, 3, input_size, input_size), device=device)
    with torch.no_grad():
        baseline_feat = clf.backbone(xb_ones)

    setting_dir = os.path.join(out_dir, f"{ds_name}_{bb_name}")
    os.makedirs(setting_dir, exist_ok=True)

    for method in methods:
        safe_m = method.lower().replace(" ", "_").replace("+", "p").replace("-", "_")
        out_path = os.path.join(setting_dir, f"{safe_m}.json")
        if (not force) and os.path.exists(out_path):
            old = json.load(open(out_path))
            print(f"  ==> SKIP {ds_name}/{bb_name}/{method}: AD={old['AD']['mean']:.2f} AI={old['AI']['mean']:.2f} Ins={old['Ins']['mean']:.2f} Del={old['Del']['mean']:.2f}", flush=True)
            continue

        t0 = time.time()
        # Batch sizes tailored to 96GB Blackwell VRAM for maximum throughput
        if method in ("Score-CAM", "PI-CAM"):
            bs = 8
            chunk = 512
        elif method in ("FullGrad", "Adapted LRP", "SGrad-CAM++"):
            bs = 32
            chunk = 256
        else:
            bs = 64
            chunk = 256

        loader = DataLoader(sub_ds, batch_size=bs, shuffle=False, num_workers=4, pin_memory=True)
        agg: Dict[str, List[np.ndarray]] = {"AD": [], "AI": [], "Ins": [], "Del": []}
        if has_bbox:
            agg["Proportion"] = []
        all_y_true: List[np.ndarray] = []
        all_y_pred: List[np.ndarray] = []

        done_n = 0
        for batch in loader:
            if has_bbox:
                xb, yb, bbb, _ = batch
                bbb = bbb.to(device)
            else:
                xb, yb = batch
                bbb = None
            xb = xb.to(device, non_blocking=True)
            with torch.no_grad():
                feat, logits = clf.forward_with_feat(xb)
                preds = logits.argmax(dim=1)

            sal = run_single_method(method, clf, lin_fc, xb, preds, feat, baseline_feat, chunk_size=chunk)
            res = eval_batch_metrics(clf, xb, preds, sal.detach(), bboxes=bbb, n_steps=20)
            for k in agg:
                agg[k].append(res[k])
            all_y_true.append(yb.numpy())
            all_y_pred.append(preds.cpu().numpy())
            done_n += xb.size(0)
            if method in ("Score-CAM", "PI-CAM") and (done_n % 400 == 0 or done_n == len(sub_ds)):
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"    [{ts}] [{ds_name}/{bb_name}/{method}] {done_n}/{len(sub_ds)} ({time.time()-t0:.1f}s)", flush=True)

        concat_agg = {k: np.concatenate(parts, axis=0) for k, parts in agg.items()}
        y_true_arr = np.concatenate(all_y_true, axis=0)
        y_pred_arr = np.concatenate(all_y_pred, axis=0)

        # Save detailed 2,000-row per-image raw CSV for full reproducibility
        raw_csv_dir = os.path.join(setting_dir, "raw_per_image")
        os.makedirs(raw_csv_dir, exist_ok=True)
        raw_csv_path = os.path.join(raw_csv_dir, f"{safe_m}.csv")
        cols = ["row_idx", "dataset_idx", "true_label", "pred_label", "AD", "AI", "Ins", "Del"] + (["Proportion"] if has_bbox else [])
        with open(raw_csv_path, "w", newline="") as cf:
            writer = csv.writer(cf)
            writer.writerow(cols)
            for idx_i in range(len(sub_ds)):
                row_vals = [
                    idx_i, sel_idx[idx_i], int(y_true_arr[idx_i]), int(y_pred_arr[idx_i]),
                    round(float(concat_agg["AD"][idx_i]), 6),
                    round(float(concat_agg["AI"][idx_i]), 6),
                    round(float(concat_agg["Ins"][idx_i]), 6),
                    round(float(concat_agg["Del"][idx_i]), 6),
                ]
                if has_bbox:
                    row_vals.append(round(float(concat_agg["Proportion"][idx_i]), 6))
                writer.writerow(row_vals)

        summary = {
            "dataset": ds_name,
            "backbone": bb_name,
            "method": method,
            "norm_convention": "ReLU_before_minmax_01",
            "n_images": len(sub_ds),
            "tpam_acc": ck["tpam_acc"],
            "wall_sec": round(time.time() - t0, 1),
            "raw_csv": raw_csv_path,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        }
        for k, arr in concat_agg.items():
            summary[k] = summarize_array(arr)

        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        prop_str = f" Prop={summary['Proportion']['mean']:.2f}±{summary['Proportion']['sd_5fold']:.2f}" if has_bbox else ""
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  ==> [{ts}] [{ds_name}/{bb_name}/{method:11s}] AD={summary['AD']['mean']:5.2f} AI={summary['AI']['mean']:5.2f} Ins={summary['Ins']['mean']:5.2f} Del={summary['Del']['mean']:5.2f}{prop_str} ({summary['wall_sec']:.1f}s) -> {raw_csv_path}", flush=True)

    del clf, lin_fc
    torch.cuda.empty_cache()


def denorm_image(x_chw: torch.Tensor) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    img = x_chw.cpu().numpy() * std + mean
    return np.clip(img.transpose(1, 2, 0), 0.0, 1.0)


def overlay_heatmap(img_hwc: np.ndarray, sal_hw: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    cmap = plt.get_cmap("jet")
    hm = cmap(np.clip(sal_hw, 0.0, 1.0))[:, :, :3]
    out = (1.0 - alpha) * img_hwc + alpha * hm
    return np.clip(out, 0.0, 1.0)


def generate_fig10_and_fig11(ckpt_dir: str, fig_dir: str, out_dir: str, device: torch.device):
    """Regenerate Fig. 10 (Inception-V3 x 9 CAMs) and Fig. 11 (3 backbones x 4 CAMs),
    saving raw .npy saliency arrays for full reproducibility.
    """
    os.makedirs(fig_dir, exist_ok=True)
    npy_dir = os.path.join(fig_dir, "saliency_npy")
    os.makedirs(npy_dir, exist_ok=True)

    print("\n=== Regenerating Fig. 10 (Inception-V3 x 9 CAMs, 4 test images) ===", flush=True)
    clf_inc_cub, lin_inc_cub, _ = load_classifier("cub200", "inception_v3", ckpt_dir, device)
    clf_inc_mini, lin_inc_mini, _ = load_classifier("mini_imagenet", "inception_v3", ckpt_dir, device)

    ds_cub = CUB200Dataset(train=False, input_size=299, return_bbox=True)
    ds_mini = MiniImageNetDataset(train=False, input_size=299, return_path=True)

    # Pick 2 diverse non-bird Mini-ImageNet classes (Lion, Electric Guitar) + 2 distinct CUB-200 birds
    selected_rows = [
        ("mini", clf_inc_mini, lin_inc_mini, ds_mini[3240][0], "Mini-ImageNet #1 (Lion)"),
        ("mini", clf_inc_mini, lin_inc_mini, ds_mini[6240][0], "Mini-ImageNet #2 (Electric Guitar)"),
        ("cub", clf_inc_cub, lin_inc_cub, ds_cub[20][0], "CUB-200 #1 (Albatross)"),
        ("cub", clf_inc_cub, lin_inc_cub, ds_cub[1200][0], "CUB-200 #2 (Songbird)"),
    ]

    xb_ones = torch.ones((1, 3, 299, 299), device=device)
    with torch.no_grad():
        base_feat_inc = clf_inc_cub.backbone(xb_ones)
    fig, axes = plt.subplots(4, 9, figsize=(18, 8.2))
    col_labels = ["CAM", "GradCAM", "GradCAM++", "XGradCAM", "SGradCAM++", "LayerCAM", "ScoreCAM", "P-CAM", "PI-CAM"]

    for r_idx, (tag, clf, lin_fc, x_chw, desc) in enumerate(selected_rows):
        x = x_chw.unsqueeze(0).to(device)
        with torch.no_grad():
            feat, logits = clf.forward_with_feat(x)
            pred = logits.argmax(dim=1)
        img_rgb = denorm_image(x_chw)
        row_maps = {}
        for c_idx, m in enumerate(ALL_9_CAMS):
            sal = run_single_method(m, clf, lin_fc, x, pred, feat, base_feat_inc, chunk_size=256)[0].detach().cpu().numpy()
            row_maps[m] = sal
            np.save(os.path.join(npy_dir, f"fig10_row{r_idx}_{m.replace(' ','_')}.npy"), sal)
            ov = overlay_heatmap(img_rgb, sal, alpha=0.5)
            ax = axes[r_idx, c_idx]
            ax.imshow(ov)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(col_labels[c_idx], fontsize=10)

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(fig_dir, "cam_all_methods.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "cam_all_methods.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    del clf_inc_cub, clf_inc_mini
    torch.cuda.empty_cache()

    print("\n=== Regenerating Fig. 11 (3 backbones x 4 CAMs on CUB-200) ===", flush=True)
    fig11_specs = [
        ("Inception-V3", "inception_v3", 299),
        ("MobileNetV3-Small", "mobilenet_v3_s", 224),
        ("ConvNeXt-Small", "convnext_s", 224),
    ]
    fig11_methods = ["CAM", "Layer-CAM", "P-CAM", "PI-CAM"]
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))

    for r_idx, (label, bb_name, sz) in enumerate(fig11_specs):
        clf, lin_fc, _ = load_classifier("cub200", bb_name, ckpt_dir, device)
        ds_sz = CUB200Dataset(train=False, input_size=sz, return_bbox=True)
        x_chw = ds_sz[20][0]
        x = x_chw.unsqueeze(0).to(device)
        with torch.no_grad():
            feat, logits = clf.forward_with_feat(x)
            pred = logits.argmax(dim=1)
            base_feat = clf.backbone(torch.ones((1, 3, sz, sz), device=device))
        img_rgb = denorm_image(x_chw)
        row_maps = {}
        for c_idx, m in enumerate(fig11_methods):
            sal = run_single_method(m, clf, lin_fc, x, pred, feat, base_feat, chunk_size=256)[0].detach().cpu().numpy()
            row_maps[m] = sal
            np.save(os.path.join(npy_dir, f"fig11_{bb_name}_{m.replace(' ','_')}.npy"), sal)
            ov = overlay_heatmap(img_rgb, sal, alpha=0.5)
            ax = axes[r_idx, c_idx]
            ax.imshow(ov)
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.set_title(m, fontsize=11)
            if c_idx == 0:
                ax.set_ylabel(label, fontsize=10)
        del clf, lin_fc
        torch.cuda.empty_cache()

    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(fig_dir, "cam_diff_cnn.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "cam_diff_cnn.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Companion VGG-16 Table 7 qualitative figure: Original | FullGrad | Adapted LRP | P-CAM | PI-CAM
    print("\n=== Generating Table 7 Companion Figure (VGG-16 CUB-200: FullGrad & Adapted LRP vs P-CAM & PI-CAM) ===", flush=True)
    clf_vgg, lin_vgg, _ = load_classifier("cub200", "vgg16", ckpt_dir, device)
    ds_cub_224 = CUB200Dataset(train=False, input_size=224, return_bbox=True)
    with torch.no_grad():
        base_feat_vgg = clf_vgg.backbone(torch.ones((1, 3, 224, 224), device=device))

    t7_indices = [20, 1200, 2500]
    t7_methods = ["FullGrad", "Adapted LRP", "P-CAM", "PI-CAM"]
    fig, axes = plt.subplots(len(t7_indices), 5, figsize=(12.5, 7.2))
    for r_idx, ds_i in enumerate(t7_indices):
        x_chw = ds_cub_224[ds_i][0]
        x = x_chw.unsqueeze(0).to(device)
        with torch.no_grad():
            feat, logits = clf_vgg.forward_with_feat(x)
            pred = logits.argmax(dim=1)
        img_rgb = denorm_image(x_chw)
        axes[r_idx, 0].imshow(img_rgb)
        axes[r_idx, 0].axis("off")
        if r_idx == 0:
            axes[r_idx, 0].set_title("Original", fontsize=11)
        row_maps = {}
        for c_idx, m in enumerate(t7_methods):
            sal = run_single_method(m, clf_vgg, lin_vgg, x, pred, feat, base_feat_vgg, chunk_size=256)[0].detach().cpu().numpy()
            row_maps[m] = sal
            np.save(os.path.join(npy_dir, f"fig_t7_row{r_idx}_{m.replace(' ','_')}.npy"), sal)
            ov = overlay_heatmap(img_rgb, sal, alpha=0.5)
            axes[r_idx, c_idx + 1].imshow(ov)
            axes[r_idx, c_idx + 1].axis("off")
            if r_idx == 0:
                axes[r_idx, c_idx + 1].set_title(m, fontsize=11)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(fig_dir, "cam_pixel_attr_vgg16.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(fig_dir, "cam_pixel_attr_vgg16.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    del clf_vgg, lin_vgg
    torch.cuda.empty_cache()
    print("=== FIG 10, FIG 11 & TABLE 7 COMPANION FIGURE GENERATED ===", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=2000)
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints/stage3_heads")
    parser.add_argument("--out_dir", type=str, default="./results/stage4")
    parser.add_argument("--fig_dir", type=str, default="./figures")
    parser.add_argument("--setting", type=str, default="all",
                        help="all | cub200_vgg16 | mini_imagenet_vgg16 | cub200_inception_v3 | mini_imagenet_inception_v3 | figs_only")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    all_settings = [
        ("cub200_vgg16", "cub200", "vgg16", ALL_9_CAMS + ["FullGrad", "Adapted LRP"]),
        ("mini_imagenet_vgg16", "mini_imagenet", "vgg16", ALL_9_CAMS),
        ("cub200_inception_v3", "cub200", "inception_v3", ALL_9_CAMS),
        ("mini_imagenet_inception_v3", "mini_imagenet", "inception_v3", ALL_9_CAMS),
    ]
    if args.setting != "figs_only":
        for key, ds_name, bb_name, methods in all_settings:
            if args.setting != "all" and args.setting != key:
                continue
            print(f"\n=== Stage 4 CAM Evaluation: {ds_name} | {bb_name} ({len(methods)} methods, N={args.n_images}) ===", flush=True)
            evaluate_setting(ds_name, bb_name, methods, args.n_images, args.ckpt_dir, args.out_dir, device, force=args.force)

    if args.setting in ("all", "figs_only"):
        generate_fig10_and_fig11(args.ckpt_dir, args.fig_dir, args.out_dir, device)
    print(f"\n=== STAGE 4 ({args.setting}) DONE ===", flush=True)


if __name__ == "__main__":
    main()
