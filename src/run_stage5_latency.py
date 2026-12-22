import argparse
import csv
import json
import os
import time
from typing import Dict, Any, List

import numpy as np
import torch

from cam_methods import (
    get_zero_norm,
    cam_baseline,
    grad_cam,
    grad_cam_pp,
    xgrad_cam,
    sgrad_cam_pp,
    layer_cam,
    score_cam,
    p_cam,
    pi_cam,
)
from run_stage4_cam_eval import load_classifier, ALL_9_CAMS
from vision_backbones import CUB200Dataset, MiniImageNetDataset


BACKBONES_T11 = [
    "convnext_t",
    "convnext_s",
    "mobilenet_v2",
    "mobilenet_v3_l",
    "inception_v3",
    "vgg16",
]


def run_method_for_timing(method: str, clf, lin_fc, x: torch.Tensor, target: torch.Tensor,
                          feat: torch.Tensor, baseline_feat: torch.Tensor):
    if method == "CAM":
        return cam_baseline(clf, x, target, feat=feat, linear_fc=lin_fc)
    elif method == "Grad-CAM":
        return grad_cam(clf, x, target, feat=feat)
    elif method == "Grad-CAM++":
        return grad_cam_pp(clf, x, target, feat=feat)
    elif method == "SGrad-CAM++":
        return sgrad_cam_pp(clf, x, target, n_samples=10)
    elif method == "XGrad-CAM":
        return xgrad_cam(clf, x, target, feat=feat)
    elif method == "Layer-CAM":
        return layer_cam(clf, x, target, feat=feat)
    elif method == "Score-CAM":
        return score_cam(clf, x, target, feat=feat, chunk_size=128)
    elif method == "P-CAM":
        return p_cam(clf, x, target, feat=feat)
    elif method == "PI-CAM":
        return pi_cam(clf, x, target, feat=feat, chunk_size=128, baseline_feat=baseline_feat)
    else:
        raise ValueError(method)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_per_ds", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--methods", nargs="*", default=None, help="Optional subset of methods to refresh into existing table11.json")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints/stage3_heads")
    parser.add_argument("--out_dir", type=str, default="./results/stage5")
    args = parser.parse_args()

    raw_dir = os.path.join(args.out_dir, "latency_raw")
    os.makedirs(raw_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    target_methods = args.methods if args.methods else ALL_9_CAMS
    print(f"=== Stage 5 Table 11 Latency Benchmark on {gpu_name} (PyTorch {torch.__version__}, CUDA {torch.version.cuda}, methods={target_methods}) ===", flush=True)

    t11_path = os.path.join(args.out_dir, "table11.json")
    if args.methods and os.path.exists(t11_path):
        results = json.load(open(t11_path))
    else:
        results: Dict[str, Any] = {
            "hardware": {
                "gpu_name": gpu_name,
                "pytorch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "n_images_total": args.n_per_ds * 2,
                "n_cub200": args.n_per_ds,
                "n_mini_imagenet": args.n_per_ds,
                "warmup_iters": args.warmup,
                "protocol": "Sequential single-image timing starting immediately after shared initial backbone forward pass extracts A_l, synchronized via torch.cuda.synchronize() before and after each timed call.",
            },
            "table11": {},
        }

    rng = np.random.RandomState(42)

    for bb_name in BACKBONES_T11:
        print(f"\n--- Backbone: {bb_name} ---", flush=True)
        clf_cub, lin_cub, _ = load_classifier("cub200", bb_name, args.ckpt_dir, device)
        clf_mini, lin_mini, _ = load_classifier("mini_imagenet", bb_name, args.ckpt_dir, device)
        sz = clf_cub.backbone.input_size

        ds_cub = CUB200Dataset(train=False, input_size=sz, return_bbox=False)
        ds_mini = MiniImageNetDataset(train=False, input_size=sz, return_path=False)
        idx_cub = rng.choice(len(ds_cub), size=args.n_per_ds, replace=False)
        idx_mini = rng.choice(len(ds_mini), size=args.n_per_ds, replace=False)

        # Preload all 200 images into RAM to eliminate disk I/O jitter from GPU timing
        samples = []
        for idx in idx_cub:
            samples.append(("cub200", int(idx), ds_cub[int(idx)][0]))
        for idx in idx_mini:
            samples.append(("mini_imagenet", int(idx), ds_mini[int(idx)][0]))

        zero_norm = get_zero_norm(device)
        with torch.no_grad():
            base_feat_cub = clf_cub.backbone(zero_norm.expand(1, 3, sz, sz))
            base_feat_mini = clf_mini.backbone(zero_norm.expand(1, 3, sz, sz))

        results["table11"].setdefault(bb_name, {})

        for method in target_methods:
            # Warmup on first sample
            w_x = samples[0][2].unsqueeze(0).to(device)
            with torch.no_grad():
                w_feat, w_logits = clf_cub.forward_with_feat(w_x)
                w_pred = w_logits.argmax(dim=1)
            for _ in range(args.warmup):
                _ = run_method_for_timing(method, clf_cub, lin_cub, w_x, w_pred, w_feat, base_feat_cub)
            torch.cuda.synchronize()

            times_ms: List[float] = []
            csv_rows = []
            for img_i, (ds_tag, orig_idx, x_chw) in enumerate(samples):
                clf = clf_cub if ds_tag == "cub200" else clf_mini
                lin_fc = lin_cub if ds_tag == "cub200" else lin_mini
                bf = base_feat_cub if ds_tag == "cub200" else base_feat_mini

                x = x_chw.unsqueeze(0).to(device)
                # Shared initial forward pass (excluded per Section 5.2.2)
                with torch.no_grad():
                    feat, logits = clf.forward_with_feat(x)
                    pred = logits.argmax(dim=1)

                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = run_method_for_timing(method, clf, lin_fc, x, pred, feat, bf)
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                times_ms.append(dt_ms)
                csv_rows.append((img_i, ds_tag, orig_idx, round(dt_ms, 4)))

            arr = np.array(times_ms, dtype=np.float64)
            mean_ms = float(arr.mean())
            sd_ms = float(arr.std(ddof=1))
            cv_pct = 100.0 * sd_ms / mean_ms if mean_ms > 0 else 0.0
            entry = {
                "mean_ms": round(mean_ms, 4),
                "sd_ms": round(sd_ms, 4),
                "median_ms": round(float(np.median(arr)), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "cv_pct": round(cv_pct, 3),
                "n": len(times_ms),
            }
            results["table11"][bb_name][method] = entry

            safe_m = method.lower().replace(" ", "_").replace("+", "p").replace("-", "_")
            csv_path = os.path.join(raw_dir, f"{bb_name}_{safe_m}.csv")
            with open(csv_path, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["seq_idx", "dataset", "test_idx", "latency_ms"])
                w.writerows(csv_rows)

            print(f"  [{bb_name:14s} | {method:11s}] {mean_ms:7.2f} ± {sd_ms:6.2f} ms (CV={cv_pct:5.2f}%, med={entry['median_ms']:6.2f} ms)", flush=True)

        del clf_cub, clf_mini, lin_cub, lin_mini
        torch.cuda.empty_cache()

        with open(os.path.join(args.out_dir, "table11.json"), "w") as f:
            json.dump(results, f, indent=2)

    print("\n=== STAGE 5 LATENCY BENCHMARK ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
