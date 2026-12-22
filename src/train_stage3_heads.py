import argparse
import json
import os
import time
from typing import Dict, Any, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from run_table3 import set_seed
from vision_backbones import (
    CUB200Dataset,
    MiniImageNetDataset,
    FrozenCNNBackbone,
    VTPAMHead,
)


@torch.no_grad()
def extract_all_features(backbone: FrozenCNNBackbone, loader: DataLoader, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pre-allocate fp16 CPU buffer to avoid 2x concat peak RAM spikes (safe for 60k x 2048 x 8 x 8)."""
    backbone.eval()
    total_n = len(loader.dataset)
    feat_buf = torch.empty((total_n, *backbone.feature_shape), dtype=torch.float16)
    label_buf = torch.empty((total_n,), dtype=torch.long)
    offset = 0
    for xb, yb in loader:
        bs = xb.size(0)
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            fb = backbone(xb)
        feat_buf[offset:offset + bs] = fb.to(dtype=torch.float16, device="cpu")
        label_buf[offset:offset + bs] = yb.long()
        offset += bs
    return feat_buf, label_buf


def train_head_on_features(
    X_tr: torch.Tensor, y_tr: torch.Tensor,
    X_te: torch.Tensor, y_te: torch.Tensor,
    feature_shape: Tuple[int, int, int],
    num_classes: int,
    head_type: str = "tpam",
    ranks: Tuple[int, ...] = (64, 64),
    epochs: int = 40,
    batch_size: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 0,
    device: torch.device = torch.device("cuda"),
):
    set_seed(seed)
    if head_type == "tpam":
        head = VTPAMHead(feature_shape, num_classes, ranks=ranks, dropout=0.2).to(device)
    else:
        # Standard GAP + Linear head
        class GAPLinear(nn.Module):
            def __init__(self, c, nc):
                super().__init__()
                self.fc = nn.Linear(c, nc)
            def forward(self, f):
                return self.fc(f.mean(dim=(2, 3)))
        head = GAPLinear(feature_shape[0], num_classes).to(device)

    n_params = sum(p.numel() for p in head.parameters())
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay, fused=(device.type == "cuda"))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    n_tr = X_tr.size(0)
    g = torch.Generator()
    g.manual_seed(seed)

    # Keep fp16 feature tensors on GPU if they fit cleanly (< 18 GB), casting each mini-batch to fp32
    feat_bytes = X_tr.numel() * X_tr.element_size() + X_te.numel() * X_te.element_size()
    on_gpu = (device.type == "cuda" and feat_bytes < 18 * (1024 ** 3))
    if on_gpu:
        X_tr_dev, y_tr_dev = X_tr.to(device), y_tr.to(device)
        X_te_dev, y_te_dev = X_te.to(device), y_te.to(device)
    else:
        X_tr_dev, y_tr_dev = X_tr, y_tr
        X_te_dev, y_te_dev = X_te, y_te

    for ep in range(epochs):
        head.train()
        perm = torch.randperm(n_tr, generator=g)
        for s in range(0, n_tr, batch_size):
            idx = perm[s:s + batch_size]
            xb = (X_tr_dev[idx].to(device, non_blocking=True) if not on_gpu else X_tr_dev[idx]).float()
            yb = y_tr_dev[idx].to(device, non_blocking=True) if not on_gpu else y_tr_dev[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(head(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 5.0)
            optimizer.step()
        scheduler.step()

    head.eval()
    correct = 0
    total = X_te.size(0)
    with torch.no_grad():
        for s in range(0, total, 256):
            xb = (X_te_dev[s:s + 256].to(device, non_blocking=True) if not on_gpu else X_te_dev[s:s + 256]).float()
            yb = y_te_dev[s:s + 256].to(device, non_blocking=True) if not on_gpu else y_te_dev[s:s + 256]
            correct += (head(xb).argmax(dim=1) == yb).sum().item()
    acc = 100.0 * correct / total
    return head, acc, correct, total, n_params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cub200", "mini_imagenet"])
    parser.add_argument("--backbones", nargs="+",
                        default=["vgg16", "inception_v3", "convnext_t", "convnext_s", "mobilenet_v2", "mobilenet_v3_l", "mobilenet_v3_s"])
    parser.add_argument("--ranks", nargs="+", type=int, default=[32, 32])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints/stage3_heads")
    parser.add_argument("--out_dir", type=str, default="./results/stage3")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.makedirs(args.ckpt_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ranks = tuple(args.ranks)

    ds_tag = "_".join(args.datasets) + "_" + "_".join(args.backbones[:2])
    summary_path = os.path.join(args.out_dir, f"heads_summary_{ds_tag}.json")
    summary: Dict[str, Any] = json.load(open(summary_path)) if os.path.exists(summary_path) else {}

    for ds_name in args.datasets:
        summary.setdefault(ds_name, {})
        for bb_name in args.backbones:
            # MobileNetV3-Small only needed on CUB-200 for Fig. 11
            if bb_name == "mobilenet_v3_s" and ds_name != "cub200":
                continue
            ckpt_path = os.path.join(args.ckpt_dir, f"{ds_name}_{bb_name}_tpam.pt")
            if (not args.force) and os.path.exists(ckpt_path):
                print(f"==> SKIP {ds_name}/{bb_name} checkpoint already exists: {ckpt_path}", flush=True)
                continue

            t0 = time.time()
            backbone = FrozenCNNBackbone(bb_name).to(device)
            if ds_name == "cub200":
                tr_ds = CUB200Dataset(train=True, input_size=backbone.input_size)
                te_ds = CUB200Dataset(train=False, input_size=backbone.input_size)
                num_classes = 200
            else:
                tr_ds = MiniImageNetDataset(train=True, input_size=backbone.input_size)
                te_ds = MiniImageNetDataset(train=False, input_size=backbone.input_size)
                num_classes = 100

            tr_loader = DataLoader(tr_ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
            te_loader = DataLoader(te_ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

            print(f"\n[Stage 3] Extracting {ds_name} features with frozen {bb_name} (input={backbone.input_size}, feat={backbone.feature_shape})...", flush=True)
            X_tr, y_tr = extract_all_features(backbone, tr_loader, device)
            X_te, y_te = extract_all_features(backbone, te_loader, device)
            del backbone
            torch.cuda.empty_cache()

            t_ext = time.time() - t0
            lin_head, lin_acc, _, _, lin_params = train_head_on_features(
                X_tr, y_tr, X_te, y_te, tuple(X_tr.shape[1:]), num_classes,
                head_type="linear", epochs=args.epochs, lr=2e-3, weight_decay=1e-4, seed=0, device=device,
            )
            tpam_head, tpam_acc, corr, tot, tpam_params = train_head_on_features(
                X_tr, y_tr, X_te, y_te, tuple(X_tr.shape[1:]), num_classes,
                head_type="tpam", ranks=ranks, epochs=args.epochs, lr=2e-3, weight_decay=1e-4, seed=0, device=device,
            )

            torch.save({
                "dataset": ds_name,
                "backbone": bb_name,
                "feature_shape": tuple(X_tr.shape[1:]),
                "num_classes": num_classes,
                "ranks": ranks,
                "tpam_acc": tpam_acc,
                "linear_acc": lin_acc,
                "tpam_state_dict": tpam_head.state_dict(),
                "linear_state_dict": lin_head.state_dict(),
            }, ckpt_path)

            entry = {
                "linear_acc": round(lin_acc, 4),
                "tpam_acc": round(tpam_acc, 4),
                "delta": round(tpam_acc - lin_acc, 4),
                "tpam_correct": corr,
                "total": tot,
                "tpam_head_params": tpam_params,
                "linear_head_params": lin_params,
                "ranks": list(ranks),
                "extract_sec": round(t_ext, 1),
                "total_sec": round(time.time() - t0, 1),
            }
            summary[ds_name][bb_name] = entry
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"==> SAVED {ds_name}/{bb_name}: Linear={lin_acc:.2f}% | TPAM={tpam_acc:.2f}% (delta={tpam_acc-lin_acc:+.2f}pp) | params={tpam_params/1e6:.4f}M | {time.time()-t0:.1f}s", flush=True)
            del X_tr, y_tr, X_te, y_te, lin_head, tpam_head
            torch.cuda.empty_cache()

    print("\n=== STAGE 3 HEAD TRAINING DONE ===", flush=True)


if __name__ == "__main__":
    main()
