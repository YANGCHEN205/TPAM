import argparse
import csv
import datetime
import json
import os
import sys
import time
from typing import Dict, Any, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import count_parameters
from run_table3 import set_seed
from train_stage3_heads import extract_all_features
from vision_backbones import CUB200Dataset, MiniImageNetDataset, FrozenCNNBackbone, VTPAMHead


class LinearGAPHead(nn.Module):
    def __init__(self, in_ch: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(in_ch, num_classes)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        if feat.ndim == 4:
            feat = feat.mean(dim=(2, 3))
        return self.fc(feat)


class ClassSpecificVTPAMHead(nn.Module):
    """Exact Table 10 Class-Specific Order-2 V-TPAM Head (Eq. 10 without factor tying):
    Every class c has its own factor vectors u_c, u_h, u_w (R1=R2=5) + per-class lambda & bias.
    For CUB-200 Inception-V3 (2048, 8, 8), 200 classes, R1=R2=5:
      params = 200 * (2 * 5 * (2048 + 8 + 8) + 10 + 1) = 4,130,200 = 4.13020M (exact Table 10!).
    """
    def __init__(self, feature_shape: Tuple[int, int, int], num_classes: int,
                 ranks: Tuple[int, int] = (5, 5), dropout: float = 0.1):
        super().__init__()
        self.C, self.H, self.W = feature_shape
        self.num_classes = num_classes
        self.ranks = tuple(ranks)
        self.degrees = list(range(1, len(self.ranks) + 1))

        self.u_c = nn.ParameterList()
        self.u_h = nn.ParameterList()
        self.u_w = nn.ParameterList()
        total_r = 0
        for deg, r in zip(self.degrees, self.ranks):
            wc = nn.Parameter(torch.empty(num_classes, self.C, r))
            wh = nn.Parameter(torch.empty(num_classes, self.H, r))
            ww = nn.Parameter(torch.empty(num_classes, self.W, r))
            if deg == 1:
                nn.init.normal_(wc, 0.0, (1.0 / self.C) ** 0.5)
                nn.init.constant_(wh, 1.0 / self.H)
                nn.init.constant_(ww, 1.0 / self.W)
                with torch.no_grad():
                    wh.add_(torch.randn_like(wh) * (0.05 / self.H))
                    ww.add_(torch.randn_like(ww) * (0.05 / self.W))
            else:
                nn.init.normal_(wc, 0.0, (0.3 / self.C) ** 0.5)
                nn.init.normal_(wh, 1.0 / self.H, 0.25 / self.H)
                nn.init.normal_(ww, 1.0 / self.W, 0.25 / self.W)
            self.u_c.append(wc)
            self.u_h.append(wh)
            self.u_w.append(ww)
            total_r += r

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lambdas = nn.Parameter(torch.empty(num_classes, total_r))
        nn.init.normal_(self.lambdas, 0.0, 0.05)
        self.bias = nn.Parameter(torch.zeros(num_classes))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: (B, C, H, W)
        # Reconstruct (K_cls, R, C, H, W) is too large; instead contract spatial dims first!
        # Step 1: (B, C, H, W) x (K, H, R) -> do chunked over classes or factorized:
        # Notice (B, C, H, W): first contract H & W per class? Even faster:
        # Flatten (H, W) -> HW (64 for 8x8): (B, C, HW) @ ...
        # Let's contract (C, H, W) cleanly:
        # w_hw = wh.unsqueeze(2) * ww.unsqueeze(1) -> (K, H, W, R) = (200, 8, 8, 5) = 64k floats!
        # Step A: (B, C, HW) -> project HW onto (K, HW, R)? Better: chunked or einsum:
        # For B=128, C=2048, K=200, R=5, H=8, W=8:
        # Contract C first: feat_flat (B, HW, C) @ wc_T (C, K*R) -> (B, HW, K, R) = 128*64*200*5 = 8.19M floats (~32MB!) -> SUPER FAST cuBLAS!
        B = feat.size(0)
        f_bhwc = feat.permute(0, 2, 3, 1).reshape(B * self.H * self.W, self.C)  # (B*HW, C)
        feats_k = []
        for deg, r, wc, wh, ww in zip(self.degrees, self.ranks, self.u_c, self.u_h, self.u_w):
            # wc: (K, C, R) -> (K*R, C)
            wc_2d = wc.permute(0, 2, 1).reshape(self.num_classes * r, self.C)
            proj_c = F.linear(f_bhwc, wc_2d).view(B, self.H, self.W, self.num_classes, r)
            # Contract H and W with wh (K, H, R), ww (K, W, R)
            t_h = torch.einsum("bhwkr,khr->bwkr", proj_c, wh)
            s_k = torch.einsum("bwkr,kwr->bkr", t_h, ww)  # (B, K, R)
            feats_k.append(s_k if deg == 1 else s_k.pow(deg))
        h = self.dropout(torch.cat(feats_k, dim=-1))  # (B, K, total_r)
        logits = (h * self.lambdas.unsqueeze(0)).sum(dim=-1) + self.bias.unsqueeze(0)  # (B, K)
        return logits


def train_head_on_cached(head: nn.Module, X_tr: torch.Tensor, y_tr: torch.Tensor,
                         X_te: torch.Tensor, y_te: torch.Tensor,
                         epochs: int, bs: int, lr: float, wd: float, seed: int,
                         device: torch.device, log_every: int = 10) -> Dict[str, Any]:
    t0 = time.time()
    set_seed(seed)
    head = head.to(device)
    n_params = count_parameters(head)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    n_tr = X_tr.size(0)
    n_te = X_te.size(0)
    on_gpu = (X_tr.device.type == "cuda")
    g = torch.Generator(device=X_tr.device)
    g.manual_seed(seed)

    ep_hist = []
    final_tr_loss = 0.0
    final_tr_acc = 0.0

    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(n_tr, generator=g, device=X_tr.device)
        r_loss = torch.zeros((), device=device)
        r_ok = torch.zeros((), dtype=torch.long, device=device)
        for start in range(0, n_tr, bs):
            idx = perm[start:start + bs]
            xb = X_tr[idx].float() if on_gpu else X_tr[idx].to(device, dtype=torch.float32, non_blocking=True)
            yb = y_tr[idx] if on_gpu else y_tr[idx].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = head(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), max_norm=5.0)
            opt.step()
            r_loss += loss.detach() * yb.size(0)
            r_ok += (logits.detach().argmax(1) == yb).sum()
        cur_lr = float(opt.param_groups[0]["lr"])
        sch.step()
        final_tr_loss = float(r_loss.item()) / n_tr
        final_tr_acc = 100.0 * int(r_ok.item()) / n_tr

        if ep == 1 or ep == epochs or ep % log_every == 0:
            head.eval()
            ok_t = torch.zeros((), dtype=torch.long, device=device)
            with torch.no_grad():
                for start in range(0, n_te, bs * 2):
                    xb = X_te[start:start + bs * 2].float() if on_gpu else X_te[start:start + bs * 2].to(device, dtype=torch.float32, non_blocking=True)
                    yb = y_te[start:start + bs * 2] if on_gpu else y_te[start:start + bs * 2].to(device, non_blocking=True)
                    ok_t += (head(xb).argmax(1) == yb).sum()
            te_acc_ep = 100.0 * int(ok_t.item()) / n_te
            ep_hist.append({
                "epoch": ep,
                "train_loss": round(final_tr_loss, 5),
                "train_acc": round(final_tr_acc, 3),
                "test_acc": round(te_acc_ep, 3),
                "lr": round(cur_lr, 7),
                "elapsed_sec": round(time.time() - t0, 2),
            })

    head.eval()
    ok_t = torch.zeros((), dtype=torch.long, device=device)
    with torch.no_grad():
        for start in range(0, n_te, bs * 2):
            xb = X_te[start:start + bs * 2].float() if on_gpu else X_te[start:start + bs * 2].to(device, dtype=torch.float32, non_blocking=True)
            yb = y_te[start:start + bs * 2] if on_gpu else y_te[start:start + bs * 2].to(device, non_blocking=True)
            ok_t += (head(xb).argmax(1) == yb).sum()
    ok = int(ok_t.item())
    acc = 100.0 * ok / n_te
    return {
        "seed": seed,
        "correct": ok,
        "total": n_te,
        "test_acc": acc,
        "final_train_loss": round(final_tr_loss, 5),
        "final_train_acc": round(final_tr_acc, 3),
        "params": n_params,
        "wall_sec": round(time.time() - t0, 2),
        "epoch_history": ep_hist,
    }


def summarize_runs(runs: List[Dict[str, Any]]) -> Dict[str, Any]:
    accs = np.array([r["test_acc"] for r in runs], dtype=np.float64)
    mean = float(accs.mean())
    sd = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0
    best = float(accs.max())
    return {
        "n_seeds": len(runs),
        "params": runs[0]["params"],
        "params_m": round(runs[0]["params"] / 1e6, 5),
        "mean": round(mean, 4),
        "sd_ddof1": round(sd, 4),
        "best": round(best, 4),
        "runs": runs,
    }


def save_raw_csvs(raw_dir: str, prefix: str, runs: List[Dict[str, Any]]):
    sc = os.path.join(raw_dir, f"{prefix}_seeds.csv")
    with open(sc, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "correct", "total", "test_acc", "final_train_loss", "final_train_acc", "params", "wall_sec"])
        for r in runs:
            w.writerow([r["seed"], r["correct"], r["total"], round(r["test_acc"], 6), r["final_train_loss"], r["final_train_acc"], r["params"], r["wall_sec"]])
    ec = os.path.join(raw_dir, f"{prefix}_epochs.csv")
    with open(ec, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epoch", "train_loss", "train_acc", "test_acc", "lr", "elapsed_sec"])
        for r in runs:
            for e in r["epoch_history"]:
                w.writerow([r["seed"], e["epoch"], e["train_loss"], e["train_acc"], e["test_acc"], e["lr"], e["elapsed_sec"]])
    return sc, ec


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cub200", "mini_imagenet"])
    parser.add_argument("--backbones", nargs="+", default=["vgg16", "inception_v3", "convnext_t", "convnext_s", "mobilenet_v2", "mobilenet_v3_l"])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--run_table10", action="store_true")
    parser.add_argument("--out_dir_t9", type=str, default="./results/table9")
    parser.add_argument("--out_dir_t10", type=str, default="./results/table10")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] Table 9/10 CMD={' '.join(sys.argv)} | gpu={torch.cuda.get_device_name(0)}", flush=True)

    raw_t9 = os.path.join(args.out_dir_t9, "raw")
    os.makedirs(raw_t9, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir_t10, "raw"), exist_ok=True)

    for ds_name in args.datasets:
        num_classes = 200 if ds_name == "cub200" else 100
        ranks = (64, 64) if ds_name == "cub200" else (40, 40)
        bs = 128

        for bb_name in args.backbones:
            out_p = os.path.join(args.out_dir_t9, f"{ds_name}_{bb_name}.json")
            need_t9 = args.force or (not os.path.exists(out_p))
            need_t10 = args.run_table10 and ds_name == "cub200" and bb_name == "inception_v3" and (args.force or not os.path.exists(os.path.join(args.out_dir_t10, "table10.json")))
            if (not need_t9) and (not need_t10):
                print(f"==> SKIP [T9|{ds_name}|{bb_name}] already done", flush=True)
                continue

            t_ext = time.time()
            backbone = FrozenCNNBackbone(bb_name).to(device)
            sz = backbone.input_size
            feat_shape = backbone.feature_shape
            tr_ds = CUB200Dataset(train=True, input_size=sz) if ds_name == "cub200" else MiniImageNetDataset(train=True, input_size=sz)
            te_ds = CUB200Dataset(train=False, input_size=sz) if ds_name == "cub200" else MiniImageNetDataset(train=False, input_size=sz)
            tr_loader = DataLoader(tr_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)
            te_loader = DataLoader(te_ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

            print(f"\n[T9/10] Extracting {ds_name}/{bb_name} features (shape={feat_shape})...", flush=True)
            X_tr, y_tr = extract_all_features(backbone, tr_loader, device)
            X_te, y_te = extract_all_features(backbone, te_loader, device)
            del backbone
            torch.cuda.empty_cache()
            feat_gb = (X_tr.numel() * X_tr.element_size() + X_te.numel() * X_te.element_size()) / (1024 ** 3)
            if device.type == "cuda" and feat_gb < 22.0:
                X_tr, y_tr = X_tr.to(device), y_tr.to(device)
                X_te, y_te = X_te.to(device), y_te.to(device)
            print(f"  Extracted train={tuple(X_tr.shape)} test={tuple(X_te.shape)} ({feat_gb:.2f} GB, dev={X_tr.device}) in {time.time()-t_ext:.1f}s", flush=True)

            if need_t9:
                # Precompute spatial GAP in chunks (bit-identical, 50x faster, <0.5 GB peak VRAM!)
                X_tr_gap = torch.cat([X_tr[i:i + 2048].float().mean(dim=(2, 3)) for i in range(0, X_tr.size(0), 2048)], dim=0)
                X_te_gap = torch.cat([X_te[i:i + 2048].float().mean(dim=(2, 3)) for i in range(0, X_te.size(0), 2048)], dim=0)
                lin_runs, tpam_runs = [], []
                for s in range(args.seeds):
                    r_lin = train_head_on_cached(
                        LinearGAPHead(feat_shape[0], num_classes), X_tr_gap, y_tr, X_te_gap, y_te,
                        epochs=args.epochs, bs=bs, lr=2e-3, wd=1e-4, seed=s, device=device,
                    )
                    r_tp = train_head_on_cached(
                        VTPAMHead(feat_shape, num_classes, ranks=ranks, dropout=0.2), X_tr, y_tr, X_te, y_te,
                        epochs=args.epochs, bs=bs, lr=2e-3, wd=1e-4, seed=s, device=device,
                    )
                    lin_runs.append(r_lin)
                    tpam_runs.append(r_tp)
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"  [{ts}] [T9|{ds_name:13s}|{bb_name:14s}|s{s}] Linear={r_lin['test_acc']:5.2f}% TPAM={r_tp['test_acc']:5.2f}% (d={r_tp['test_acc']-r_lin['test_acc']:+.2f}pp)", flush=True)
                del X_tr_gap, X_te_gap

                save_raw_csvs(raw_t9, f"{ds_name}_{bb_name}_linear", lin_runs)
                save_raw_csvs(raw_t9, f"{ds_name}_{bb_name}_tpam", tpam_runs)
                lin_s = summarize_runs(lin_runs)
                tp_s = summarize_runs(tpam_runs)
                rec = {
                    "dataset": ds_name,
                    "backbone": bb_name,
                    "ranks": list(ranks),
                    "linear": lin_s,
                    "tpam": tp_s,
                    "delta_mean": round(tp_s["mean"] - lin_s["mean"], 4),
                    "delta_best": round(tp_s["best"] - lin_s["best"], 4),
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                }
                with open(out_p, "w") as f:
                    json.dump(rec, f, indent=2)
                print(f"==> SUMMARY [T9|{ds_name}|{bb_name}]: Lin={lin_s['mean']:.2f}±{lin_s['sd_ddof1']:.2f} ({lin_s['best']:.2f}) | TPAM={tp_s['mean']:.2f}±{tp_s['sd_ddof1']:.2f} ({tp_s['best']:.2f}) | d_mean={rec['delta_mean']:+.2f}pp", flush=True)

            if need_t10:
                print("\n=== Running Table 10 (CUB-200 Inception-V3: Shared vs Class-specific, R1=R2=5, 10 seeds) ===", flush=True)
                raw_t10 = os.path.join(args.out_dir_t10, "raw")
                sh_runs, cs_runs = [], []
                for s in range(args.seeds):
                    r_sh = train_head_on_cached(
                        VTPAMHead(feat_shape, num_classes, ranks=(5, 5), dropout=0.1), X_tr, y_tr, X_te, y_te,
                        epochs=args.epochs, bs=128, lr=2e-3, wd=1e-4, seed=s, device=device,
                    )
                    r_cs = train_head_on_cached(
                        ClassSpecificVTPAMHead(feat_shape, num_classes, ranks=(5, 5), dropout=0.1), X_tr, y_tr, X_te, y_te,
                        epochs=args.epochs, bs=128, lr=1e-3, wd=5e-4, seed=s, device=device,
                    )
                    sh_runs.append(r_sh)
                    cs_runs.append(r_cs)
                    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    print(f"  [{ts}] [T10|s{s}] Shared={r_sh['test_acc']:5.2f}% ({r_sh['params']} params) | ClassSpec={r_cs['test_acc']:5.2f}% ({r_cs['params']} params)", flush=True)

                save_raw_csvs(raw_t10, "shared_r5", sh_runs)
                save_raw_csvs(raw_t10, "class_specific_r5", cs_runs)
                t10 = {
                    "dataset": "cub200",
                    "backbone": "inception_v3",
                    "ranks": [5, 5],
                    "Shared": summarize_runs(sh_runs),
                    "Class_Specific": summarize_runs(cs_runs),
                    "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
                }
                t10_p = os.path.join(args.out_dir_t10, "table10.json")
                with open(t10_p, "w") as f:
                    json.dump(t10, f, indent=2)
                print(f"==> SUMMARY [T10]: Shared={t10['Shared']['mean']:.2f}±{t10['Shared']['sd_ddof1']:.2f} ({t10['Shared']['params_m']:.5f}M) | ClassSpec={t10['Class_Specific']['mean']:.2f}±{t10['Class_Specific']['sd_ddof1']:.2f} ({t10['Class_Specific']['params_m']:.5f}M)", flush=True)

            del X_tr, y_tr, X_te, y_te
            torch.cuda.empty_cache()

    print("\n=== TABLE 9 / TABLE 10 DONE ===", flush=True)


if __name__ == "__main__":
    main()
