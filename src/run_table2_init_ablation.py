import argparse
import csv
import datetime
import json
import math
import os
import sys
import time
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn

from data_utils import load_dataset
from models import SPAM, TTPAM, PTTPAM, count_parameters
from run_table3 import set_seed, evaluate_tensors


INIT_SCHEMES = ["xavier", "orthogonal", "kaiming_normal", "kaiming_uniform", "poly_mean"]


def apply_table2_init_(tensor: torch.Tensor, order: int, init_scheme: str, q_factor: float = 1.0) -> None:
    """Exact Section 3.2.1 Eq. (9) Poly-mean initialization vs standard baselines.
    Eq. (9): sigma = Q * k * sqrt(1 / M_k), where M_k is the total parameter count
    of the k-th order factor tensor (tensor.numel()), k is the polynomial order, and Q = 1.0.
    """
    with torch.no_grad():
        if init_scheme == "poly_mean":
            m_k = float(tensor.numel())
            sigma = q_factor * float(order) * math.sqrt(1.0 / max(m_k, 1.0))
            tensor.normal_(0.0, sigma)
        elif init_scheme == "xavier":
            if tensor.ndim >= 2:
                nn.init.xavier_uniform_(tensor)
            else:
                nn.init.normal_(tensor, 0.0, 0.05)
        elif init_scheme == "orthogonal":
            if tensor.ndim >= 2:
                nn.init.orthogonal_(tensor)
            else:
                nn.init.normal_(tensor, 0.0, 0.05)
        elif init_scheme == "kaiming_normal":
            if tensor.ndim >= 2:
                nn.init.kaiming_normal_(tensor, nonlinearity="relu")
            else:
                nn.init.normal_(tensor, 0.0, 0.05)
        elif init_scheme == "kaiming_uniform":
            if tensor.ndim >= 2:
                nn.init.kaiming_uniform_(tensor, a=math.sqrt(5))
            else:
                nn.init.uniform_(tensor, -0.1, 0.1)
        else:
            raise ValueError(f"Unknown init_scheme: {init_scheme}")


def build_t2_model(model_type: str, order: int, init_scheme: str,
                   dataset: str, input_shape, num_classes: int) -> nn.Module:
    ds = dataset.lower()
    ranks = [200] * order
    dp = 0.25 if ds == "cifar10" else 0.1
    if model_type == "spam":
        # Pure Eq. (4) vectorized SPAM without artificial spectral L2 penalty so step-0
        # initialization schemes are isolated fairly against T-TPAM and PT-TPAM.
        m = SPAM(input_shape, num_classes, ranks=ranks, dropout=dp,
                 use_geometric_mean=True, orthogonal=False, init_scheme="xavier")
        for deg, layer in zip(m.degrees, m.poly_layers):
            apply_table2_init_(layer.weight, deg, init_scheme, q_factor=1.0)
        return m
    elif model_type == "ttpam":
        m = TTPAM(input_shape, num_classes, ranks=ranks, dropout=dp,
                  use_geometric_mean=True, init_scheme="xavier")
        for deg, u in zip(m.degrees, m.factors):
            apply_table2_init_(u, deg, init_scheme, q_factor=1.0)
        return m
    elif model_type == "pttpam":
        m = PTTPAM(input_shape, num_classes, ranks=ranks, patch_size=8, stride=2,
                   dropout=dp, use_geometric_mean=True, init_scheme="xavier")
        for deg, conv in zip(m.branch.degrees, m.branch.convs):
            apply_table2_init_(conv.weight, deg, init_scheme, q_factor=1.0)
        return m
    raise ValueError(model_type)


def spam_ortho_penalty(model: SPAM) -> torch.Tensor:
    """Differentiable SPAM orthogonality penalty: mean ||W W^T - I_R||_F^2 / R."""
    pen = torch.zeros((), device=next(model.parameters()).device)
    for layer in model.poly_layers:
        w = layer.weight  # (R, D)
        r = w.size(0)
        gram = torch.matmul(w, w.t())
        eye = torch.eye(r, device=w.device, dtype=w.dtype)
        pen = pen + ((gram - eye) ** 2).sum() / float(r)
    return pen / max(len(model.poly_layers), 1)


def run_cell(model_type: str, order: int, init_scheme: str, dataset: str,
             X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, y_te: torch.Tensor,
             input_shape, num_classes: int, seeds: int,
             out_dir: str, device: torch.device, force: bool = False):
    ds = dataset.lower()
    ds_dir = os.path.join(out_dir, ds)
    raw_dir = os.path.join(ds_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    cell_key = f"{model_type}_o{order}_{init_scheme}"
    out_path = os.path.join(ds_dir, f"{cell_key}.json")

    if (not force) and os.path.exists(out_path):
        old = json.load(open(out_path))
        if old.get("n_seeds", 0) >= seeds:
            print(f"==> SKIP [T2|{ds}|{cell_key}]: {old['mean']:.2f}±{old['sd_ddof1']:.2f} (best {old['best']:.2f})", flush=True)
            return

    # Section 5.1.1 protocol: no data augmentation, Adam optimizer, zero-mean unit-variance inputs, no gradient clipping
    epochs = 50 if ds == "cifar10" else 40
    bs = 1024
    lr = 1e-3
    wd = 1e-4 if ds == "cifar10" else 0.0
    ortho_beta = 0.0
    criterion = nn.CrossEntropyLoss()
    n_train = X_tr.size(0)

    runs: List[Dict[str, Any]] = []
    for seed in range(seeds):
        t0 = time.time()
        set_seed(seed)
        model = build_t2_model(model_type, order, init_scheme, ds, input_shape, num_classes).to(device)
        n_params = count_parameters(model)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd, fused=(device.type == "cuda"))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        g = torch.Generator(device=device)
        g.manual_seed(seed)

        ep_hist = []
        final_tr_loss = 0.0
        final_tr_acc = 0.0
        for ep in range(1, epochs + 1):
            model.train()
            perm = torch.randperm(n_train, generator=g, device=device)
            r_loss = torch.zeros((), device=device)
            r_ok = torch.zeros((), dtype=torch.long, device=device)
            for start in range(0, n_train, bs):
                idx = perm[start:start + bs]
                xb, yb = X_tr[idx], y_tr[idx]
                opt.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = criterion(logits, yb)
                if ortho_beta > 0.0:
                    loss = loss + ortho_beta * spam_ortho_penalty(model)
                loss.backward()
                opt.step()
                r_loss += loss.detach() * yb.size(0)
                r_ok += (logits.detach().argmax(1) == yb).sum()
            cur_lr = float(opt.param_groups[0]["lr"])
            sch.step()
            final_tr_loss = float(r_loss.item()) / n_train
            final_tr_acc = 100.0 * int(r_ok.item()) / n_train
            if ep == 1 or ep == epochs or ep % 10 == 0:
                _, _, te_ep = evaluate_tensors(model, X_te, y_te, batch_size=1024)
                ep_hist.append({
                    "epoch": ep,
                    "train_loss": round(final_tr_loss, 5),
                    "train_acc": round(final_tr_acc, 3),
                    "test_acc": round(te_ep, 3),
                    "lr": round(cur_lr, 7),
                    "elapsed_sec": round(time.time() - t0, 2),
                })

        correct, total, acc = evaluate_tensors(model, X_te, y_te, batch_size=1024)
        wall = round(time.time() - t0, 2)
        runs.append({
            "seed": seed,
            "correct": correct,
            "total": total,
            "test_acc": acc,
            "final_train_loss": round(final_tr_loss, 5),
            "final_train_acc": round(final_tr_acc, 3),
            "params": n_params,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": wd,
            "augment": False,
            "wall_sec": wall,
            "epoch_history": ep_hist,
        })
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [{ts}] [T2v2|{ds}|{cell_key:26s}|s{seed}] acc={acc:6.2f}% ({correct}/{total}) tr_acc={final_tr_acc:6.2f}% ({wall:.1f}s)", flush=True)

    seeds_csv = os.path.join(raw_dir, f"{cell_key}_seeds.csv")
    with open(seeds_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "correct", "total", "test_acc", "final_train_loss", "final_train_acc", "params", "epochs", "lr", "weight_decay", "augment", "wall_sec"])
        for r in runs:
            w.writerow([r["seed"], r["correct"], r["total"], round(r["test_acc"], 6), r["final_train_loss"], r["final_train_acc"], r["params"], r["epochs"], r["lr"], r["weight_decay"], r["augment"], r["wall_sec"]])

    epochs_csv = os.path.join(raw_dir, f"{cell_key}_epochs.csv")
    with open(epochs_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "epoch", "train_loss", "train_acc", "test_acc", "lr", "elapsed_sec"])
        for r in runs:
            for e in r["epoch_history"]:
                w.writerow([r["seed"], e["epoch"], e["train_loss"], e["train_acc"], e["test_acc"], e["lr"], e["elapsed_sec"]])

    accs = np.array([r["test_acc"] for r in runs], dtype=np.float64)
    mean = float(accs.mean())
    sd = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0
    best = float(accs.max())
    z_max = (best - mean) / sd if sd > 0 else 0.0
    summary = {
        "dataset": ds,
        "model": model_type,
        "order": order,
        "init_scheme": init_scheme,
        "augment": False,
        "protocol": "Exact Eq.(9) sigma=Q*k*sqrt(1/M_k), Q=1.0, standardized inputs (MNIST 0.1307/0.3081, CIFAR-10 ImageNet norm), Adam lr=1e-3, bs=1024, CosineAnnealingLR, no grad clip, no aug, pure Eq.(4) SPAM (ortho_beta=0)",
        "n_seeds": seeds,
        "params": runs[0]["params"],
        "params_m": round(runs[0]["params"] / 1e6, 5),
        "mean": round(mean, 4),
        "sd_ddof1": round(sd, 4),
        "best": round(best, 4),
        "z_max": round(z_max, 4),
        "seeds_csv": seeds_csv,
        "epochs_csv": epochs_csv,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "runs": runs,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> SUMMARY [T2v2|{ds}|{cell_key:26s}]: {mean:.2f} ± {sd:.2f} (best {best:.2f}, z_max={z_max:.2f}) -> {out_path}", flush=True)
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True, choices=["mnist", "cifar10"])
    parser.add_argument("--models", nargs="+", default=["spam", "ttpam", "pttpam"])
    parser.add_argument("--orders", nargs="+", type=int, default=[2, 4])
    parser.add_argument("--inits", nargs="+", default=INIT_SCHEMES)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default="./results/table2")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_ds, te_ds, input_shape, num_classes = load_dataset(args.dataset)
    X_tr, y_tr = tr_ds.tensors[0].to(device), tr_ds.tensors[1].to(device)
    X_te, y_te = te_ds.tensors[0].to(device), te_ds.tensors[1].to(device)
    if args.dataset == "mnist":
        # Standard PyTorch MNIST zero-mean unit-variance normalization (consistent with CIFAR-10)
        X_tr = (X_tr - 0.1307) / 0.3081
        X_te = (X_te - 0.1307) / 0.3081
    print(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] Table 2 v3 CMD={' '.join(sys.argv)} | gpu={torch.cuda.get_device_name(0)}", flush=True)

    for m in args.models:
        for order in args.orders:
            for init_s in args.inits:
                run_cell(m, order, init_s, args.dataset, X_tr, y_tr, X_te, y_te,
                         input_shape, num_classes, args.seeds, args.out_dir, device, args.force)
    print(f"\n=== TABLE 2 v2 ({args.dataset} {args.models}) DONE ===", flush=True)


if __name__ == "__main__":
    main()
