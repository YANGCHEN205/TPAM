import argparse
import csv
import datetime
import json
import os
import random
import sys
import time
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_utils import load_dataset
from models import (
    count_parameters,
    GAMLinear,
    GA2MLinear,
    SPAM,
    TTPAM,
    VTPAM,
    PTTPAM,
    MPTTPAM,
    DNNBaseline,
    NAMBaseline,
    HONAMBaseline,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(model_name: str, dataset: str, input_shape, num_classes: int) -> nn.Module:
    ds = dataset.lower()
    m = model_name.lower()

    if m == "gam":
        return GAMLinear(input_shape, num_classes)
    if m == "ga2m":
        return GA2MLinear(input_shape, num_classes)

    if m == "dnn":
        cfg = {
            "heartbeat": ([1024, 512], 0.3),
            "mnist": ([1024, 512], 0.2),
            "fmnist": ([1024, 512], 0.2),
            "cifar10": ([1024, 1024, 512], 0.3),
            "stl10": ([1024, 1024, 512], 0.3),
        }[ds]
        return DNNBaseline(input_shape, num_classes, hidden_dims=cfg[0], dropout=cfg[1])

    if m == "nam":
        if ds == "heartbeat":
            return NAMBaseline(input_shape, num_classes, hidden_dims=(16,), dropout=0.1)
        return NAMBaseline(input_shape, num_classes, hidden_dims=(64, 64, 32), dropout=0.1)

    if m == "honam":
        if ds == "heartbeat":
            return HONAMBaseline(input_shape, num_classes, hidden_dims=(16,), interaction_rank=64, interaction_hidden=64, dropout=0.2)
        if ds == "stl10":
            # D=27,648: compact hidden widths to keep memory practical while faithful to HONAM
            return HONAMBaseline(input_shape, num_classes, hidden_dims=(16,), interaction_rank=128, interaction_hidden=128, dropout=0.2)
        return HONAMBaseline(input_shape, num_classes, hidden_dims=(64, 64, 32), interaction_rank=256, interaction_hidden=256, dropout=0.2)

    # Polynomial models: consistent per-order rank R so Order 2 has 2x factor params of Order 1 (Table 1!)
    # Official Dubey et al. (NeurIPS 2022) SPAM uses orthogonal projection constraint W W^T = I_R
    if m == "spam_o1":
        r = {"heartbeat": [200], "mnist": [200], "fmnist": [200], "cifar10": [200], "stl10": [200]}[ds]
        return SPAM(input_shape, num_classes, ranks=r, dropout=0.2, use_geometric_mean=True, orthogonal=True)
    if m == "spam_o2":
        r = {"heartbeat": [200, 200], "mnist": [200, 200], "fmnist": [200, 200], "cifar10": [200, 200], "stl10": [200, 200]}[ds]
        return SPAM(input_shape, num_classes, ranks=r, dropout=0.2, use_geometric_mean=True, orthogonal=True)

    if m == "vtpam_o1":
        r = {"heartbeat": [200], "mnist": [200], "fmnist": [200], "cifar10": [200], "stl10": [200]}[ds]
        dp = 0.5 if ds == "heartbeat" else 0.1
        return VTPAM(input_shape, num_classes, ranks=r, dropout=dp, init_scheme="poly_mean")
    if m == "vtpam_o2":
        r = {"heartbeat": [200, 200], "mnist": [200, 200], "fmnist": [200, 200], "cifar10": [200, 200], "stl10": [200, 200]}[ds]
        dp = 0.5 if ds == "heartbeat" else 0.1
        return VTPAM(input_shape, num_classes, ranks=r, dropout=dp, init_scheme="poly_mean")

    if m == "ttpam_o2":
        r = {"heartbeat": [200, 200], "mnist": [200, 200], "fmnist": [200, 200], "cifar10": [200, 200], "stl10": [200, 200]}[ds]
        dp = 0.5 if ds == "heartbeat" else (0.25 if ds in ("cifar10", "stl10") else 0.1)
        return TTPAM(input_shape, num_classes, ranks=r, dropout=dp, init_scheme="poly_mean")

    if m == "pttpam_o2":
        # Fig. 7 recommendation: patch_size=8, stride=2 on MNIST/F-MNIST/CIFAR-10
        if ds in ("mnist", "fmnist"):
            return PTTPAM(input_shape, num_classes, ranks=[200, 200], patch_size=8, stride=2, dropout=0.1, init_scheme="poly_mean")
        elif ds == "cifar10":
            return PTTPAM(input_shape, num_classes, ranks=[200, 200], patch_size=8, stride=2, dropout=0.25, init_scheme="poly_mean")
        elif ds == "stl10":
            return PTTPAM(input_shape, num_classes, ranks=[100, 100], patch_size=16, stride=4, dropout=0.25, init_scheme="poly_mean")
        else:
            raise ValueError(f"PT-TPAM not defined for {ds}")

    if m == "mpttpam_o2":
        if ds in ("mnist", "fmnist"):
            return MPTTPAM(
                input_shape, num_classes,
                patch_configs=[(4, 2, [100, 100]), (8, 2, [150, 150])],
                global_ranks=[150, 150], dropout=0.1, init_scheme="poly_mean"
            )
        elif ds == "cifar10":
            return MPTTPAM(
                input_shape, num_classes,
                patch_configs=[(4, 2, [100, 100]), (8, 2, [150, 150])],
                global_ranks=[150, 150], dropout=0.25, init_scheme="poly_mean"
            )
        elif ds == "stl10":
            return MPTTPAM(
                input_shape, num_classes,
                patch_configs=[(8, 4, [60, 60]), (16, 4, [80, 80])],
                global_ranks=[100, 100], dropout=0.25, init_scheme="poly_mean"
            )
        else:
            raise ValueError(f"MPT-TPAM not defined for {ds}")

    raise ValueError(f"Unknown model: {model_name}")


def gpu_augment_3d(x: torch.Tensor, pad: int, gen: torch.Generator) -> torch.Tensor:
    """Fast GPU-vectorized RandomHorizontalFlip + RandomCrop(reflect padding) for (B, C, H, W)."""
    B, C, H, W = x.shape
    flip = torch.rand((B, 1, 1, 1), generator=gen, device=x.device) < 0.5
    x = torch.where(flip, x.flip(-1), x)
    xp = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    dy = torch.randint(0, 2 * pad + 1, (B,), generator=gen, device=x.device)
    dx = torch.randint(0, 2 * pad + 1, (B,), generator=gen, device=x.device)
    ys = torch.arange(H, device=x.device).view(1, H, 1) + dy.view(B, 1, 1)
    xs = torch.arange(W, device=x.device).view(1, 1, W) + dx.view(B, 1, 1)
    b_idx = torch.arange(B, device=x.device).view(B, 1, 1, 1)
    c_idx = torch.arange(C, device=x.device).view(1, C, 1, 1)
    return xp[b_idx, c_idx, ys.unsqueeze(1), xs.unsqueeze(1)]


def get_train_hparams(model_name: str, dataset: str, augment: bool = False) -> Dict[str, Any]:
    ds = dataset.lower()
    m = model_name.lower()
    if ds == "heartbeat":
        bs = 32 if m in ("nam", "honam") else 64
        if m in ("vtpam_o1", "vtpam_o2", "ttpam_o2"):
            return {"epochs": 100, "batch_size": bs, "lr": 2e-4, "weight_decay": 1e-1}
        return {"epochs": 100, "batch_size": bs, "lr": 1e-3, "weight_decay": 1e-3}
    elif ds in ("mnist", "fmnist"):
        lr = 2e-3 if m in ("gam", "vtpam_o1", "vtpam_o2", "ttpam_o2", "pttpam_o2", "mpttpam_o2", "spam_o1", "spam_o2") else 1e-3
        bs = 256 if m in ("nam", "honam") else 512
        return {"epochs": 45, "batch_size": bs, "lr": lr, "weight_decay": 1e-5}
    elif ds == "cifar10":
        bs = 128 if m in ("nam", "honam") else 512
        lr = 1.5e-3 if m in ("vtpam_o1", "vtpam_o2", "ttpam_o2", "pttpam_o2", "mpttpam_o2") else 1e-3
        wd = 5e-4 if (augment and m != "vtpam_o2" and m != "vtpam_o1") else 1e-4
        ep = 80 if augment else 60
        return {"epochs": ep, "batch_size": bs, "lr": lr, "weight_decay": wd}
    elif ds == "stl10":
        bs = 32 if m == "honam" else 128
        lr = 1e-3
        ep = 100 if augment else 60
        return {"epochs": ep, "batch_size": bs, "lr": lr, "weight_decay": 5e-4}
    raise ValueError(ds)


@torch.no_grad()
def evaluate_tensors(model: nn.Module, X_te: torch.Tensor, y_te: torch.Tensor, batch_size: int = 1024):
    model.eval()
    correct = 0
    total = X_te.size(0)
    for start in range(0, total, batch_size):
        xb = X_te[start:start + batch_size]
        yb = y_te[start:start + batch_size]
        logits = model(xb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return correct, total, 100.0 * correct / total


def train_one_seed(model_name: str, dataset: str, seed: int,
                   X_tr: torch.Tensor, y_tr: torch.Tensor,
                   X_te: torch.Tensor, y_te: torch.Tensor,
                   input_shape, num_classes,
                   device: torch.device, epochs_override: int = 0,
                   save_ckpt_path: str = "", augment: bool = False,
                   log_every: int = 10) -> Dict[str, Any]:
    t0 = time.time()
    set_seed(seed)
    hp = get_train_hparams(model_name, dataset, augment=augment)
    if epochs_override > 0:
        hp["epochs"] = epochs_override

    model = build_model(model_name, dataset, input_shape, num_classes).to(device)
    n_params = count_parameters(model)

    use_fused = (device.type == "cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"], fused=use_fused)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=hp["epochs"])
    criterion = nn.CrossEntropyLoss()

    n_train = X_tr.size(0)
    bs = hp["batch_size"]
    g = torch.Generator(device=device)
    g.manual_seed(seed)

    use_aug = bool(augment and dataset.lower() in ("cifar10", "stl10") and X_tr.ndim == 4)
    aug_pad = 4 if dataset.lower() == "cifar10" else 8
    eval_bs = 64 if (dataset.lower() == "stl10" and model_name.lower() == "honam") else min(512, max(64, bs * 2))

    epoch_history: List[Dict[str, Any]] = []
    final_train_loss = 0.0
    final_train_acc = 0.0

    for epoch in range(1, hp["epochs"] + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g, device=device)
        running_loss = torch.zeros((), device=device)
        running_correct = torch.zeros((), dtype=torch.long, device=device)
        for start in range(0, n_train, bs):
            idx = perm[start:start + bs]
            xb = X_tr[idx]
            yb = y_tr[idx]
            if use_aug:
                xb = gpu_augment_3d(xb, pad=aug_pad, gen=g)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running_loss += loss.detach() * yb.size(0)
            running_correct += (logits.detach().argmax(dim=1) == yb).sum()
        cur_lr = float(optimizer.param_groups[0]["lr"])
        scheduler.step()

        tr_loss = float(running_loss.item()) / n_train
        tr_acc = 100.0 * int(running_correct.item()) / n_train
        final_train_loss = tr_loss
        final_train_acc = tr_acc

        if epoch == 1 or epoch == hp["epochs"] or (log_every > 0 and epoch % log_every == 0):
            _, _, te_acc_ep = evaluate_tensors(model, X_te, y_te, batch_size=eval_bs)
            el = round(time.time() - t0, 2)
            ep_rec = {
                "epoch": epoch,
                "train_loss": round(tr_loss, 5),
                "train_acc": round(tr_acc, 3),
                "test_acc": round(te_acc_ep, 3),
                "lr": round(cur_lr, 7),
                "elapsed_sec": el,
            }
            epoch_history.append(ep_rec)
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"    [{ts}] [{dataset}|{model_name}|s{seed}|ep {epoch:3d}/{hp['epochs']}] "
                f"tr_loss={tr_loss:.4f} tr_acc={tr_acc:6.2f}% te_acc={te_acc_ep:6.2f}% lr={cur_lr:.2e} ({el:.1f}s)",
                flush=True,
            )

    correct, total, acc = evaluate_tensors(model, X_te, y_te, batch_size=eval_bs)
    elapsed = time.time() - t0

    if save_ckpt_path:
        os.makedirs(os.path.dirname(save_ckpt_path), exist_ok=True)
        torch.save({
            "model_name": model_name,
            "dataset": dataset,
            "input_shape": input_shape,
            "num_classes": num_classes,
            "seed": seed,
            "test_acc": acc,
            "augment": use_aug,
            "state_dict": model.state_dict(),
        }, save_ckpt_path)

    return {
        "seed": seed,
        "correct": correct,
        "total": total,
        "test_acc": acc,
        "final_train_loss": round(final_train_loss, 5),
        "final_train_acc": round(final_train_acc, 3),
        "params": n_params,
        "params_m": n_params / 1e6,
        "epochs": hp["epochs"],
        "lr": hp["lr"],
        "weight_decay": hp["weight_decay"],
        "batch_size": hp["batch_size"],
        "augment": use_aug,
        "wall_sec": round(elapsed, 2),
        "epoch_history": epoch_history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True)
    parser.add_argument("--models", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--augment", action="store_true", help="Enable uniform GPU RandomCrop+RandomHorizontalFlip on 3D image datasets")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default="./results/table3")
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints/table3")
    parser.add_argument("--save_seed0_models", nargs="*", default=["gam", "spam_o2", "vtpam_o2", "ttpam_o2", "pttpam_o2"])
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    train_ds, test_ds, input_shape, num_classes = load_dataset(args.dataset)
    X_tr, y_tr = train_ds.tensors[0].to(device), train_ds.tensors[1].to(device)
    X_te, y_te = test_ds.tensors[0].to(device), test_ds.tensors[1].to(device)
    ts0 = datetime.datetime.now().isoformat(timespec="seconds")
    print(
        f"[{ts0}] CMD={' '.join(sys.argv)}\n"
        f"[Dataset={args.dataset}] train={len(train_ds)}, test={len(test_ds)}, shape={input_shape}, "
        f"classes={num_classes}, augment={args.augment}, gpu={gpu_name}, torch={torch.__version__}, cuda={torch.version.cuda}",
        flush=True,
    )

    ds_dir = os.path.join(args.out_dir, args.dataset.lower())
    raw_dir = os.path.join(ds_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    save_set = set(x.lower() for x in args.save_seed0_models)

    for m in args.models:
        out_path = os.path.join(ds_dir, f"{m}.json")
        if (not args.force) and os.path.exists(out_path):
            try:
                old = json.load(open(out_path))
                if old.get("n_seeds", 0) >= args.seeds:
                    print(f"==> SKIP [{args.dataset} | {m:11s}] already completed ({old['n_seeds']} seeds): {old['mean']:.2f} ± {old['sd_ddof1']:.2f}", flush=True)
                    continue
            except Exception:
                pass

        runs: List[Dict[str, Any]] = []
        for s in range(args.seeds):
            ckpt_p = ""
            if s == 0 and m.lower() in save_set and args.dataset.lower() in ("mnist", "fmnist", "heartbeat", "cifar10", "stl10"):
                ckpt_p = os.path.join(args.ckpt_dir, args.dataset.lower(), f"{m.lower()}_seed0.pt")
            res = train_one_seed(
                m, args.dataset, s, X_tr, y_tr, X_te, y_te, input_shape, num_classes,
                device, args.epochs, ckpt_p, augment=args.augment, log_every=args.log_every,
            )
            runs.append(res)
            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(
                f"  [{ts}] [{args.dataset} | {m:11s} | seed {s}] acc={res['test_acc']:6.2f}% ({res['correct']}/{res['total']}) "
                f"tr_acc={res['final_train_acc']:6.2f}% tr_loss={res['final_train_loss']:.4f} params={res['params_m']:.4f}M time={res['wall_sec']:.1f}s",
                flush=True,
            )

        # Save detailed per-seed CSV and per-epoch CSV
        seeds_csv = os.path.join(raw_dir, f"{m}_seeds.csv")
        with open(seeds_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "correct", "total", "test_acc", "final_train_loss", "final_train_acc", "params", "epochs", "lr", "weight_decay", "batch_size", "augment", "wall_sec"])
            for r in runs:
                w.writerow([r["seed"], r["correct"], r["total"], round(r["test_acc"], 6), r["final_train_loss"], r["final_train_acc"], r["params"], r["epochs"], r["lr"], r["weight_decay"], r["batch_size"], r["augment"], r["wall_sec"]])

        epochs_csv = os.path.join(raw_dir, f"{m}_epochs.csv")
        with open(epochs_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["seed", "epoch", "train_loss", "train_acc", "test_acc", "lr", "elapsed_sec"])
            for r in runs:
                for ep_r in r.get("epoch_history", []):
                    w.writerow([r["seed"], ep_r["epoch"], ep_r["train_loss"], ep_r["train_acc"], ep_r["test_acc"], ep_r["lr"], ep_r["elapsed_sec"]])

        accs = np.array([r["test_acc"] for r in runs], dtype=np.float64)
        mean = float(accs.mean())
        sd = float(accs.std(ddof=1)) if len(accs) > 1 else 0.0
        best = float(accs.max())
        summary = {
            "dataset": args.dataset,
            "model": m,
            "augment": bool(args.augment and args.dataset.lower() in ("cifar10", "stl10")),
            "gpu": gpu_name,
            "torch_version": torch.__version__,
            "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
            "n_seeds": args.seeds,
            "params": runs[0]["params"],
            "params_m": round(runs[0]["params_m"], 5),
            "mean": round(mean, 4),
            "sd_ddof1": round(sd, 4),
            "best": round(best, 4),
            "seeds_csv": seeds_csv,
            "epochs_csv": epochs_csv,
            "runs": runs,
        }
        with open(out_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"==> SUMMARY [{args.dataset} | {m:11s}]: {mean:.2f} ± {sd:.2f} (best {best:.2f}) | Params={runs[0]['params_m']:.4f}M -> {out_path}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
