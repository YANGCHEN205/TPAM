import argparse
import csv
import datetime
import json
import os
import sys
import time
from typing import Dict, Any, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.models as M

from data_utils import load_dataset
from models import count_parameters
from run_table3 import set_seed, gpu_augment_3d


class ResBlock1D(nn.Module):
    """Standard 1D-ResNet block (kernels 8, 5, 3 with BN/ReLU and 1x1 shortcut)."""
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size=8, padding="same", bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=5, padding="same", bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.conv3 = nn.Conv1d(out_ch, out_ch, kernel_size=3, padding="same", bias=False)
        self.bn3 = nn.BatchNorm1d(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return F.relu(out + self.shortcut(x))


class ResNet1DHeartbeat(nn.Module):
    """Exact Section 5.1.2 3-block 1D-ResNet for UEA Heartbeat (61x405 -> 2; ~0.54M params)."""
    def __init__(self, in_ch: int = 61, num_classes: int = 2, dropout: float = 0.2):
        super().__init__()
        self.b1 = ResBlock1D(in_ch, 64)
        self.b2 = ResBlock1D(64, 128)
        self.b3 = ResBlock1D(128, 128)
        self.dp = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc = nn.Linear(128, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 61, 405); per-instance temporal z-norm (Wang et al. 2017 UEA/UCR standard)
        x = (x - x.mean(dim=-1, keepdim=True)) / (x.std(dim=-1, keepdim=True) + 1e-6)
        h = self.b3(self.b2(self.b1(x)))
        return self.fc(self.dp(h.mean(dim=-1)))


def build_bb_model(ds: str, num_classes: int) -> nn.Module:
    if ds == "heartbeat":
        return ResNet1DHeartbeat(in_ch=61, num_classes=num_classes)
    elif ds == "mnist":
        net = M.resnet18(weights=None)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(512, num_classes)
        return net
    elif ds == "fmnist":
        net = M.resnet50(weights=None)
        net.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        net.maxpool = nn.Identity()
        net.fc = nn.Linear(2048, num_classes)
        return net
    elif ds == "cifar10":
        net = M.resnext50_32x4d(weights=M.ResNeXt50_32X4D_Weights.IMAGENET1K_V2)
        net.fc = nn.Linear(2048, num_classes)
        return net
    elif ds == "stl10":
        net = M.regnet_x_400mf(weights=M.RegNet_X_400MF_Weights.IMAGENET1K_V2)
        net.fc = nn.Linear(net.fc.in_features, num_classes)
        return net
    raise ValueError(ds)


def prep_batch_bb(ds: str, xb: torch.Tensor, train: bool, gen: torch.Generator) -> torch.Tensor:
    if ds == "heartbeat":
        return xb
    if ds in ("mnist", "fmnist"):
        if xb.ndim == 3:
            xb = xb.unsqueeze(1)
        if train and ds == "fmnist":
            xb = gpu_augment_3d(xb, pad=4, gen=gen)
        return xb
    # cifar10 / stl10 fine-tuned at 224x224
    if train:
        pad = 4 if ds == "cifar10" else 8
        xb = gpu_augment_3d(xb, pad=pad, gen=gen)
    return F.interpolate(xb, size=(224, 224), mode="bilinear", align_corners=False)


@torch.no_grad()
def eval_bb(model: nn.Module, ds: str, X_te: torch.Tensor, y_te: torch.Tensor, bs: int = 256):
    model.eval()
    ok = 0
    tot = X_te.size(0)
    g = torch.Generator(device=X_te.device)
    use_bf16 = (ds != "heartbeat")
    for start in range(0, tot, bs):
        xb = prep_batch_bb(ds, X_te[start:start + bs], train=False, gen=g)
        yb = y_te[start:start + bs]
        if use_bf16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
        else:
            logits = model(xb)
        ok += int((logits.argmax(1) == yb).sum().item())
    return ok, tot, 100.0 * ok / tot


def run_dataset_bb(ds: str, seeds: int, out_dir: str, device: torch.device, force: bool = False):
    ds = ds.lower()
    ds_dir = os.path.join(out_dir, ds)
    raw_dir = os.path.join(ds_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    out_path = os.path.join(ds_dir, "bb_ref.json")
    if (not force) and os.path.exists(out_path):
        old = json.load(open(out_path))
        if old.get("n_seeds", 0) >= seeds:
            print(f"==> SKIP [BB*|{ds}]: {old['mean']:.2f}±{old['sd_ddof1']:.2f}", flush=True)
            return

    tr_ds, te_ds, input_shape, num_classes = load_dataset(ds)
    X_tr, y_tr = tr_ds.tensors[0].to(device), tr_ds.tensors[1].to(device)
    X_te, y_te = te_ds.tensors[0].to(device), te_ds.tensors[1].to(device)

    cfg = {
        "heartbeat": {"epochs": 150, "bs": 16,  "lr": 5e-4, "wd": 1e-2, "log_every": 30, "arch": "3-block 1D-ResNet"},
        "mnist":     {"epochs": 25,  "bs": 256, "lr": 1e-3, "wd": 1e-4, "log_every": 5, "arch": "ResNet-18 (grayscale)"},
        "fmnist":    {"epochs": 35,  "bs": 256, "lr": 1e-3, "wd": 5e-4, "log_every": 7, "arch": "ResNet-50 (grayscale)"},
        "cifar10":   {"epochs": 12,  "bs": 256, "lr": 2e-4, "wd": 1e-4, "log_every": 4, "arch": "ResNeXt-50 (32x4d, IN1K_V2 @224)"},
        "stl10":     {"epochs": 20,  "bs": 128, "lr": 3e-4, "wd": 1e-4, "log_every": 5, "arch": "RegNetX-400MF (IN1K_V2 @224)"},
    }[ds]

    n_train = X_tr.size(0)
    use_bf16 = (ds != "heartbeat")
    criterion = nn.CrossEntropyLoss()
    runs: List[Dict[str, Any]] = []

    for seed in range(seeds):
        t0 = time.time()
        set_seed(seed)
        model = build_bb_model(ds, num_classes).to(device)
        if ds != "heartbeat":
            model = model.to(memory_format=torch.channels_last)
        n_params = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"], fused=(device.type == "cuda"))
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
        g = torch.Generator(device=device)
        g.manual_seed(seed)

        ep_hist = []
        final_tr_loss = 0.0
        final_tr_acc = 0.0
        for ep in range(1, cfg["epochs"] + 1):
            model.train()
            perm = torch.randperm(n_train, generator=g, device=device)
            r_loss = torch.zeros((), device=device)
            r_ok = torch.zeros((), dtype=torch.long, device=device)
            for start in range(0, n_train, cfg["bs"]):
                idx = perm[start:start + cfg["bs"]]
                xb = prep_batch_bb(ds, X_tr[idx], train=True, gen=g)
                if ds != "heartbeat":
                    xb = xb.to(memory_format=torch.channels_last)
                yb = y_tr[idx]
                opt.zero_grad(set_to_none=True)
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(xb)
                        loss = criterion(logits, yb)
                else:
                    logits = model(xb)
                    loss = criterion(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                opt.step()
                r_loss += loss.detach() * yb.size(0)
                r_ok += (logits.detach().argmax(1) == yb).sum()
            cur_lr = float(opt.param_groups[0]["lr"])
            sch.step()
            final_tr_loss = float(r_loss.item()) / n_train
            final_tr_acc = 100.0 * int(r_ok.item()) / n_train
            if ep == 1 or ep == cfg["epochs"] or ep % cfg["log_every"] == 0:
                _, _, te_ep = eval_bb(model, ds, X_te, y_te, bs=128 if ds in ("cifar10", "stl10") else 256)
                el = round(time.time() - t0, 2)
                ep_hist.append({
                    "epoch": ep,
                    "train_loss": round(final_tr_loss, 5),
                    "train_acc": round(final_tr_acc, 3),
                    "test_acc": round(te_ep, 3),
                    "lr": round(cur_lr, 7),
                    "elapsed_sec": el,
                })
                ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                print(f"    [{ts}] [BB*|{ds}|s{seed}|ep {ep:3d}/{cfg['epochs']}] tr_loss={final_tr_loss:.4f} tr_acc={final_tr_acc:6.2f}% te_acc={te_ep:6.2f}% ({el:.1f}s)", flush=True)

        ok, tot, acc = eval_bb(model, ds, X_te, y_te, bs=128 if ds in ("cifar10", "stl10") else 256)
        wall = round(time.time() - t0, 2)
        runs.append({
            "seed": seed,
            "correct": ok,
            "total": tot,
            "test_acc": acc,
            "final_train_loss": round(final_tr_loss, 5),
            "final_train_acc": round(final_tr_acc, 3),
            "params": n_params,
            "params_m": n_params / 1e6,
            "epochs": cfg["epochs"],
            "lr": cfg["lr"],
            "weight_decay": cfg["wd"],
            "wall_sec": wall,
            "epoch_history": ep_hist,
        })
        ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"  [{ts}] [BB*|{ds:9s}|seed {seed}] acc={acc:6.2f}% ({ok}/{tot}) params={n_params/1e6:.2f}M ({wall:.1f}s)", flush=True)

    seeds_csv = os.path.join(raw_dir, "bb_ref_seeds.csv")
    with open(seeds_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "correct", "total", "test_acc", "final_train_loss", "final_train_acc", "params", "epochs", "lr", "weight_decay", "wall_sec"])
        for r in runs:
            w.writerow([r["seed"], r["correct"], r["total"], round(r["test_acc"], 6), r["final_train_loss"], r["final_train_acc"], r["params"], r["epochs"], r["lr"], r["weight_decay"], r["wall_sec"]])

    epochs_csv = os.path.join(raw_dir, "bb_ref_epochs.csv")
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
    summary = {
        "dataset": ds,
        "model": "bb_ref",
        "arch": cfg["arch"],
        "n_seeds": seeds,
        "params": runs[0]["params"],
        "params_m": round(runs[0]["params_m"], 5),
        "mean": round(mean, 4),
        "sd_ddof1": round(sd, 4),
        "best": round(best, 4),
        "seeds_csv": seeds_csv,
        "epochs_csv": epochs_csv,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "runs": runs,
    }
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"==> SUMMARY [BB*|{ds:9s}|{cfg['arch']}]: {mean:.2f} ± {sd:.2f} (best {best:.2f}) | Params={runs[0]['params_m']:.2f}M", flush=True)
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["heartbeat", "mnist", "fmnist", "cifar10", "stl10"])
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--out_dir", type=str, default="./results/table3")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] Table 3 BB* CMD={' '.join(sys.argv)} | gpu={torch.cuda.get_device_name(0)}", flush=True)
    for ds in args.datasets:
        run_dataset_bb(ds, args.seeds, args.out_dir, device, args.force)
    print("\n=== TABLE 3 BB* REFERENCE DONE ===", flush=True)


if __name__ == "__main__":
    main()
