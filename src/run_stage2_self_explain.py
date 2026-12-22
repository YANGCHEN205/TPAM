import argparse
import csv
import datetime
import json
import os
import time
from typing import Dict, Any, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_utils import load_dataset
from models import geom_scale
from run_table3 import build_model, set_seed


def normalize_map(m: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalize per sample over spatial dims to [0, 1]. m: (B, H, W)."""
    flat = m.flatten(1)
    mn = flat.min(dim=1, keepdim=True)[0]
    mx = flat.max(dim=1, keepdim=True)[0]
    norm = (flat - mn) / (mx - mn + eps)
    return norm.view_as(m)


@torch.no_grad()
def self_explain_gam(model: nn.Module, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact linear attribution w_c * x for GAMLinear."""
    # x: (B, H, W)
    W = model.fc.weight[targets]  # (B, D)
    attr = W * x.flatten(1)
    return attr.view_as(x)


@torch.no_grad()
def self_explain_spam_or_ttpam(model: nn.Module, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact closed-form self-explanation via Eq. (11)/(12):
    IM^c(X) = sum_{k,r} lambda_{kr}^c * (U_{kr} * X_tilde_k) * <U_{kr}, X_tilde_k>^(k-1).
    """
    B = x.size(0)
    xf = x.flatten(1)  # (B, D)
    cls_w = model.classifier.weight[targets]  # (B, sum_R)
    attr = torch.zeros_like(xf)

    is_spam = hasattr(model, "poly_layers")
    layers = model.poly_layers if is_spam else model.factors
    offset = 0
    for layer_or_u, deg in zip(layers, model.degrees):
        U = layer_or_u.weight if is_spam else layer_or_u.flatten(1)  # (R_k, D)
        R_k = U.size(0)
        lam = cls_w[:, offset:offset + R_k]  # (B, R_k)
        offset += R_k

        xi = geom_scale(xf, deg) if model.use_geometric_mean else xf
        inner = F.linear(xi, U)  # (B, R_k)
        coeff = lam if deg == 1 else lam * inner.pow(deg - 1)  # (B, R_k)
        # sum_r coeff[b, r] * U[r, d] * xi[b, d]
        weighted_u = torch.matmul(coeff, U)  # (B, D)
        attr = attr + weighted_u * xi
    return attr.view_as(x)


@torch.no_grad()
def self_explain_vtpam(model: nn.Module, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Exact closed-form self-explanation Eq. (12) for V-TPAM (2D or 3D)."""
    B = x.size(0)
    x_t = x.view(B, *model.input_shape)
    cls_w = model.classifier.weight[targets]  # (B, sum_R)
    attr = torch.zeros_like(x_t)
    offset = 0
    for layer, deg in zip(model.layers, model.degrees):
        R_k = layer.rank
        lam = cls_w[:, offset:offset + R_k]
        offset += R_k
        xi = geom_scale(x_t, deg) if model.use_geometric_mean else x_t
        inner = layer(xi)  # (B, R_k)
        coeff = lam if deg == 1 else lam * inner.pow(deg - 1)  # (B, R_k)
        if layer.ndim == 2:
            # U_kr = u1[i,r] * u2[j,r]; sum_r coeff[b,r] * u1[i,r] * u2[j,r]
            w1, w2 = layer.weights[0], layer.weights[1]  # (I1,R), (I2,R)
            # (B, R) * (I1, R) -> (B, I1, R) @ (R, I2) -> (B, I1, I2)
            wu = torch.einsum("br,ir,jr->bij", coeff, w1, w2)
        else:
            w1, w2, w3 = layer.weights[0], layer.weights[1], layer.weights[2]
            wu = torch.einsum("br,ir,jr,kr->bijk", coeff, w1, w2, w3)
        attr = attr + wu * xi
    return attr


@torch.no_grad()
def lime_explain_batch(model: nn.Module, x: torch.Tensor, targets: torch.Tensor,
                       grid_h: int = 7, grid_w: int = 7, n_samples: int = 256,
                       kernel_width: float = 0.25, seed: int = 42) -> torch.Tensor:
    """Exact GPU-vectorized LIME (Ribeiro et al. 2016) over superpixel grid."""
    device = x.device
    B, H, W = x.shape[0], x.shape[-2], x.shape[-1]
    n_sp = grid_h * grid_w
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    attrs = torch.zeros_like(x)

    # Precompute pixel-to-superpixel upsampling grid
    for i in range(B):
        xi = x[i:i + 1]  # (1, H, W) or (1, C, H, W)
        ci = int(targets[i].item())
        # Binary masks Z in {0, 1}^{n_samples x n_sp}, first row all-ones
        Z = (torch.rand((n_samples, n_sp), generator=g, device=device) > 0.5).float()
        Z[0] = 1.0
        Z_grid = Z.view(n_samples, 1, grid_h, grid_w)
        masks = F.interpolate(Z_grid, size=(H, W), mode="nearest")  # (S, 1, H, W)
        if xi.ndim == 3:
            masked_x = xi * masks.squeeze(1)  # (S, H, W)
        else:
            masked_x = xi * masks  # (S, C, H, W)

        probs = F.softmax(model(masked_x), dim=1)[:, ci]  # (S,)
        # Cosine distance to all-ones vector
        ones = torch.ones((1, n_sp), device=device)
        cos_sim = F.cosine_similarity(Z, ones, dim=1).clamp(-1.0, 1.0)
        dist = 1.0 - cos_sim
        weights = torch.exp(-(dist ** 2) / (kernel_width ** 2))  # (S,)

        # Weighted Ridge regression: (Z_aug^T W Z_aug + alpha I) beta = Z_aug^T W y
        Z_aug = torch.cat([Z, torch.ones((n_samples, 1), device=device)], dim=1)  # (S, n_sp+1)
        Zw = Z_aug * weights.unsqueeze(1)
        A = Zw.T @ Z_aug + 1.0 * torch.eye(n_sp + 1, device=device)
        b = Zw.T @ probs
        beta = torch.linalg.solve(A, b)[:-1]  # (n_sp,)
        sp_map = F.interpolate(beta.view(1, 1, grid_h, grid_w), size=(H, W), mode="nearest")
        if xi.ndim == 3:
            attrs[i] = sp_map[0, 0]
        else:
            attrs[i] = sp_map[0].expand_as(x[i])
    return attrs


def shap_explain_batch(model: nn.Module, x: torch.Tensor, targets: torch.Tensor,
                       bg: torch.Tensor, n_samples: int = 50, seed: int = 42) -> torch.Tensor:
    """GradientSHAP (Expected Gradients, Lundberg & Lee / Erion et al.) on GPU."""
    device = x.device
    B = x.size(0)
    n_bg = bg.size(0)
    g = torch.Generator(device=device)
    g.manual_seed(seed)
    total_attr = torch.zeros_like(x)

    for _ in range(n_samples):
        idx = torch.randint(0, n_bg, (B,), generator=g, device=device)
        x_base = bg[idx]
        alpha = torch.rand((B,) + (1,) * (x.ndim - 1), generator=g, device=device)
        x_interp = (x_base + alpha * (x - x_base)).detach().requires_grad_(True)
        logits = model(x_interp)
        scores = logits.gather(1, targets.unsqueeze(1)).sum()
        grads = torch.autograd.grad(scores, x_interp)[0]
        total_attr = total_attr + grads * (x - x_base)
    return total_attr / float(n_samples)


@torch.no_grad()
def eval_faithfulness_2d(model: nn.Module, X: torch.Tensor, targets: torch.Tensor,
                         maps_2d: torch.Tensor, n_steps: int = 28) -> Dict[str, Any]:
    """Compute AD(%), AI(%), Ins(%), Del(%) uniformly in [0, 100]% with per-image arrays & 5-split SD."""
    B, H, W = X.shape
    D = H * W
    device = X.device

    # Positive normalized saliency map for AD / AI masking
    pos_maps = normalize_map(F.relu(maps_2d))  # (B, H, W) in [0, 1]
    orig_probs = F.softmax(model(X), dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)  # (B,)
    masked_probs = F.softmax(model(X * pos_maps), dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)

    ad_arr = (torch.clamp(orig_probs - masked_probs, min=0.0) / (orig_probs + 1e-8)) * 100.0
    ai_arr = (masked_probs > orig_probs).float() * 100.0

    # Insertion & Deletion curves (sorted by full attribution descending)
    order = maps_2d.flatten(1).argsort(dim=1, descending=True)  # (B, D)
    xf = X.flatten(1)
    step_sizes = np.linspace(0, D, n_steps + 1, dtype=int)

    ins_curves = torch.zeros((B, n_steps + 1), device=device)
    del_curves = torch.zeros((B, n_steps + 1), device=device)
    batch_idx = torch.arange(B, device=device).unsqueeze(1)

    for s_idx, k in enumerate(step_sizes):
        mask_top = torch.zeros((B, D), device=device)
        if k > 0:
            mask_top[batch_idx, order[:, :k]] = 1.0
        # Insertion: start from 0, add top-k pixels
        x_ins = (xf * mask_top).view(B, H, W)
        p_ins = F.softmax(model(x_ins), dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        ins_curves[:, s_idx] = p_ins
        # Deletion: start from X, remove top-k pixels
        x_del = (xf * (1.0 - mask_top)).view(B, H, W)
        p_del = F.softmax(model(x_del), dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
        del_curves[:, s_idx] = p_del

    xs = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    ins_auc = torch.trapz(ins_curves, xs, dim=1) * 100.0  # [0, 100]%
    del_auc = torch.trapz(del_curves, xs, dim=1) * 100.0  # [0, 100]%

    def summarize(arr: torch.Tensor):
        a = arr.cpu().numpy().astype(np.float64)
        # Also compute 5 equal-fold split means -> sample SD (ddof=1)
        folds = np.array_split(a, 5)
        fold_means = np.array([f.mean() for f in folds])
        return {
            "mean": round(float(a.mean()), 4),
            "se": round(float(a.std(ddof=1) / np.sqrt(len(a))), 4),
            "sd_5fold": round(float(fold_means.std(ddof=1)), 4),
            "sd_per_img": round(float(a.std(ddof=1)), 4),
        }

    return {
        "AD": summarize(ad_arr),
        "AI": summarize(ai_arr),
        "Ins": summarize(ins_auc),
        "Del": summarize(del_auc),
        "n_images": int(B),
        "_raw": {
            "AD": ad_arr.cpu().numpy().astype(np.float64),
            "AI": ai_arr.cpu().numpy().astype(np.float64),
            "Ins": ins_auc.cpu().numpy().astype(np.float64),
            "Del": del_auc.cpu().numpy().astype(np.float64),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_images", type=int, default=2000)
    parser.add_argument("--ckpt_dir", type=str, default="./checkpoints/table3")
    parser.add_argument("--out_dir", type=str, default="./results/stage2")
    parser.add_argument("--fig_dir", type=str, default="./figures")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_dir = os.path.join(args.out_dir, "raw_per_image")
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(args.fig_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    print(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] Stage 2 Self-Explain (N={args.n_images}, GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    table4_results: Dict[str, Any] = {}
    table5_results: Dict[str, Any] = {}
    fig9_samples = {}

    for ds in ["mnist", "fmnist"]:
        print(f"\n=== Stage 2 Self-Explain Evaluation: {ds} ===", flush=True)
        tr_ds, te_ds, input_shape, num_classes = load_dataset(ds)
        X_tr_all = tr_ds.tensors[0].to(device)
        X_te_all = te_ds.tensors[0].to(device)
        y_te_all = te_ds.tensors[1].to(device)

        # Deterministic random 2000 test images
        rng = np.random.RandomState(42)
        sel = rng.choice(len(X_te_all), size=min(args.n_images, len(X_te_all)), replace=False)
        X_sub = X_te_all[sel]
        y_sub = y_te_all[sel]

        # Load trained T-TPAM (Order 2) checkpoint from Stage 1
        ckpt_tpam = torch.load(os.path.join(args.ckpt_dir, ds, "ttpam_o2_seed0.pt"), map_location=device, weights_only=False)
        model_tpam = build_model("ttpam_o2", ds, input_shape, num_classes).to(device)
        model_tpam.load_state_dict(ckpt_tpam["state_dict"])
        model_tpam.eval()

        with torch.no_grad():
            preds = model_tpam(X_sub).argmax(dim=1)
        print(f"  Loaded {ds} T-TPAM (seed0 acc={ckpt_tpam['test_acc']:.2f}%, sub acc={(preds==y_sub).float().mean()*100:.2f}%)", flush=True)

        # 1. Self-Explain (Eq. 12)
        t0 = time.time()
        maps_self = self_explain_spam_or_ttpam(model_tpam, X_sub, preds)
        res_self = eval_faithfulness_2d(model_tpam, X_sub, preds, maps_self)
        print(f"  [{ds}] Self-Explain ({time.time()-t0:.1f}s): AD={res_self['AD']['mean']:.2f}±{res_self['AD']['sd_5fold']:.2f}, AI={res_self['AI']['mean']:.2f}±{res_self['AI']['sd_5fold']:.2f}, Ins={res_self['Ins']['mean']:.2f}±{res_self['Ins']['sd_5fold']:.2f}, Del={res_self['Del']['mean']:.2f}±{res_self['Del']['sd_5fold']:.2f}", flush=True)

        # 2. SHAP (GradientSHAP with 50 samples against 256 random train backgrounds)
        t0 = time.time()
        bg = X_tr_all[rng.choice(len(X_tr_all), size=256, replace=False)]
        maps_shap = torch.cat([
            shap_explain_batch(model_tpam, X_sub[i:i+250], preds[i:i+250], bg, n_samples=50, seed=42+i)
            for i in range(0, len(X_sub), 250)
        ], dim=0)
        res_shap = eval_faithfulness_2d(model_tpam, X_sub, preds, maps_shap)
        print(f"  [{ds}] SHAP         ({time.time()-t0:.1f}s): AD={res_shap['AD']['mean']:.2f}±{res_shap['AD']['sd_5fold']:.2f}, AI={res_shap['AI']['mean']:.2f}±{res_shap['AI']['sd_5fold']:.2f}, Ins={res_shap['Ins']['mean']:.2f}±{res_shap['Ins']['sd_5fold']:.2f}, Del={res_shap['Del']['mean']:.2f}±{res_shap['Del']['sd_5fold']:.2f}", flush=True)

        # 3. LIME (7x7 superpixels, 256 perturbations)
        t0 = time.time()
        maps_lime = lime_explain_batch(model_tpam, X_sub, preds, grid_h=7, grid_w=7, n_samples=256, seed=42)
        res_lime = eval_faithfulness_2d(model_tpam, X_sub, preds, maps_lime)
        print(f"  [{ds}] LIME         ({time.time()-t0:.1f}s): AD={res_lime['AD']['mean']:.2f}±{res_lime['AD']['sd_5fold']:.2f}, AI={res_lime['AI']['mean']:.2f}±{res_lime['AI']['sd_5fold']:.2f}, Ins={res_lime['Ins']['mean']:.2f}±{res_lime['Ins']['sd_5fold']:.2f}, Del={res_lime['Del']['mean']:.2f}±{res_lime['Del']['sd_5fold']:.2f}", flush=True)

        def _save_t4_csv(method_name: str, res_dict: Dict[str, Any]):
            raw = res_dict.pop("_raw")
            csv_p = os.path.join(raw_dir, f"table4_{ds}_{method_name.lower().replace('-', '_')}.csv")
            y_t_np = y_sub.cpu().numpy()
            p_np = preds.cpu().numpy()
            with open(csv_p, "w", newline="") as cf:
                w = csv.writer(cf)
                w.writerow(["row_idx", "test_idx", "true_label", "pred_label", "AD", "AI", "Ins", "Del"])
                for i in range(len(sel)):
                    w.writerow([i, int(sel[i]), int(y_t_np[i]), int(p_np[i]),
                                round(float(raw["AD"][i]), 6), round(float(raw["AI"][i]), 6),
                                round(float(raw["Ins"][i]), 6), round(float(raw["Del"][i]), 6)])
            res_dict["raw_csv"] = csv_p

        _save_t4_csv("Self-Explain", res_self)
        _save_t4_csv("SHAP", res_shap)
        _save_t4_csv("LIME", res_lime)

        table4_results[ds] = {
            "LIME": res_lime,
            "SHAP": res_shap,
            "Self-Explain": res_self,
            "model_ckpt_acc": ckpt_tpam["test_acc"],
        }

        # Table 5: Variance of normalized interpretation maps across GAM, SPAM, T-TPAM, V-TPAM (N=2000)
        table5_results[ds] = {}
        vis_maps = {"orig": X_sub[:4].cpu().numpy()}
        for label, mname, fn in [
            ("GAM", "gam", self_explain_gam),
            ("SPAM", "spam_o2", self_explain_spam_or_ttpam),
            ("TPAM", "ttpam_o2", self_explain_spam_or_ttpam),
            ("V-TPAM", "vtpam_o2", self_explain_vtpam),
        ]:
            ck = torch.load(os.path.join(args.ckpt_dir, ds, f"{mname}_seed0.pt"), map_location=device, weights_only=False)
            mdl = build_model(mname, ds, input_shape, num_classes).to(device)
            mdl.load_state_dict(ck["state_dict"])
            mdl.eval()
            with torch.no_grad():
                p = mdl(X_sub).argmax(dim=1)
                im = fn(mdl, X_sub, p)
                # Primary: ReLU-rectified positive evidence map norm(ReLU(IM)) matching Eq. (13)
                vars_relu = normalize_map(F.relu(im)).flatten(1).var(dim=1, unbiased=False).cpu().numpy()
                vars_abs = normalize_map(im.abs()).flatten(1).var(dim=1, unbiased=False).cpu().numpy()
                vars_signed = normalize_map(im).flatten(1).var(dim=1, unbiased=False).cpu().numpy()
            csv_t5 = os.path.join(raw_dir, f"table5_{ds}_{label.lower().replace('-', '_')}.csv")
            p_np = p.cpu().numpy()
            y_t_np = y_sub.cpu().numpy()
            with open(csv_t5, "w", newline="") as cf:
                w = csv.writer(cf)
                w.writerow(["row_idx", "test_idx", "true_label", "pred_label", "relu_minmax_var", "abs_minmax_var", "signed_minmax_var"])
                for i in range(len(sel)):
                    w.writerow([i, int(sel[i]), int(y_t_np[i]), int(p_np[i]),
                                round(float(vars_relu[i]), 8), round(float(vars_abs[i]), 8), round(float(vars_signed[i]), 8)])
            table5_results[ds][label] = {
                "mean_variance": round(float(vars_relu.mean()), 6),
                "sd_variance": round(float(vars_relu.std(ddof=1)), 6),
                "se_variance": round(float(vars_relu.std(ddof=1) / np.sqrt(len(vars_relu))), 6),
                "abs_mean_variance": round(float(vars_abs.mean()), 6),
                "abs_sd_variance": round(float(vars_abs.std(ddof=1)), 6),
                "signed_mean_variance": round(float(vars_signed.mean()), 6),
                "signed_sd_variance": round(float(vars_signed.std(ddof=1)), 6),
                "n_images": int(len(vars_relu)),
                "raw_csv": csv_t5,
            }
            if label in ("GAM", "SPAM", "TPAM"):
                vis_maps[label] = im[:4].cpu().numpy()
            print(f"  [{ds}] Table 5 {label:6s} relu_var={vars_relu.mean():.5f}±{vars_relu.std(ddof=1):.5f} | abs_var={vars_abs.mean():.5f} | signed_var={vars_signed.mean():.5f}", flush=True)

        fig9_samples[ds] = vis_maps
        # Save Fig 8 qualitative panel for MNIST & Fashion-MNIST (matching Table 4!)
        if ds == "mnist":
            fig8_mnist = (X_sub[:2].cpu().numpy(), maps_lime[:2].cpu().numpy(), maps_shap[:2].cpu().numpy(), maps_self[:2].cpu().numpy())
        else:
            fig8_fmnist = (X_sub[:2].cpu().numpy(), maps_lime[:2].cpu().numpy(), maps_shap[:2].cpu().numpy(), maps_self[:2].cpu().numpy())

    # Render Fig 8 (MNIST + Fashion-MNIST matching Table 4!)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    titles = ["Original", "LIME", "SHAP", "Self-Explain (TPAM)"]
    rows_data = [
        (fig8_mnist[0][0], fig8_mnist[1][0], fig8_mnist[2][0], fig8_mnist[3][0]),
        (fig8_mnist[0][1], fig8_mnist[1][1], fig8_mnist[2][1], fig8_mnist[3][1]),
        (fig8_fmnist[0][0], fig8_fmnist[1][0], fig8_fmnist[2][0], fig8_fmnist[3][0]),
        (fig8_fmnist[0][1], fig8_fmnist[1][1], fig8_fmnist[2][1], fig8_fmnist[3][1]),
    ]
    for r_idx, row in enumerate(rows_data):
        for c_idx, img in enumerate(row):
            ax = axes[r_idx, c_idx]
            if c_idx == 0:
                ax.imshow(img, cmap="gray")
            else:
                v = np.max(np.abs(img)) + 1e-8
                ax.imshow(img, cmap="bwr", vmin=-v, vmax=v)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(titles[c_idx], fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(args.fig_dir, "fig8_self_explain_vs_lime_shap.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(args.fig_dir, "fig8_self_explain_vs_lime_shap.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Render Fig 9 (GAM vs SPAM vs TPAM on MNIST and Fashion-MNIST)
    fig, axes = plt.subplots(4, 4, figsize=(10, 10))
    titles9 = ["Original", "GAM", "SPAM", "TPAM"]
    r_list = [
        ("mnist", 0), ("mnist", 1),
        ("fmnist", 0), ("fmnist", 1),
    ]
    for r_idx, (ds, k) in enumerate(r_list):
        d = fig9_samples[ds]
        for c_idx, key in enumerate(["orig", "GAM", "SPAM", "TPAM"]):
            ax = axes[r_idx, c_idx]
            img = d[key][k]
            if c_idx == 0:
                ax.imshow(img, cmap="gray")
            else:
                v = np.max(np.abs(img)) + 1e-8
                ax.imshow(img, cmap="bwr", vmin=-v, vmax=v)
            ax.axis("off")
            if r_idx == 0:
                ax.set_title(titles9[c_idx], fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(args.fig_dir, "fig9_gam_spam_tpam.pdf"), bbox_inches="tight")
    plt.savefig(os.path.join(args.fig_dir, "fig9_gam_spam_tpam.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    with open(os.path.join(args.out_dir, "table4.json"), "w") as f:
        json.dump(table4_results, f, indent=2)
    with open(os.path.join(args.out_dir, "table5.json"), "w") as f:
        json.dump(table5_results, f, indent=2)
    print("\n=== STAGE 2 DONE ===", flush=True)


if __name__ == "__main__":
    main()
