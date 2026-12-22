from typing import Optional, Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from vision_backbones import FrozenBackboneTPAMClassifier, IMAGENET_MEAN, IMAGENET_STD


def get_zero_norm(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Black [0, 0, 0] in [0, 1] RGB space expressed in ImageNet-normalized tensor space."""
    mean = torch.tensor(IMAGENET_MEAN, device=device, dtype=dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=device, dtype=dtype).view(1, 3, 1, 1)
    return (0.0 - mean) / std


def mask_in_pixel_01(x: torch.Tensor, mask: torch.Tensor, zero_norm: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Apply mask in [0, 1] RGB pixel space, then re-normalize:
    ((x * std + mean) * mask - mean) / std = x * mask + zero_norm * (1 - mask).
    """
    if zero_norm is None:
        zero_norm = get_zero_norm(x.device, x.dtype)
    return x * mask + zero_norm * (1.0 - mask)


def norm_2d(m: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Min-max normalize 2D saliency map (H, W) or (B, H, W) to [0, 1]."""
    if m.ndim == 2:
        mn = m.min()
        mx = m.max()
        return (m - mn) / (mx - mn + eps)
    flat = m.flatten(1)
    mn = flat.min(dim=1, keepdim=True)[0]
    mx = flat.max(dim=1, keepdim=True)[0]
    return ((flat - mn) / (mx - mn + eps)).view_as(m)


def upsample_norm(cam: torch.Tensor, size: Tuple[int, int]) -> torch.Tensor:
    """Bilinear upsample (B, H_f, W_f) -> (B, H, W) and min-max normalize to [0, 1]."""
    up = F.interpolate(cam.unsqueeze(1), size=size, mode="bilinear", align_corners=False).squeeze(1)
    return norm_2d(up)


def cam_baseline(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
                 target: torch.Tensor, feat: Optional[torch.Tensor] = None,
                 linear_fc: Optional[nn.Linear] = None) -> torch.Tensor:
    """CAM: scalar per-channel weight * A_l, summed over channels, ReLU, upsample.
    Uses either the paired linear head weights (standard CAM) or the spatially-averaged
    1st-order TPAM channel weights when linear_fc is not supplied.
    """
    with torch.no_grad():
        if feat is None:
            feat = model.backbone(x)
        if linear_fc is not None:
            w = linear_fc.weight[target]  # (B, C)
        else:
            # First-order spatially averaged channel weight from TPAM head
            r1 = model.head.ranks[0]
            lam1 = model.head.classifier.weight[target, :r1]  # (B, R1)
            wc = model.head.u_c[0]  # (C, R1)
            wh_mean = model.head.u_h[0].mean(dim=0)  # (R1,)
            ww_mean = model.head.u_w[0].mean(dim=0)  # (R1,)
            eff = lam1 * (wh_mean * ww_mean).unsqueeze(0)  # (B, R1)
            w = torch.matmul(eff, wc.T)  # (B, C)
        cam = F.relu((w.unsqueeze(-1).unsqueeze(-1) * feat).sum(dim=1))
        return upsample_norm(cam, x.shape[-2:])


def grad_cam(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
             target: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Grad-CAM operating on the frozen-backbone TPAM-head classifier."""
    if feat is None:
        with torch.no_grad():
            feat = model.backbone(x)
    f = feat.detach().requires_grad_(True)
    logits = model.head(f)
    scores = logits.gather(1, target.unsqueeze(1)).sum()
    grads = torch.autograd.grad(scores, f)[0]
    weights = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * f.detach()).sum(dim=1))
    return upsample_norm(cam, x.shape[-2:])


def grad_cam_pp(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
                target: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Grad-CAM++ (Chattopadhay et al., 2018) on the TPAM-head classifier."""
    if feat is None:
        with torch.no_grad():
            feat = model.backbone(x)
    f = feat.detach().requires_grad_(True)
    logits = model.head(f)
    scores = logits.gather(1, target.unsqueeze(1)).sum()
    grads = torch.autograd.grad(scores, f)[0]
    grads_2 = grads.pow(2)
    grads_3 = grads.pow(3)
    sum_act = f.detach().sum(dim=(2, 3), keepdim=True)
    denom = 2.0 * grads_2 + sum_act * grads_3 + 1e-8
    alpha = grads_2 / denom
    weights = (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * f.detach()).sum(dim=1))
    return upsample_norm(cam, x.shape[-2:])


def xgrad_cam(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
              target: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """XGrad-CAM (Fu et al., 2020) on the TPAM-head classifier."""
    if feat is None:
        with torch.no_grad():
            feat = model.backbone(x)
    f = feat.detach().requires_grad_(True)
    logits = model.head(f)
    scores = logits.gather(1, target.unsqueeze(1)).sum()
    grads = torch.autograd.grad(scores, f)[0]
    act = f.detach()
    weights = (grads * act).sum(dim=(2, 3), keepdim=True) / (act.sum(dim=(2, 3), keepdim=True) + 1e-8)
    cam = F.relu((weights * act).sum(dim=1))
    return upsample_norm(cam, x.shape[-2:])


def layer_cam(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
              target: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Layer-CAM (Jiang et al., 2021) on the TPAM-head classifier."""
    if feat is None:
        with torch.no_grad():
            feat = model.backbone(x)
    f = feat.detach().requires_grad_(True)
    logits = model.head(f)
    scores = logits.gather(1, target.unsqueeze(1)).sum()
    grads = torch.autograd.grad(scores, f)[0]
    cam = F.relu((F.relu(grads) * f.detach()).sum(dim=1))
    return upsample_norm(cam, x.shape[-2:])


def sgrad_cam_pp(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
                 target: torch.Tensor, n_samples: int = 10, stdev_spread: float = 0.15) -> torch.Tensor:
    """SmoothGrad-CAM++ (Omeiza et al., 2019): averages Grad-CAM++ gradients over noisy inputs."""
    B, _, H, W = x.shape
    device = x.device
    span = (x.flatten(1).max(dim=1)[0] - x.flatten(1).min(dim=1)[0]).view(B, 1, 1, 1)
    sigma = stdev_spread * span

    with torch.no_grad():
        base_feat = model.backbone(x)

    acc_g1 = torch.zeros_like(base_feat)
    acc_g2 = torch.zeros_like(base_feat)
    acc_g3 = torch.zeros_like(base_feat)
    for _ in range(n_samples):
        xn = x + torch.randn_like(x) * sigma
        with torch.no_grad():
            fn = model.backbone(xn)
        f = fn.detach().requires_grad_(True)
        logits = model.head(f)
        scores = logits.gather(1, target.unsqueeze(1)).sum()
        g = torch.autograd.grad(scores, f)[0]
        acc_g1 += g
        acc_g2 += g.pow(2)
        acc_g3 += g.pow(3)

    g1 = acc_g1 / n_samples
    g2 = acc_g2 / n_samples
    g3 = acc_g3 / n_samples
    sum_act = base_feat.sum(dim=(2, 3), keepdim=True)
    alpha = g2 / (2.0 * g2 + sum_act * g3 + 1e-8)
    weights = (alpha * F.relu(g1)).sum(dim=(2, 3), keepdim=True)
    cam = F.relu((weights * base_feat).sum(dim=1))
    return upsample_norm(cam, (H, W))


@torch.no_grad()
def p_cam(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
          target: torch.Tensor, feat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """P-CAM (Section 4.2.1, Eqs. 13-14):
    L_P-CAM^c = ReLU(norm(s(IM^c(A_l)))), purely analytical on A_l (0 backward, 0 extra forward).
    """
    if feat is None:
        feat = model.backbone(x)
    im_tensor = model.head.importance_tensor(feat, target)  # (B, C, H_f, W_f)
    spatial = im_tensor.sum(dim=1)  # s(alpha_l^c): (B, H_f, W_f)
    # Rectify negative contributions first (matching Grad-CAM / CAM family convention;
    # equivalent to ReLU(s / max|s|) followed by [0, 1] upsampled normalization)
    cam = F.relu(spatial)
    return upsample_norm(cam, x.shape[-2:])


@torch.no_grad()
def score_cam(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
              target: torch.Tensor, feat: Optional[torch.Tensor] = None,
              chunk_size: int = 128) -> torch.Tensor:
    """Official Score-CAM (Wang et al., CVPR 2020):
    Masks each image in [0, 1] RGB pixel space (true black background) and weights
    channels using softmax-normalized target-class probabilities F.softmax(logits)[:, c].
    """
    if feat is None:
        feat = model.backbone(x)
    B, C, Hf, Wf = feat.shape
    H, W = x.shape[-2:]
    zero_norm = get_zero_norm(x.device, x.dtype)
    out_maps = []
    for b in range(B):
        xb = x[b:b + 1]  # (1, 3, H, W)
        fb = feat[b]     # (C, Hf, Wf)
        tb = int(target[b].item())
        # Upsample all C channels to (C, 1, H, W) and min-max normalize each channel
        up = F.interpolate(fb.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)  # (C, 1, H, W)
        flat = up.view(C, -1)
        mn = flat.min(dim=1, keepdim=True)[0]
        mx = flat.max(dim=1, keepdim=True)[0]
        valid = (mx - mn).squeeze(1) > 1e-8
        masks = ((flat - mn) / (mx - mn + 1e-8)).view(C, 1, H, W)

        scores = torch.zeros(C, device=x.device)
        for s in range(0, C, chunk_size):
            e = min(C, s + chunk_size)
            masked_batch = mask_in_pixel_01(xb, masks[s:e], zero_norm)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(masked_batch).float()
            scores[s:e] = F.softmax(logits, dim=1)[:, tb]

        scores = torch.where(valid, scores, torch.zeros_like(scores))
        weights = F.softmax(scores, dim=0).view(C, 1, 1)
        cam = F.relu((weights * fb).sum(dim=0))  # (Hf, Wf)
        out_maps.append(upsample_norm(cam.unsqueeze(0), (H, W))[0])
    return torch.stack(out_maps, dim=0)


@torch.no_grad()
def pi_cam(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
           target: torch.Tensor, feat: Optional[torch.Tensor] = None,
           chunk_size: int = 128, baseline_feat: Optional[torch.Tensor] = None) -> torch.Tensor:
    """PI-CAM (Section 4.2.2, Eqs. 15-17 & Fig. 3b):
    Masks each image in [0, 1] RGB pixel space against the matching all-black baseline X_b,
    computes s(alpha_{i_c}^c) = s(IM^c(f(X * H_l^{i_c}))) - s(IM^c(f(X_b))), and aggregates
    each channel's rectified saliency map weighted by its positive net target-class
    contribution ReLU(sum_{h,w} s(alpha_{i_c}^c)) (exact P^c(X*H) - P^c(X_b) by Eq. 12 completeness).
    """
    if feat is None:
        feat = model.backbone(x)
    B, C, Hf, Wf = feat.shape
    H, W = x.shape[-2:]
    zero_norm = get_zero_norm(x.device, x.dtype)
    if baseline_feat is None:
        baseline_feat = model.backbone(zero_norm.expand(1, 3, H, W))  # (1, C, Hf, Wf)

    out_maps = []
    for b in range(B):
        xb = x[b:b + 1]
        fb = feat[b]
        tb = target[b:b + 1]  # (1,)
        im_base_s = model.head.importance_tensor(baseline_feat, tb).sum(dim=1)[0]  # (Hf, Wf)

        up = F.interpolate(fb.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)  # (C, 1, H, W)
        flat = up.view(C, -1)
        mn = flat.min(dim=1, keepdim=True)[0]
        mx = flat.max(dim=1, keepdim=True)[0]
        valid_mask = ((mx - mn).squeeze(1) > 1e-8).float()
        masks = ((flat - mn) / (mx - mn + 1e-8)).view(C, 1, H, W)

        accum = torch.zeros((Hf, Wf), device=x.device)
        for s in range(0, C, chunk_size):
            e = min(C, s + chunk_size)
            m_batch = mask_in_pixel_01(xb, masks[s:e], zero_norm)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f_masked = model.backbone(m_batch).float()
            t_rep = tb.expand(e - s)
            im_masked_s = model.head.importance_tensor(f_masked, t_rep).sum(dim=1)  # (chunk, Hf, Wf)
            vm = valid_mask[s:e].view(-1, 1, 1)
            diff = (im_masked_s - im_base_s.unsqueeze(0)) * vm  # s(alpha_{i_c}^c)
            # Exact Eq.(12) completeness channel evidence gain: P^c(f(X*H)) - P^c(f(X_b))
            ch_gain = F.relu(diff.sum(dim=(1, 2), keepdim=True))
            accum = accum + (F.relu(diff) * ch_gain).sum(dim=0)

        out_maps.append(upsample_norm(accum.unsqueeze(0), (H, W))[0])
    return torch.stack(out_maps, dim=0)


def fullgrad_vgg16(model: FrozenBackboneTPAMClassifier, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """FullGrad (Eq. 20, Srinivas & Fleuret 2019) on end-to-end VGG-16 + TPAM head."""
    assert model.backbone.name == "vgg16"
    B, _, H, W = x.shape
    xin = x.detach().clone().requires_grad_(True)

    # Hook pre-activation conv outputs to obtain spatial bias gradients grad_{b_l} P^c(X)
    conv_outputs = []
    conv_biases = []
    hooks = []

    def make_hook(bias_param):
        def _hook(module, inp, out):
            out.retain_grad()
            conv_outputs.append(out)
            conv_biases.append(bias_param.detach())
        return _hook

    for m in model.backbone.features.modules():
        if isinstance(m, nn.Conv2d) and m.bias is not None:
            hooks.append(m.register_forward_hook(make_hook(m.bias)))

    try:
        logits = model(xin)
        score = logits.gather(1, target.unsqueeze(1)).sum()
        model.zero_grad(set_to_none=True)
        score.backward()

        def psi(t: torch.Tensor) -> torch.Tensor:
            # |.|, sum over channels, min-max to [0, 1], bilinear upsample to (H, W)
            s = t.abs().sum(dim=1)  # (B, h, w)
            s = norm_2d(s)
            if s.shape[-2:] != (H, W):
                s = F.interpolate(s.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False).squeeze(1)
            return s

        total = psi(xin.grad * xin.detach())
        for out_t, b_vec in zip(conv_outputs, conv_biases):
            if out_t.grad is not None:
                b_cast = b_vec.view(1, -1, 1, 1)
                total = total + psi(out_t.grad * b_cast)
        return norm_2d(total)
    finally:
        for h in hooks:
            h.remove()


def adapted_lrp_vgg16(model: FrozenBackboneTPAMClassifier, x: torch.Tensor,
                      target: torch.Tensor, eps: float = 1e-6, gamma: float = 0.25) -> torch.Tensor:
    """Adapted LRP (Section 5.2.2, Eqs. 18-19 + composite VGG-16 rules):
    - Two-step eps-stabilized polynomial-head rule across TPAM head
    - LRP-eps on blocks 4-5, LRP-gamma on blocks 1-3 (excluding conv1), z^B on conv1
    - Identity for ReLU, winner-takes-all routing for MaxPool2d.
    """
    assert model.backbone.name == "vgg16"
    device = x.device
    B = x.size(0)
    layers = list(model.backbone.features)

    # 1. Forward pass caching activations (clone to prevent inplace ReLU mutation)
    acts = [x.detach().clone()]
    h = x.detach()
    with torch.no_grad():
        for layer in layers:
            h = layer(h)
            acts.append(h.clone())

        feat = acts[-1]  # A_l: (B, 512, 7, 7)
        s_list, logits = model.head.forward_components(feat)
        # Step 1 & 2: Eqs. (18)-(19) across TPAM head
        pc = logits.gather(1, target.unsqueeze(1)).squeeze(1)  # (B,)
        b_c = model.head.classifier.bias[target]  # (B,)
        lam_all = model.head.classifier.weight[target]  # (B, sum_R)

        def sgn_pos(t: torch.Tensor) -> torch.Tensor:
            return torch.where(t >= 0, torch.ones_like(t), -torch.ones_like(t))

        denom_head = pc + eps * sgn_pos(pc)  # sum z_kr + b_c + eps*sign(P^c)
        R_L = torch.zeros_like(feat)
        offset = 0
        for deg, r, s_k, wc, wh, ww in zip(
            model.head.degrees, model.head.ranks, s_list,
            model.head.u_c, model.head.u_h, model.head.u_w
        ):
            lam = lam_all[:, offset:offset + r]
            offset += r
            z_kr = lam * (s_k if deg == 1 else s_k.pow(deg))  # (B, R_k)
            R_kr = (z_kr / denom_head.unsqueeze(1)) * pc.unsqueeze(1)  # Eq. (18): (B, R_k)
            coeff = R_kr / (s_k + eps * sgn_pos(s_k))  # (B, R_k)
            hw_r = wh.unsqueeze(1) * ww.unsqueeze(0)
            bcr = coeff.unsqueeze(1) * wc.unsqueeze(0)
            u_weighted = torch.einsum("bcr,hwr->bchw", bcr, hw_r)
            R_L = R_L + u_weighted * feat  # Eq. (19)

    # 2. Propagate R_L backward through VGG-16 layers via composite LRP rules
    R = R_L.detach()
    # VGG-16 conv layer indices: block1=[0,2], block2=[5,7], block3=[10,12,14], block4=[17,19,21], block5=[24,26,28]
    # First conv is idx 0 (z^B); blocks 1-3 excluding idx 0 -> idx in {2,5,7,10,12,14} (LRP-gamma); blocks 4-5 -> idx >= 17 (LRP-eps)
    mean_t = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1)
    low_b = (0.0 - mean_t) / std_t
    high_b = (1.0 - mean_t) / std_t

    for idx in range(len(layers) - 1, -1, -1):
        layer = layers[idx]
        a_in = acts[idx].detach().requires_grad_(True)

        if isinstance(layer, nn.ReLU):
            continue  # identity pass-through
        elif isinstance(layer, nn.MaxPool2d):
            # Winner-takes-all routing via gradient of maxpool
            z = layer(a_in)
            s = R / (z.detach() + eps * torch.where(z.detach() >= 0, torch.ones_like(z), -torch.ones_like(z)))
            c = torch.autograd.grad((z * s.detach()).sum(), a_in)[0]
            R = (a_in.detach() * c).detach()
        elif isinstance(layer, nn.Conv2d):
            if idx == 0:
                # z^B-rule on first convolutional layer bounded by [l_i, h_i]
                # z = conv(a, w) - conv(l, w^+) - conv(h, w^-); by Euler's theorem,
                # ∂(z*s)/∂l = -conv^T(s, w^+), so R = a*g_a + l*g_l + h*g_h conserves R exactly.
                w = layer.weight.detach()
                w_pos = w.clamp(min=0.0)
                w_neg = w.clamp(max=0.0)
                l_in = low_b.expand_as(a_in).detach().requires_grad_(True)
                h_in = high_b.expand_as(a_in).detach().requires_grad_(True)
                z = (
                    F.conv2d(a_in, w, None, stride=layer.stride, padding=layer.padding)
                    - F.conv2d(l_in, w_pos, None, stride=layer.stride, padding=layer.padding)
                    - F.conv2d(h_in, w_neg, None, stride=layer.stride, padding=layer.padding)
                )
                z_stab = z.detach() + eps * torch.where(z.detach() >= 0, torch.ones_like(z), -torch.ones_like(z))
                s = (R / z_stab).detach()
                g_a, g_l, g_h = torch.autograd.grad((z * s).sum(), (a_in, l_in, h_in))
                R = (a_in.detach() * g_a + l_in.detach() * g_l + h_in.detach() * g_h).detach()
            elif idx < 17:
                # LRP-gamma (gamma=0.25, eps=1e-6) on blocks 1-3 with bias in denominator
                w = layer.weight.detach()
                b = layer.bias.detach() if layer.bias is not None else None
                w_rho = w + gamma * w.clamp(min=0.0)
                b_rho = (b + gamma * b.clamp(min=0.0)) if b is not None else None
                z = F.conv2d(a_in, w_rho, b_rho, stride=layer.stride, padding=layer.padding)
                z_stab = z.detach() + eps * torch.where(z.detach() >= 0, torch.ones_like(z), -torch.ones_like(z))
                s = (R / z_stab).detach()
                c = torch.autograd.grad((z * s).sum(), a_in)[0]
                R = (a_in.detach() * c).detach()
            else:
                # LRP-eps (eps=1e-6) on blocks 4-5
                z = layer(a_in)
                z_stab = z.detach() + eps * torch.where(z.detach() >= 0, torch.ones_like(z), -torch.ones_like(z))
                s = (R / z_stab).detach()
                c = torch.autograd.grad((z * s).sum(), a_in)[0]
                R = (a_in.detach() * c).detach()

    # Sum across RGB channels, ReLU, min-max normalize to [0, 1]
    return norm_2d(F.relu(R.sum(dim=1)))
