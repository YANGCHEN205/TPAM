import math
from typing import List, Sequence, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def geom_scale(x: torch.Tensor, order: int) -> torch.Tensor:
    """Order-k geometric rescaling: sign(x) * |x|^(1/k), NaN-safe at x == 0."""
    if order == 1:
        return x
    abs_x = x.abs()
    safe_abs = torch.where(abs_x == 0, torch.ones_like(abs_x), abs_x)
    return torch.where(abs_x == 0, torch.zeros_like(x), x.sign() * safe_abs.pow(1.0 / order))


def init_factor_(tensor: torch.Tensor, order: int, init_scheme: str = "poly_mean",
                 q_factor: float = 1.0, m_k: Optional[int] = None) -> None:
    """Initialize factor weights according to Section 3.2.1 (Eq. 9) or standard schemes."""
    with torch.no_grad():
        if init_scheme == "poly_mean":
            # Eq. (9): sigma = Q * (1 / M_k)^(1 / k)
            denom = float(m_k if m_k is not None else tensor.numel())
            sigma = q_factor * ((1.0 / max(denom, 1.0)) ** (1.0 / float(order)))
            tensor.normal_(0.0, sigma)
        elif init_scheme == "kaiming_uniform":
            if tensor.ndim >= 2:
                nn.init.kaiming_uniform_(tensor, a=math.sqrt(5))
            else:
                nn.init.uniform_(tensor, -0.1, 0.1)
        elif init_scheme == "kaiming_normal":
            if tensor.ndim >= 2:
                nn.init.kaiming_normal_(tensor, nonlinearity="linear")
            else:
                nn.init.normal_(tensor, 0.0, 0.05)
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
        else:
            raise ValueError(f"Unknown init_scheme: {init_scheme}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class GAMLinear(nn.Module):
    """First-order linear additive model (GAM Linear): y = Wx + b."""
    def __init__(self, input_shape: Tuple[int, ...], num_classes: int):
        super().__init__()
        self.in_features = math.prod(input_shape)
        self.fc = nn.Linear(self.in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x.flatten(1))


class GA2MLinear(nn.Module):
    """Linear + full pairwise quadratic interaction model: y_c = b_c + w_c^T x + x^T W_c x."""
    def __init__(self, input_shape: Tuple[int, ...], num_classes: int):
        super().__init__()
        d = math.prod(input_shape)
        self.d = d
        self.num_classes = num_classes
        self.linear = nn.Linear(d, num_classes)
        # Parameterized as (d, num_classes * d) for fast cuBLAS GEMM
        self.quad = nn.Parameter(torch.empty(d, num_classes * d))
        nn.init.normal_(self.quad, 0.0, 1.0 / d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.flatten(1)  # (B, D)
        out = self.linear(xf)
        xw = torch.matmul(xf, self.quad).view(xf.size(0), self.num_classes, self.d)
        quad_out = (xw * xf.unsqueeze(1)).sum(dim=-1)
        return out + quad_out


class OrthogonalLinear(nn.Module):
    """Exact Stiefel-manifold orthogonal projection W W^T = I_R (R <= D) via differentiable
    Cholesky whitening L L^T = V V^T + eps*I, W = L^{-1} V (Dubey et al. 2022 SPAM constraint).
    Avoids O(D^3) matrix_exp memory blow-up on high-dimensional inputs (D up to 27,648).
    """
    def __init__(self, in_features: int, out_features: int, eps: float = 1e-6):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.weight_raw = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.orthogonal_(self.weight_raw)
        self.register_buffer("_eye", torch.eye(out_features))

    @property
    def weight(self) -> torch.Tensor:
        V = self.weight_raw
        if self.out_features <= self.in_features:
            G = torch.matmul(V, V.T) + self.eps * self._eye
            L = torch.linalg.cholesky(G)
            return torch.linalg.solve_triangular(L, V, upper=False)
        else:
            # Fallback when R > D: orthonormal columns
            G = torch.matmul(V.T, V) + self.eps * torch.eye(self.in_features, device=V.device, dtype=V.dtype)
            L = torch.linalg.cholesky(G)
            return torch.linalg.solve_triangular(L, V.T, upper=False).T

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class SPAM(nn.Module):
    """Scalable Polynomial Additive Model on vectorized inputs (Dubey et al. NeurIPS 2022, Eq. 2)."""
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        num_classes: int,
        ranks: Sequence[int],
        dropout: float = 0.0,
        use_geometric_mean: bool = True,
        orthogonal: bool = True,
        init_scheme: str = "poly_mean",
        q_factor: float = 1.0,
    ):
        super().__init__()
        self.in_features = math.prod(input_shape)
        self.ranks = list(ranks)
        self.use_geometric_mean = use_geometric_mean
        self.orthogonal = orthogonal
        self.poly_layers = nn.ModuleList()
        self.degrees = []
        total_feat = 0
        for idx, r in enumerate(self.ranks):
            if r > 0:
                deg = idx + 1
                if self.orthogonal:
                    layer = OrthogonalLinear(self.in_features, r)
                else:
                    layer = nn.Linear(self.in_features, r, bias=False)
                    init_factor_(layer.weight, deg, init_scheme, q_factor=q_factor,
                                 m_k=self.in_features * r if init_scheme == "poly_mean" else None)
                self.poly_layers.append(layer)
                self.degrees.append(deg)
                total_feat += r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(total_feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.flatten(1)
        feats = []
        for layer, deg in zip(self.poly_layers, self.degrees):
            xi = geom_scale(xf, deg) if self.use_geometric_mean else xf
            proj = layer(xi)
            feats.append(proj if deg == 1 else proj.pow(deg))
        h = torch.cat(feats, dim=-1)
        return self.classifier(self.dropout(h))


class TTPAM(nn.Module):
    """Tensor-factor TPAM (T-TPAM, Section 3.1.1, Eq. 6)."""
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        num_classes: int,
        ranks: Sequence[int],
        dropout: float = 0.0,
        use_geometric_mean: bool = True,
        init_scheme: str = "poly_mean",
        q_factor: float = 1.0,
    ):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.in_features = math.prod(self.input_shape)
        self.ranks = list(ranks)
        self.use_geometric_mean = use_geometric_mean
        self.factors = nn.ParameterList()
        self.degrees = []
        total_feat = 0
        for idx, r in enumerate(self.ranks):
            if r > 0:
                deg = idx + 1
                u = nn.Parameter(torch.empty(r, *self.input_shape))
                init_factor_(u, deg, init_scheme, q_factor=q_factor, m_k=self.in_features)
                self.factors.append(u)
                self.degrees.append(deg)
                total_feat += r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(total_feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.flatten(1)
        feats = []
        for u, deg in zip(self.factors, self.degrees):
            xi = geom_scale(xf, deg) if self.use_geometric_mean else xf
            proj = F.linear(xi, u.flatten(1))
            feats.append(proj if deg == 1 else proj.pow(deg))
        h = torch.cat(feats, dim=-1)
        return self.classifier(self.dropout(h))


class ModeFactorLayer(nn.Module):
    """Rank-1 CP mode-vector contraction for arbitrary 2D or 3D tensor inputs (Eq. 7-8)."""
    def __init__(self, input_shape: Tuple[int, ...], rank: int, order: int,
                 init_scheme: str = "poly_mean", q_factor: float = 1.0):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.ndim = len(self.input_shape)
        self.rank = rank
        self.weights = nn.ParameterList()
        for dim_size in self.input_shape:
            w = nn.Parameter(torch.empty(dim_size, rank))
            # Scale each mode vector so product of N modes has O(1) variance
            if init_scheme == "poly_mean":
                sigma = q_factor * ((1.0 / float(dim_size)) ** 0.5) * ((1.0 / max(float(rank), 1.0)) ** (0.5 / max(order, 1)))
                with torch.no_grad():
                    w.normal_(0.0, sigma)
            else:
                init_factor_(w, order, init_scheme, q_factor=q_factor, m_k=dim_size)
            self.weights.append(w)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.ndim == 2:
            # Reconstruct rank-R factor tensor (R, I1, I2) once per batch -> single cuBLAS GEMM (10-30x faster)
            if self.input_shape[0] * self.input_shape[1] * self.rank <= 8_000_000:
                U = torch.einsum("ir,jr->rij", self.weights[0], self.weights[1]).reshape(self.rank, -1)
                return F.linear(x.flatten(1), U)
            t = torch.einsum("bij,ir->bjr", x, self.weights[0])
            return torch.einsum("bjr,jr->br", t, self.weights[1])
        elif self.ndim == 3:
            # Reconstruct (R, I1, I2, I3) once per batch -> single cuBLAS GEMM (30x faster on CIFAR-10 / STL-10!)
            U = torch.einsum("ir,jr,kr->rijk", self.weights[0], self.weights[1], self.weights[2]).reshape(self.rank, -1)
            return F.linear(x.flatten(1), U)
        else:
            raise ValueError(f"Unsupported tensor ndim={self.ndim}")


class VTPAM(nn.Module):
    """Vector-decomposed TPAM (V-TPAM, Section 3.1.2, Eq. 8)."""
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        num_classes: int,
        ranks: Sequence[int],
        dropout: float = 0.0,
        use_geometric_mean: bool = True,
        init_scheme: str = "poly_mean",
        q_factor: float = 1.0,
    ):
        super().__init__()
        self.input_shape = tuple(input_shape)
        self.ranks = list(ranks)
        self.use_geometric_mean = use_geometric_mean
        self.layers = nn.ModuleList()
        self.degrees = []
        total_feat = 0
        for idx, r in enumerate(self.ranks):
            if r > 0:
                deg = idx + 1
                self.layers.append(ModeFactorLayer(self.input_shape, r, deg, init_scheme, q_factor))
                self.degrees.append(deg)
                total_feat += r
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(total_feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), *self.input_shape)
        feats = []
        for layer, deg in zip(self.layers, self.degrees):
            xi = geom_scale(x, deg) if self.use_geometric_mean else x
            proj = layer(xi)
            feats.append(proj if deg == 1 else proj.pow(deg))
        h = torch.cat(feats, dim=-1)
        return self.classifier(self.dropout(h))


class PatchBranch(nn.Module):
    """Single-scale PT-TPAM branch: shared factor tensor U over sliding patches."""
    def __init__(
        self,
        input_shape: Tuple[int, ...],  # (H, W) or (C, H, W)
        ranks: Sequence[int],
        patch_size: int,
        stride: int,
        use_geometric_mean: bool = True,
        init_scheme: str = "poly_mean",
        q_factor: float = 1.0,
    ):
        super().__init__()
        if len(input_shape) == 2:
            c_in, h, w = 1, input_shape[0], input_shape[1]
            self.squeeze_c = True
        else:
            c_in, h, w = input_shape
            self.squeeze_c = False
        self.c_in, self.h, self.w = c_in, h, w
        self.patch_size = patch_size
        self.stride = stride
        self.use_geometric_mean = use_geometric_mean

        h_out = (h - patch_size) // stride + 1
        w_out = (w - patch_size) // stride + 1
        self.out_spatial = h_out * w_out

        self.convs = nn.ModuleList()
        self.degrees = []
        self.out_features = 0
        fan_in = c_in * patch_size * patch_size
        for idx, r in enumerate(ranks):
            if r > 0:
                deg = idx + 1
                conv = nn.Conv2d(c_in, r, kernel_size=patch_size, stride=stride, bias=False)
                init_factor_(conv.weight, deg, init_scheme, q_factor=q_factor, m_k=fan_in)
                self.convs.append(conv)
                self.degrees.append(deg)
                self.out_features += r * self.out_spatial

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.squeeze_c and x.ndim == 3:
            x = x.unsqueeze(1)
        feats = []
        for conv, deg in zip(self.convs, self.degrees):
            xi = geom_scale(x, deg) if self.use_geometric_mean else x
            proj = conv(xi)  # (B, R_k, H_out, W_out)
            if deg > 1:
                proj = proj.pow(deg)
            feats.append(proj.flatten(1))
        return torch.cat(feats, dim=-1)


class PTTPAM(nn.Module):
    """Patch-based T-TPAM (PT-TPAM, Section 3.1.3, Fig. 2c)."""
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        num_classes: int,
        ranks: Sequence[int],
        patch_size: int = 8,
        stride: int = 2,
        dropout: float = 0.0,
        use_geometric_mean: bool = True,
        init_scheme: str = "poly_mean",
        q_factor: float = 1.0,
    ):
        super().__init__()
        self.branch = PatchBranch(
            input_shape, ranks, patch_size, stride,
            use_geometric_mean=use_geometric_mean,
            init_scheme=init_scheme,
            q_factor=q_factor,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.branch.out_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.branch(x)
        return self.classifier(self.dropout(h))


class MPTTPAM(nn.Module):
    """Multi-scale PT-TPAM (MPT-TPAM, Section 3.1.4, Fig. 2d): local patches + global T-TPAM."""
    def __init__(
        self,
        input_shape: Tuple[int, ...],
        num_classes: int,
        patch_configs: Sequence[Tuple[int, int, Sequence[int]]],  # list of (patch_size, stride, ranks)
        global_ranks: Optional[Sequence[int]] = None,
        dropout: float = 0.0,
        use_geometric_mean: bool = True,
        init_scheme: str = "poly_mean",
        q_factor: float = 1.0,
    ):
        super().__init__()
        self.branches = nn.ModuleList()
        total_feat = 0
        for psize, stride, pranks in patch_configs:
            b = PatchBranch(
                input_shape, pranks, psize, stride,
                use_geometric_mean=use_geometric_mean,
                init_scheme=init_scheme,
                q_factor=q_factor,
            )
            self.branches.append(b)
            total_feat += b.out_features

        self.use_global = global_ranks is not None and sum(global_ranks) > 0
        if self.use_global:
            h_dim = input_shape[0] if len(input_shape) == 2 else input_shape[1]
            # Global T-TPAM is equivalent to patch_size == H (assuming square images)
            gb = PatchBranch(
                input_shape, global_ranks, h_dim, 1,
                use_geometric_mean=use_geometric_mean,
                init_scheme=init_scheme,
                q_factor=q_factor,
            )
            self.branches.append(gb)
            total_feat += gb.out_features

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(total_feat, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hs = [b(x) for b in self.branches]
        return self.classifier(self.dropout(torch.cat(hs, dim=-1)))


class DNNBaseline(nn.Module):
    """Feedforward MLP black-box baseline (Section 5.1.2)."""
    def __init__(self, input_shape: Tuple[int, ...], num_classes: int,
                 hidden_dims: Sequence[int] = (1024, 512), dropout: float = 0.2):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = math.prod(input_shape)
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.flatten(1))


class NAMBaseline(nn.Module):
    """Vectorized Neural Additive Model (Agarwal et al., NeurIPS 2021).
    Each scalar feature x_i has an independent MLP f_i: R -> R^C implemented via
    blazing-fast batched GEMM (torch.bmm) over D parallel feature subnetworks.
    """
    def __init__(self, input_shape: Tuple[int, ...], num_classes: int,
                 hidden_dims: Sequence[int] = (64, 64, 32), dropout: float = 0.0):
        super().__init__()
        self.d = math.prod(input_shape)
        self.num_classes = num_classes
        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        c_prev = 1
        for h in hidden_dims:
            w = nn.Parameter(torch.empty(self.d, c_prev, h))
            b = nn.Parameter(torch.zeros(self.d, 1, h))
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
            self.weights.append(w)
            self.biases.append(b)
            c_prev = h
        self.out_w = nn.Parameter(torch.empty(self.d, c_prev, num_classes))
        nn.init.kaiming_uniform_(self.out_w, a=math.sqrt(5))
        self.bias = nn.Parameter(torch.zeros(num_classes))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # xf: (B, D) -> (D, B, 1)
        h = x.flatten(1).transpose(0, 1).unsqueeze(-1).contiguous()
        for w, b in zip(self.weights, self.biases):
            h = F.relu(torch.bmm(h, w) + b)
            h = self.dropout(h)
        # (D, B, C) -> sum over D -> (B, C)
        out = torch.bmm(h, self.out_w).sum(dim=0)
        return out + self.bias


class HONAMBaseline(nn.Module):
    """Higher-Order Neural Additive Model (Kim et al., ICDM 2025):
    Univariate NAM + neural higher-order feature interaction branches.
    """
    def __init__(self, input_shape: Tuple[int, ...], num_classes: int,
                 hidden_dims: Sequence[int] = (64, 64, 32),
                 interaction_rank: int = 256,
                 interaction_hidden: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.d = math.prod(input_shape)
        self.nam = NAMBaseline(input_shape, num_classes, hidden_dims=hidden_dims, dropout=dropout)
        # Higher-order feature interaction module: learns multiplicative pairs/triples in latent feature space
        self.proj_a = nn.Linear(self.d, interaction_rank, bias=False)
        self.proj_b = nn.Linear(self.d, interaction_rank, bias=False)
        self.inter_mlp = nn.Sequential(
            nn.Linear(interaction_rank, interaction_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(interaction_hidden, num_classes, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.flatten(1)
        uni = self.nam(x)
        inter = self.inter_mlp(self.proj_a(xf) * self.proj_b(xf))
        return uni + inter
