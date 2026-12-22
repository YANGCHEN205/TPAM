import os
from typing import Tuple, List, Optional, Dict

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.models as M
from torchvision import transforms


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_vision_transform(input_size: int):
    return transforms.Compose([
        transforms.Resize((input_size, input_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


class CUB200Dataset(Dataset):
    """Official CUB-200-2011 train/test split with ground-truth bounding boxes."""
    def __init__(self, root: str = "./data/cub200/CUB_200_2011",
                 train: bool = True, input_size: int = 224, return_bbox: bool = False):
        self.root = root
        self.input_size = input_size
        self.return_bbox = return_bbox
        self.tf = get_vision_transform(input_size)

        id_to_path = {}
        with open(os.path.join(root, "images.txt")) as f:
            for line in f:
                idx, rel = line.strip().split()
                id_to_path[int(idx)] = os.path.join(root, "images", rel)

        id_to_label = {}
        with open(os.path.join(root, "image_class_labels.txt")) as f:
            for line in f:
                idx, lbl = line.strip().split()
                id_to_label[int(idx)] = int(lbl) - 1  # 0..199

        id_to_bbox = {}
        with open(os.path.join(root, "bounding_boxes.txt")) as f:
            for line in f:
                parts = line.strip().split()
                id_to_bbox[int(parts[0])] = tuple(float(v) for v in parts[1:5])  # x, y, w, h

        self.samples = []
        with open(os.path.join(root, "train_test_split.txt")) as f:
            for line in f:
                idx_s, is_tr_s = line.strip().split()
                idx = int(idx_s)
                is_tr = (int(is_tr_s) == 1)
                if is_tr == train:
                    self.samples.append((idx, id_to_path[idx], id_to_label[idx], id_to_bbox[idx]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_id, path, label, (bx, by, bw, bh) = self.samples[i]
        img = Image.open(path).convert("RGB")
        orig_w, orig_h = img.size
        x = self.tf(img)
        if self.return_bbox:
            # Normalized bbox [x1, y1, x2, y2] in [0, 1] relative to resized image
            x1 = max(0.0, min(1.0, bx / orig_w))
            y1 = max(0.0, min(1.0, by / orig_h))
            x2 = max(0.0, min(1.0, (bx + bw) / orig_w))
            y2 = max(0.0, min(1.0, (by + bh) / orig_h))
            return x, label, torch.tensor([x1, y1, x2, y2], dtype=torch.float32), path
        return x, label


class MiniImageNetDataset(Dataset):
    """Canonical 100-class Mini-ImageNet (480 train / 120 test per class)."""
    def __init__(self, root: str = "./data/mini_imagenet",
                 train: bool = True, input_size: int = 224, return_path: bool = False):
        self.root = os.path.join(root, "train" if train else "test")
        self.input_size = input_size
        self.return_path = return_path
        self.tf = get_vision_transform(input_size)

        classes = sorted([d for d in os.listdir(self.root) if os.path.isdir(os.path.join(self.root, d))])
        self.class_to_idx = {c: i for i, c in enumerate(classes)}
        self.samples = []
        for c in classes:
            c_dir = os.path.join(self.root, c)
            for fn in sorted(os.listdir(c_dir)):
                if fn.lower().endswith((".jpeg", ".jpg", ".png")):
                    self.samples.append((os.path.join(c_dir, fn), self.class_to_idx[c]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        x = self.tf(img)
        if self.return_path:
            return x, label, path
        return x, label


BACKBONE_SPECS: Dict[str, Tuple[int, Tuple[int, int, int]]] = {
    "vgg16": (224, (512, 7, 7)),
    "inception_v3": (299, (2048, 8, 8)),
    "convnext_t": (224, (768, 7, 7)),
    "convnext_s": (224, (768, 7, 7)),
    "mobilenet_v2": (224, (1280, 7, 7)),
    "mobilenet_v3_l": (224, (960, 7, 7)),
    "mobilenet_v3_s": (224, (576, 7, 7)),
}


class FrozenCNNBackbone(nn.Module):
    """Frozen pretrained CNN exposing the final convolutional feature map A_l (Section 5.2.2)."""
    def __init__(self, name: str):
        super().__init__()
        self.name = name.lower()
        if self.name not in BACKBONE_SPECS:
            raise ValueError(f"Unknown backbone: {name}")
        self.input_size, self.feature_shape = BACKBONE_SPECS[self.name]

        if self.name == "vgg16":
            net = M.vgg16(weights=M.VGG16_Weights.IMAGENET1K_V1)
            self.features = net.features
        elif self.name == "inception_v3":
            net = M.inception_v3(weights=M.Inception_V3_Weights.IMAGENET1K_V1)
            net.aux_logits = False
            net.AuxLogits = None
            # Keep exact pre-AvgPool sequence up to Mixed_7c -> (2048, 8, 8)
            self.inc_layers = nn.ModuleList([
                net.Conv2d_1a_3x3, net.Conv2d_2a_3x3, net.Conv2d_2b_3x3,
                net.maxpool1,
                net.Conv2d_3b_1x1, net.Conv2d_4a_3x3,
                net.maxpool2,
                net.Mixed_5b, net.Mixed_5c, net.Mixed_5d,
                net.Mixed_6a, net.Mixed_6b, net.Mixed_6c, net.Mixed_6d, net.Mixed_6e,
                net.Mixed_7a, net.Mixed_7b, net.Mixed_7c,
            ])
        elif self.name == "convnext_t":
            net = M.convnext_tiny(weights=M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
            self.features = net.features
        elif self.name == "convnext_s":
            net = M.convnext_small(weights=M.ConvNeXt_Small_Weights.IMAGENET1K_V1)
            self.features = net.features
        elif self.name == "mobilenet_v2":
            net = M.mobilenet_v2(weights=M.MobileNet_V2_Weights.IMAGENET1K_V1)
            self.features = net.features
        elif self.name == "mobilenet_v3_l":
            net = M.mobilenet_v3_large(weights=M.MobileNet_V3_Large_Weights.IMAGENET1K_V1)
            self.features = net.features
        elif self.name == "mobilenet_v3_s":
            net = M.mobilenet_v3_small(weights=M.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
            self.features = net.features

        for p in self.parameters():
            p.requires_grad = False
        self.eval()

    def train(self, mode: bool = True):
        # Always keep frozen backbone in eval mode (BN/Dropout frozen!)
        return super().train(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.name == "inception_v3":
            for layer in self.inc_layers:
                x = layer(x)
            return x
        return self.features(x)


class VTPAMHead(nn.Module):
    """Order-2 V-TPAM classification head operating directly on CNN feature maps A_l
    WITHOUT geometric input rescaling (exact Section 4.2.1, Eq. 7-8, Table 10, Eqs. 18-19).
    """
    def __init__(self, feature_shape: Tuple[int, int, int], num_classes: int,
                 ranks: Tuple[int, ...] = (64, 64), dropout: float = 0.1):
        super().__init__()
        self.feature_shape = tuple(feature_shape)
        self.C, self.H, self.W = self.feature_shape
        self.num_classes = num_classes
        self.ranks = tuple(ranks)
        self.degrees = list(range(1, len(self.ranks) + 1))

        self.u_c = nn.ParameterList()
        self.u_h = nn.ParameterList()
        self.u_w = nn.ParameterList()
        total_r = 0
        for deg, r in zip(self.degrees, self.ranks):
            wc = nn.Parameter(torch.empty(self.C, r))
            wh = nn.Parameter(torch.empty(self.H, r))
            ww = nn.Parameter(torch.empty(self.W, r))
            if deg == 1:
                # Start order-1 near spatial average pooling + small spatial perturbation
                nn.init.normal_(wc, 0.0, (1.0 / self.C) ** 0.5)
                nn.init.constant_(wh, 1.0 / self.H)
                nn.init.constant_(ww, 1.0 / self.W)
                with torch.no_grad():
                    wh.add_(torch.randn_like(wh) * (0.05 / self.H))
                    ww.add_(torch.randn_like(ww) * (0.05 / self.W))
            else:
                # Order-2 scaled conservatively so s_k^2 has O(1) variance (no quadratic blow-up)
                nn.init.normal_(wc, 0.0, (0.3 / self.C) ** 0.5)
                nn.init.normal_(wh, 1.0 / self.H, 0.25 / self.H)
                nn.init.normal_(ww, 1.0 / self.W, 0.25 / self.W)
            self.u_c.append(wc)
            self.u_h.append(wh)
            self.u_w.append(ww)
            total_r += r

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(total_r, num_classes)

    def forward_components(self, feat: torch.Tensor) -> Tuple[List[torch.Tensor], torch.Tensor]:
        """Return list of s_k = <U_kr, A_l> per order and logits."""
        s_list = []
        feats = []
        for deg, wc, wh, ww in zip(self.degrees, self.u_c, self.u_h, self.u_w):
            # feat: (B, C, H, W)
            t1 = torch.einsum("bchw,cr->bhwr", feat, wc)
            t2 = torch.einsum("bhwr,hr->bwr", t1, wh)
            s_k = torch.einsum("bwr,wr->br", t2, ww)  # (B, R_k)
            s_list.append(s_k)
            feats.append(s_k if deg == 1 else s_k.pow(deg))
        h = torch.cat(feats, dim=-1)
        logits = self.classifier(self.dropout(h))
        return s_list, logits

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        _, logits = self.forward_components(feat)
        return logits

    def importance_tensor(self, feat: torch.Tensor, target_classes: torch.Tensor) -> torch.Tensor:
        """Exact closed-form TPAM contribution tensor IM^c(A_l) in Eq. (12)/(14):
        IM^c(A_l) = sum_{k,r} lambda_{kr}^c * (U_{kr} * A_l) * <U_{kr}, A_l>^(k-1).
        Returns tensor of shape (B, C, H, W).
        """
        B = feat.size(0)
        s_list, _ = self.forward_components(feat)
        lam_all = self.classifier.weight[target_classes]  # (B, sum_R)
        im = torch.zeros_like(feat)
        offset = 0
        for deg, r, s_k, wc, wh, ww in zip(self.degrees, self.ranks, s_list, self.u_c, self.u_h, self.u_w):
            lam = lam_all[:, offset:offset + r]  # (B, R_k)
            offset += r
            coeff = lam if deg == 1 else lam * s_k.pow(deg - 1)  # (B, R_k)
            # Reconstruct weighted factor tensor sum_r coeff[b, r] * wc[c,r] * wh[h,r] * ww[w,r]
            # Efficient factored contraction: (B, C, R) -> (B, C, H, W)
            # First combine spatial modes (H, W, R) = wh[:, None, :] * ww[None, :, :]
            hw_r = wh.unsqueeze(1) * ww.unsqueeze(0)  # (H, W, R)
            bcr = coeff.unsqueeze(1) * wc.unsqueeze(0)  # (B, C, R)
            u_weighted = torch.einsum("bcr,hwr->bchw", bcr, hw_r)
            im = im + u_weighted * feat
        return im


class FrozenBackboneTPAMClassifier(nn.Module):
    """End-to-end frozen CNN backbone + trained V-TPAM head."""
    def __init__(self, backbone: FrozenCNNBackbone, head: VTPAMHead):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(x)
        return self.head(feat)

    def forward_with_feat(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feat = self.backbone(x)
        logits = self.head(feat)
        return feat, logits
