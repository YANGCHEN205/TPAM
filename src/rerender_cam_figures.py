import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vision_backbones import CUB200Dataset, MiniImageNetDataset, IMAGENET_MEAN, IMAGENET_STD

# IJCV Springer publication typography: crisp bold black serif (STIXGeneral = Times-compatible)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif", "Times New Roman"],
    "font.weight": "bold",
    "axes.titleweight": "bold",
    "axes.labelweight": "bold",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def denorm_image(x_chw) -> np.ndarray:
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)[:, None, None]
    std = np.array(IMAGENET_STD, dtype=np.float32)[:, None, None]
    img = x_chw.cpu().numpy() * std + mean
    return np.clip(img.transpose(1, 2, 0), 0.0, 1.0)


def overlay_heatmap(img_hwc: np.ndarray, sal_hw: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    cmap = plt.get_cmap("jet")
    hm = cmap(np.clip(sal_hw, 0.0, 1.0))[:, :, :3]
    out = (1.0 - alpha) * img_hwc + alpha * hm
    return np.clip(out, 0.0, 1.0)


def center_crop_vertical(arr: np.ndarray, keep_ratio: float = 0.78) -> np.ndarray:
    """Gentle symmetric vertical crop so each tile matches IJCV's compact landscape ratio without distortion."""
    h = arr.shape[0]
    new_h = int(round(h * keep_ratio))
    top = (h - new_h) // 2
    return arr[top:top + new_h]


def style_clean_ax(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def main():
    fig_dir = "./figures"
    npy_dir = os.path.join(fig_dir, "saliency_npy")

    ds_cub_299 = CUB200Dataset(train=False, input_size=299, return_bbox=True)
    ds_mini_299 = MiniImageNetDataset(train=False, input_size=299, return_path=True)
    ds_cub_224 = CUB200Dataset(train=False, input_size=224, return_bbox=True)

    # =========================================================================
    # 1. Fig. 10 (cam_all_methods.pdf/.png): 4 rows x 9 cols, exact original column order
    #    Matches original Fig. 10 proportions (~3.0:1 ultra-compact landscape ribbon),
    #    bold black larger serif column headers, hairline whitespace gaps.
    # =========================================================================
    fig10_imgs = [
        denorm_image(ds_mini_299[3240][0]),  # Lion
        denorm_image(ds_mini_299[6240][0]),  # Electric Guitar
        denorm_image(ds_cub_299[20][0]),     # Albatross
        denorm_image(ds_cub_299[1200][0]),   # Frigatebird
    ]
    # Exact left-to-right order matching IJCV Page 19 Fig. 10 caption:
    fig10_cols = [
        ("CAM", "CAM"),
        ("Grad-CAM", "GradCAM"),
        ("Grad-CAM++", "GradCAM++"),
        ("SGrad-CAM++", "SGradCAM++"),
        ("XGrad-CAM", "XGradCAM"),
        ("Layer-CAM", "LayerCAM"),
        ("Score-CAM", "ScoreCAM"),
        ("P-CAM", "P-CAM"),
        ("PI-CAM", "PI-CAM"),
    ]

    fig, axes = plt.subplots(4, 9, figsize=(18.0, 6.2))
    fig.subplots_adjust(left=0.004, right=0.996, bottom=0.008, top=0.925, wspace=0.015, hspace=0.020)
    for r_idx, img_rgb in enumerate(fig10_imgs):
        img_c = center_crop_vertical(img_rgb, keep_ratio=0.76)
        for c_idx, (m_key, col_title) in enumerate(fig10_cols):
            sal = np.load(os.path.join(npy_dir, f"fig10_row{r_idx}_{m_key.replace(' ', '_')}.npy"))
            sal_c = center_crop_vertical(sal, keep_ratio=0.76)
            ov = overlay_heatmap(img_c, sal_c, alpha=0.5)
            ax = axes[r_idx, c_idx]
            ax.imshow(ov)
            style_clean_ax(ax)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=17, fontweight="bold", color="black", pad=6)

    plt.savefig(os.path.join(fig_dir, "cam_all_methods.pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.savefig(os.path.join(fig_dir, "cam_all_methods.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved Fig. 10 -> cam_all_methods.pdf/.png")

    # =========================================================================
    # 2. Fig. 11 (cam_diff_cnn.pdf/.png): 3 backbones x 4 CAMs
    #    Matches original Fig. 11 single-column compact proportions (~1.42:1),
    #    ZERO black borders, hairline gaps, bold black larger serif headers & row labels.
    # =========================================================================
    fig11_specs = [
        ("Inception-V3", "inception_v3", denorm_image(ds_cub_299[20][0])),
        ("MobileNetV3-Small", "mobilenet_v3_s", denorm_image(ds_cub_224[20][0])),
        ("ConvNeXt-Small", "convnext_s", denorm_image(ds_cub_224[20][0])),
    ]
    fig11_cols = [
        ("CAM", "CAM"),
        ("Layer-CAM", "LayerCAM"),
        ("P-CAM", "P-CAM"),
        ("PI-CAM", "PI-CAM"),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(8.6, 5.8))
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.010, top=0.925, wspace=0.018, hspace=0.025)
    for r_idx, (row_label, bb_name, img_rgb) in enumerate(fig11_specs):
        img_c = center_crop_vertical(img_rgb, keep_ratio=0.86)
        for c_idx, (m_key, col_title) in enumerate(fig11_cols):
            sal = np.load(os.path.join(npy_dir, f"fig11_{bb_name}_{m_key.replace(' ', '_')}.npy"))
            sal_c = center_crop_vertical(sal, keep_ratio=0.86)
            ov = overlay_heatmap(img_c, sal_c, alpha=0.5)
            ax = axes[r_idx, c_idx]
            ax.imshow(ov)
            style_clean_ax(ax)
            if r_idx == 0:
                ax.set_title(col_title, fontsize=16, fontweight="bold", color="black", pad=6)
            if c_idx == 0:
                ax.set_ylabel(row_label, fontsize=14, fontweight="bold", color="black", labelpad=5)

    plt.savefig(os.path.join(fig_dir, "cam_diff_cnn.pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.savefig(os.path.join(fig_dir, "cam_diff_cnn.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved Fig. 11 -> cam_diff_cnn.pdf/.png")

    # =========================================================================
    # 3. Table 7 Companion Figure (cam_pixel_attr_vgg16.pdf/.png): 3 rows x 5 cols
    #    Same bold black serif publication style & ultra-compact hairline grid!
    # =========================================================================
    t7_indices = [20, 1200, 2500]
    t7_methods = ["FullGrad", "Adapted LRP", "P-CAM", "PI-CAM"]

    fig, axes = plt.subplots(3, 5, figsize=(10.5, 5.8))
    fig.subplots_adjust(left=0.006, right=0.994, bottom=0.010, top=0.925, wspace=0.018, hspace=0.024)
    for r_idx, ds_i in enumerate(t7_indices):
        img_rgb = center_crop_vertical(denorm_image(ds_cub_224[ds_i][0]), keep_ratio=0.88)
        ax0 = axes[r_idx, 0]
        ax0.imshow(img_rgb)
        style_clean_ax(ax0)
        if r_idx == 0:
            ax0.set_title("Original", fontsize=16, fontweight="bold", color="black", pad=6)
        for c_idx, m_key in enumerate(t7_methods):
            sal = np.load(os.path.join(npy_dir, f"fig_t7_row{r_idx}_{m_key.replace(' ', '_')}.npy"))
            sal_c = center_crop_vertical(sal, keep_ratio=0.88)
            ov = overlay_heatmap(img_rgb, sal_c, alpha=0.5)
            ax = axes[r_idx, c_idx + 1]
            ax.imshow(ov)
            style_clean_ax(ax)
            if r_idx == 0:
                ax.set_title(m_key, fontsize=16, fontweight="bold", color="black", pad=6)

    plt.savefig(os.path.join(fig_dir, "cam_pixel_attr_vgg16.pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.savefig(os.path.join(fig_dir, "cam_pixel_attr_vgg16.png"), dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("Saved Table 7 Companion -> cam_pixel_attr_vgg16.pdf/.png")


if __name__ == "__main__":
    main()
