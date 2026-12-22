import io
import json
import os
import random
import tarfile
import time

import torchvision.models as M


def cache_pretrained_weights():
    print("=== [1/2] Caching 7 torchvision pretrained backbones ===", flush=True)
    specs = [
        ("vgg16", M.vgg16, M.VGG16_Weights.IMAGENET1K_V1),
        ("inception_v3", M.inception_v3, M.Inception_V3_Weights.IMAGENET1K_V1),
        ("convnext_t", M.convnext_tiny, M.ConvNeXt_Tiny_Weights.IMAGENET1K_V1),
        ("convnext_s", M.convnext_small, M.ConvNeXt_Small_Weights.IMAGENET1K_V1),
        ("mobilenet_v2", M.mobilenet_v2, M.MobileNet_V2_Weights.IMAGENET1K_V1),
        ("mobilenet_v3_l", M.mobilenet_v3_large, M.MobileNet_V3_Large_Weights.IMAGENET1K_V1),
        ("mobilenet_v3_s", M.mobilenet_v3_small, M.MobileNet_V3_Small_Weights.IMAGENET1K_V1),
    ]
    for name, fn, w in specs:
        t0 = time.time()
        _ = fn(weights=w)
        print(f"  Cached {name:16s} ({time.time() - t0:.1f}s)", flush=True)


def extract_mini_imagenet(
    synset_json: str = "./src/mini_imagenet_synsets.json",
    imagenet_tar: str = os.environ.get("IMAGENET_TRAIN_TAR", "./data/ILSVRC2012_img_train.tar"),
    out_dir: str = "./data/mini_imagenet",
    per_class: int = 600,
    train_per_class: int = 480,
):
    print("=== [2/2] Extracting canonical 100-class Mini-ImageNet from local ILSVRC2012 ===", flush=True)
    done_flag = os.path.join(out_dir, ".EXTRACTED_OK")
    if os.path.exists(done_flag):
        print("  Mini-ImageNet already extracted!", flush=True)
        return

    meta = json.load(open(synset_json))
    target_synsets = set(meta["all_100"])
    assert len(target_synsets) == 100
    os.makedirs(os.path.join(out_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "test"), exist_ok=True)

    t0 = time.time()
    extracted_classes = 0
    total_tr = 0
    total_te = 0

    with tarfile.open(imagenet_tar, "r:") as outer:
        for member in outer:
            base = os.path.basename(member.name)
            if not base.endswith(".tar"):
                continue
            syn = base[:-4]
            if syn not in target_synsets:
                continue

            fobj = outer.extractfile(member)
            if fobj is None:
                continue
            raw_bytes = fobj.read()
            inner_buf = io.BytesIO(raw_bytes)
            with tarfile.open(fileobj=inner_buf, mode="r:") as inner:
                jpgs = sorted([m for m in inner.getmembers() if m.isfile() and m.name.lower().endswith(".jpeg")],
                              key=lambda m: m.name)
                rng = random.Random(42)
                if len(jpgs) > per_class:
                    selected = rng.sample(jpgs, per_class)
                else:
                    selected = jpgs
                selected = sorted(selected, key=lambda m: m.name)
                rng.shuffle(selected)

                tr_dir = os.path.join(out_dir, "train", syn)
                te_dir = os.path.join(out_dir, "test", syn)
                os.makedirs(tr_dir, exist_ok=True)
                os.makedirs(te_dir, exist_ok=True)

                for idx, jm in enumerate(selected):
                    img_data = inner.extractfile(jm).read()
                    dst_dir = tr_dir if idx < train_per_class else te_dir
                    dst_path = os.path.join(dst_dir, os.path.basename(jm.name))
                    with open(dst_path, "wb") as out_f:
                        out_f.write(img_data)
                    if idx < train_per_class:
                        total_tr += 1
                    else:
                        total_te += 1

            extracted_classes += 1
            if extracted_classes % 10 == 0 or extracted_classes == 100:
                print(f"  Extracted {extracted_classes:3d}/100 synsets (train={total_tr}, test={total_te}, {time.time()-t0:.1f}s)", flush=True)
            if extracted_classes == 100:
                break

    with open(done_flag, "w") as f:
        json.dump({"classes": extracted_classes, "train": total_tr, "test": total_te}, f)
    print(f"=== MINI-IMAGENET READY: {extracted_classes} classes, train={total_tr}, test={total_te} ===", flush=True)


if __name__ == "__main__":
    cache_pretrained_weights()
    extract_mini_imagenet()
