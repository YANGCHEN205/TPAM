import csv
import datetime
import glob
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from run_stage4_cam_eval import load_classifier
from vision_backbones import CUB200Dataset, MiniImageNetDataset


def main():
    ckpt_dir = "./checkpoints/stage3_heads"
    out_dir = "./results/stage3/raw_predictions"
    os.makedirs(out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    specs = [
        ("cub200", ["vgg16", "inception_v3", "convnext_t", "convnext_s", "mobilenet_v2", "mobilenet_v3_l", "mobilenet_v3_s"]),
        ("mini_imagenet", ["vgg16", "inception_v3", "convnext_t", "convnext_s", "mobilenet_v2", "mobilenet_v3_l"]),
    ]

    for ds_name, bbs in specs:
        for bb_name in bbs:
            t0 = time.time()
            clf, lin_fc, ck = load_classifier(ds_name, bb_name, ckpt_dir, device)
            sz = clf.backbone.input_size
            ds = CUB200Dataset(train=False, input_size=sz, return_bbox=False) if ds_name == "cub200" else MiniImageNetDataset(train=False, input_size=sz, return_path=False)
            loader = DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True)

            csv_p = os.path.join(out_dir, f"{ds_name}_{bb_name}_preds.csv")
            lin_ok = 0
            tpam_ok = 0
            total = 0
            with open(csv_p, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["img_idx", "true_label", "linear_pred", "tpam_pred", "linear_correct", "tpam_correct", "linear_conf", "tpam_conf"])
                with torch.no_grad():
                    for batch in loader:
                        xb, yb = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            feat = clf.backbone(xb)
                        feat_f = feat.float()
                        lin_logits = lin_fc(feat_f.mean(dim=(2, 3)))
                        tpam_logits = clf.head(feat_f)
                        lin_p = F.softmax(lin_logits, dim=1)
                        tpam_p = F.softmax(tpam_logits, dim=1)
                        lin_pred = lin_p.argmax(dim=1)
                        tpam_pred = tpam_p.argmax(dim=1)
                        lin_conf = lin_p.max(dim=1)[0]
                        tpam_conf = tpam_p.max(dim=1)[0]

                        for i in range(xb.size(0)):
                            yt = int(yb[i])
                            lp = int(lin_pred[i])
                            tp = int(tpam_pred[i])
                            lc = int(lp == yt)
                            tc = int(tp == yt)
                            lin_ok += lc
                            tpam_ok += tc
                            w.writerow([total, yt, lp, tp, lc, tc, round(float(lin_conf[i]), 6), round(float(tpam_conf[i]), 6)])
                            total += 1

            ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{ts}] {ds_name:13s} | {bb_name:14s} | Linear={100*lin_ok/total:5.2f}% ({lin_ok}/{total}) | V-TPAM={100*tpam_ok/total:5.2f}% ({tpam_ok}/{total}) ({time.time()-t0:.1f}s) -> {csv_p}", flush=True)
            del clf, lin_fc
            torch.cuda.empty_cache()

    print("=== STAGE 3 RAW PREDICTIONS EXPORT DONE ===", flush=True)


if __name__ == "__main__":
    main()
