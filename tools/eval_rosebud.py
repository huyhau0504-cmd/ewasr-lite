"""Chấm mask dự đoán trên ROSEBUD (Lambert và cs., Sensors 2022; 549 ảnh sông ở Indiana, Mỹ) — cùng quy ước với
tools/eval_lars.py.

    python tools/predict.py --onnx exports/e7_ewasr_h_lite_384x512.onnx --images ~/datasets/rosebud/hd/HD/images --out preds/rosebud/e7
    python tools/eval_rosebud.py --pred-masks preds/rosebud/e7/masks

Nhãn uint8_fluvial_masks (7 lớp, có nhiễu nén → gán về mã gần nhất, lệch > 6 thì bỏ qua): nước 255 → nước,
trời 128 → trời, còn lại (bờ 26, cầu 51, thuyền/xe/người 76, cây 102, rác 153) → vật cản.
- IoU theo lớp (vật cản / nước / trời) và mIoU.
- Recall vật cản động: mỗi vùng liền thuộc lớp thuyền/xe/người hoặc rác, diện tích ≥ --min-area và chạm mặt nước
  (bỏ xe/người trên bờ) và không chạm đáy ảnh (bỏ phao của chính thuyền mang camera ở tập Wabash), được tìm thấy khi ≥ --coverage-thr pixel của nó bị dự đoán là vật cản.
- Báo động sai: % pixel nước bị dự đoán là vật cản; số vùng vật cản dự đoán (≥ --min-area) nằm trọn trên mặt nước,
  không chạm vật cản nhãn nào, trung bình mỗi ảnh.
- Báo nước sai (nguy hiểm): % pixel không phải nước bị dự đoán là nước.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

CODES = np.array([255, 26, 51, 76, 102, 128, 153])  # nước, bờ, cầu, thuyền/xe/người, cây, trời, rác
TO3 = np.array([1, 0, 0, 0, 0, 2, 0], np.uint8)
NAMES = {0: "vật cản", 1: "nước", 2: "trời"}


def read_gt(path):
    """→ (mã 3 lớp với 255 = bỏ qua, chỉ số lớp ROSEBUD 0..6)."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.int16)
    d = np.abs(g[..., None] - CODES)
    k = d.argmin(-1)
    sem = TO3[k]
    sem[d.min(-1) > 6] = 255
    return sem, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-masks", required=True, help="thư mục image_NNN.png mã lớp 0/1/2")
    ap.add_argument("--root", default=str(Path.home() / "datasets/rosebud/hd/HD"))
    ap.add_argument("--coverage-thr", type=float, default=0.5)
    ap.add_argument("--min-area", type=int, default=100, help="px trên ảnh 1920×1440")
    ap.add_argument("--out-json")
    args = ap.parse_args()

    root = Path(args.root).expanduser()
    conf = np.zeros((3, 3), np.int64)
    found = total = fp_regions = water_px = water_to_obst = nonwater_px = nonwater_to_water = n_img = 0
    near = np.ones((31, 31), np.uint8)
    for g in sorted((root / "uint8_fluvial_masks").glob("*.png")):
        stem = "image_" + g.stem.split("_")[-1]
        pred = cv2.imread(str(Path(args.pred_masks) / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
        if pred is None:
            raise SystemExit(f"thiếu mask dự đoán {stem}.png")
        sem, k = read_gt(g)
        if pred.shape != sem.shape:
            pred = cv2.resize(pred, (sem.shape[1], sem.shape[0]), interpolation=cv2.INTER_NEAREST)
        n_img += 1
        valid = sem != 255
        conf += np.bincount(sem[valid].astype(np.int64) * 3 + pred[valid], minlength=9).reshape(3, 3)
        obst, water = pred == 0, sem == 1
        # vật cản động trên mặt nước
        water_near = cv2.dilate(water.astype(np.uint8), near).astype(bool)
        dyn = np.isin(k, [3, 6]).astype(np.uint8)
        n, lab, st, _ = cv2.connectedComponentsWithStats(dyn, connectivity=8)
        cov = np.bincount(lab[obst], minlength=n) / np.maximum(st[:, 4], 1)
        touch = np.bincount(lab[water_near], minlength=n) > 0
        own = st[:, 1] + st[:, 3] >= sem.shape[0] - 2  # chạm đáy ảnh: thân/phao của chính USV
        keep = (st[:, 4] >= args.min_area) & touch & ~own
        keep[0] = False
        total += int(keep.sum())
        found += int((keep & (cov >= args.coverage_thr)).sum())
        # báo động sai
        water_px += water.sum()
        water_to_obst += (obst & water).sum()
        nonwater = valid & ~water
        nonwater_px += nonwater.sum()
        nonwater_to_water += (nonwater & (pred == 1)).sum()
        gt_obst = cv2.dilate((sem == 0).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        n, lab, st, _ = cv2.connectedComponentsWithStats((obst & (sem != 2)).astype(np.uint8), connectivity=8)
        hit = np.bincount(lab[gt_obst], minlength=n) > 0
        wfrac = np.bincount(lab[water], minlength=n) / np.maximum(st[:, 4], 1)
        bad = (st[:, 4] >= args.min_area) & ~hit & (wfrac > 0.9)
        bad[0] = False
        fp_regions += int(bad.sum())
    iou = {NAMES[c]: float(conf[c, c] / max(conf[c].sum() + conf[:, c].sum() - conf[c, c], 1)) for c in range(3)}
    res = {"images": n_img, "iou": iou, "miou": float(np.mean(list(iou.values()))),
           "obstacles": f"{found}/{total}", "recall_obstacles": found / max(total, 1),
           "water_to_obstacle_pct": float(100 * water_to_obst / max(water_px, 1)),
           "nonwater_to_water_pct": float(100 * nonwater_to_water / max(nonwater_px, 1)),
           "fp_regions_per_image": fp_regions / max(n_img, 1)}
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
