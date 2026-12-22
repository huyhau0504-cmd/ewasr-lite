"""Chấm phân vùng nước trên bộ dữ liệu chỉ có nhãn nước / không phải nước (Tampere-WaterSeg, Taipalmaa và cs., MLSP 2019).

    python tools/predict.py --onnx exports/e7_ewasr_h_lite_384x512.onnx --images ~/datasets/tampere/images --out preds/tampere/e7
    python tools/eval_water.py --pred-masks preds/tampere/e7/masks --gt-root ~/datasets/tampere/Tampere-WaterSeg

Nhãn: <subset>_mask/<subset>_mask_NNN.png, 255 = nước, 0 = không phải nước (mask dock có nhiễu nén → ngưỡng 128).
Dự đoán: mask mã lớp 0/1/2; chỉ lớp 1 (nước) được tính là nước, vật cản và trời đều là "không phải nước".
- IoU, precision, recall của lớp nước trên mọi pixel; tính theo từng tập con (open, channel, dock) và toàn bộ.
- Báo nước sai (lỗi nguy hiểm): % pixel không phải nước (bờ, cầu, thuyền...) bị dự đoán là nước.
- Sai số mép nước xa: với mỗi cột ảnh, hàng của pixel nước cao nhất (nhãn và dự đoán); RMSE (px, ảnh gốc
  1920×1080) trên các cột có nước trong nhãn. Không dùng dải nước nối với đáy ảnh vì camera đặt trong thuyền,
  thân thuyền chiếm giữa phần dưới ảnh.
- --below-row: chỉ tính IoU/P/R trên các hàng < giá trị này (bỏ phần thân thuyền của chính USV, ~hàng 400).
"""
import argparse
import collections
import json
from pathlib import Path

import cv2
import numpy as np

SUBSETS = ["open", "channel", "dock"]


def water_top(water):
    """Hàng của pixel nước cao nhất theo từng cột (−1 nếu cột không có nước) = đường bờ/chân trời phía xa."""
    return np.where(water.any(0), water.argmax(0), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred-masks", required=True)
    ap.add_argument("--gt-root", default=str(Path.home() / "datasets/tampere/Tampere-WaterSeg"))
    ap.add_argument("--below-row", type=int, help="chỉ chấm pixel ở các hàng nhỏ hơn giá trị này (bỏ thân thuyền)")
    ap.add_argument("--out-json")
    args = ap.parse_args()

    gt_root, pred = Path(args.gt_root).expanduser(), Path(args.pred_masks)
    acc = collections.defaultdict(lambda: np.zeros(4, np.int64))  # tp, fp, fn, tn
    edge = collections.defaultdict(list)
    n = collections.Counter()
    for sub in SUBSETS:
        for g in sorted((gt_root / f"{sub}_mask").glob("*.png")):
            stem = g.stem.replace("_mask_", "_image_")
            p = cv2.imread(str(pred / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)
            if p is None:
                raise SystemExit(f"thiếu dự đoán {stem}.png trong {pred}")
            gw = cv2.imread(str(g), cv2.IMREAD_GRAYSCALE) >= 128
            if p.shape != gw.shape:
                p = cv2.resize(p, gw.shape[::-1], interpolation=cv2.INTER_NEAREST)
            pw = p == 1
            tg, tp = water_top(gw), water_top(pw)
            if args.below_row:
                gw, pw = gw[:args.below_row], pw[:args.below_row]
            c = np.array([(pw & gw).sum(), (pw & ~gw).sum(), (~pw & gw).sum(), (~pw & ~gw).sum()])
            acc[sub] += c
            acc["all"] += c
            ok = tg >= 0
            d = np.where(tp[ok] >= 0, tp[ok] - tg[ok], p.shape[0] - tg[ok]).astype(np.float64)
            edge[sub].append(d)
            edge["all"].append(d)
            n[sub] += 1
            n["all"] += 1

    res = {}
    print(f"{'tập':8s} {'ảnh':>4s} {'IoU':>6s} {'P':>6s} {'R':>6s} {'nước sai %':>10s} {'mép RMSE px':>11s}")
    for k in SUBSETS + ["all"]:
        tp, fp, fn, tn = acc[k]
        e = np.concatenate(edge[k])
        r = {"images": n[k], "iou": tp / (tp + fp + fn), "precision": tp / (tp + fp), "recall": tp / (tp + fn),
             "false_water": fp / (fp + tn), "edge_rmse_px": float(np.sqrt((e ** 2).mean())),
             "edge_mae_px": float(np.abs(e).mean())}
        res[k] = {a: (round(100 * float(b), 2) if a in ("iou", "precision", "recall", "false_water") else
                      (round(b, 1) if isinstance(b, float) else b)) for a, b in r.items()}
        x = res[k]
        print(f"{k:8s} {x['images']:4d} {x['iou']:6.2f} {x['precision']:6.2f} {x['recall']:6.2f} "
              f"{x['false_water']:10.2f} {x['edge_rmse_px']:11.1f}")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
