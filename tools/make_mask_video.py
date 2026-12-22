"""Video trình chiếu so sánh mask của nhiều mô hình trên một thư mục ảnh (Tampere-WaterSeg, ROSEBUD, LaRS test...).

    python tools/make_mask_video.py --images ~/datasets/rosebud/hd/HD/images \
        --masks "eWaSR-Lite (MaSTr1325)=preds/rosebud/e7_ewasr_h_lite_fp32/masks" \
                "eWaSR-Lite (LaRS)=preds/rosebud/e7_ewasr_h_lite_lars_fp32/masks" \
        --title "ROSEBUD (song, Indiana)" --every 3 --out results/demo/rosebud_e7.mp4

Ô đầu là ảnh gốc, mỗi ô sau là mask mã lớp 0/1/2 phủ lên ảnh (vật cản vàng, nước xanh, trời tím). Mỗi ảnh giữ
--hold khung video. Chỉ đọc mask đã có, không chạy mô hình.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wars.postprocess import VIS_COLORS  # noqa: E402


def overlay(img, cls, alpha=0.45):
    cls = cv2.resize(cls, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = img.copy()
    for c in range(3):
        m = cls == c
        out[m] = (img[m] * (1 - alpha) + VIS_COLORS[c][::-1] * alpha).astype(np.uint8)
    return out


def banner(img, text, sub=""):
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 40 if not sub else 62), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(out, sub, (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--masks", nargs="+", required=True, help="'Tên=thư mục mask'")
    ap.add_argument("--title", default="")
    ap.add_argument("--every", type=int, default=1, help="lấy 1 ảnh mỗi N ảnh")
    ap.add_argument("--max-images", type=int, default=150)
    ap.add_argument("--hold", type=int, default=12)
    ap.add_argument("--fps", type=float, default=10)
    ap.add_argument("--tile", type=int, nargs=2, default=[640, 480], help="W H mỗi ô")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    models = [s.split("=", 1) for s in args.masks]
    imgs = sorted(p for p in Path(args.images).expanduser().iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    imgs = [p for p in imgs[::args.every] if all((Path(d) / f"{p.stem}.png").exists() for _, d in models)]
    imgs = imgs[:args.max_images]
    W, H = args.tile
    n = 1 + len(models)
    rows = -(-n // args.cols)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.cols * W, rows * H))
    for k, p in enumerate(imgs):
        img = cv2.resize(cv2.imread(str(p)), (W, H), interpolation=cv2.INTER_AREA)
        tiles = [banner(img, args.title or "Anh goc", f"{p.name}  ({k + 1}/{len(imgs)})")]
        for name, d in models:
            m = cv2.imread(str(Path(d) / f"{p.stem}.png"), cv2.IMREAD_GRAYSCALE)
            tiles.append(banner(overlay(img, m), name))
        tiles += [np.zeros_like(img)] * (rows * args.cols - n)
        grid = np.vstack([np.hstack(tiles[r * args.cols:(r + 1) * args.cols]) for r in range(rows)])
        for _ in range(args.hold):
            vw.write(grid)
    vw.release()
    print(f"{len(imgs)} ảnh → {out}")


if __name__ == "__main__":
    main()
