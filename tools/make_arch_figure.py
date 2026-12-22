"""Sơ đồ kiến trúc eWaSR-Lite cho bài báo (Fig. 1) → paper/figs/arch.pdf (+ .png 600 dpi để chèn vào Word).

    third_party/.venv-mods/bin/python tools/make_arch_figure.py

Cần matplotlib (venv chính không có; venv của MODS toolkit có). Nội dung theo docs/design.md §3 và
wars/models/ewasr.py: ResNet-18 → PPA (6×8 token, 960 kênh) → feature mixer CCCCDD, chỉ khối 0 có MLP →
SIM×4 (nhánh 1/8 qua enricher DD) → head ở H/4; upsample + argmax trên CPU.
Khổ hình = bề rộng chữ của bản Word EEJ (6,2 in = 15,75 cm) nên cỡ chữ trong hình là cỡ chữ khi in (≥ 6,5 pt);
khung đỏ nét đứt "Ours" đánh dấu phần đề xuất.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, GREY, KEEP, NEW, GONE, CHIP, HOST = "#222222", "#9a9a9a", "#e8eef7", "#f6c64a", "#ffffff", "#f3f3f3", "#fbf3e4"
OURS = "#d62728"  # khung đỏ nét đứt: phần đề xuất trong bài
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})
FS, FS_S = 7.5, 6.8  # cỡ chữ khi in (hình rộng đúng bằng bề rộng chữ của trang)


def box(ax, x, y, w, h, text, fc=KEEP, ec=INK, ls="-", fs=FS, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=ec, lw=0.7, ls=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", linespacing=1.1)


def arrow(ax, x0, y0, x1, y1, color=INK, ls="-"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=0.7, color=color,
                                 linestyle=ls, shrinkA=0, shrinkB=0))


def ours(ax, x0, y0, x1, y1, label_xy=None, ha="left"):
    """Khung đỏ nét đứt quanh phần đề xuất, kèm nhãn "Ours" nếu có toạ độ nhãn."""
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=0.08", fc="none",
                                ec=OURS, lw=1.1, ls=(0, (3, 2))))
    if label_xy:
        ax.text(*label_xy, "Ours", color=OURS, fontsize=FS, fontweight="bold", ha=ha, va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "paper/figs/arch.pdf"))
    args = ap.parse_args()

    # 6,2 in = bề rộng chữ của trang A4 lề 2,54 cm; 21,5 đơn vị ngang → cùng tỉ lệ theo chiều dọc
    fig, ax = plt.subplots(figsize=(6.2, 6.45 * 6.2 / 21.5))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 21.5)
    ax.set_ylim(0, 6.45)
    ax.axis("off")

    # vùng chạy trên Hailo-8L và trên CPU
    ax.add_patch(FancyBboxPatch((1.55, 0.15), 15.75, 6.1, boxstyle="round,pad=0,rounding_size=0.15", fc=CHIP, ec=GREY, lw=0.6))
    ax.text(3.0, 5.98, "Hailo-8L (INT8)", fontsize=FS, color="#555555", va="center", style="italic")
    ax.add_patch(FancyBboxPatch((17.5, 0.15), 3.9, 6.1, boxstyle="round,pad=0,rounding_size=0.15", fc=HOST, ec=GREY, lw=0.6))
    ax.text(17.7, 5.98, "Raspberry Pi 5 CPU", fontsize=FS, color="#555555", va="center", style="italic")

    # đầu vào
    box(ax, 0.05, 2.45, 1.3, 1.5, "RGB\nuint8\n384×\n512", fc="#ffffff", fs=FS_S)
    arrow(ax, 1.35, 3.2, 1.85, 3.2)

    # encoder ResNet-18: 4 mức; chuẩn hoá ImageNet chạy trên chip (đề xuất)
    ys = [4.7, 3.55, 2.4, 1.25]
    names = ["layer1  1/4", "layer2  1/8", "layer3  1/16", "layer4  1/32"]
    box(ax, 1.85, 0.75, 0.55, 4.9, "", fc=NEW)
    ax.text(2.125, 3.2, "ImageNet normalization", rotation=90, ha="center", va="center", fontsize=FS_S)
    ours(ax, 1.72, 0.62, 2.53, 5.78, label_xy=(1.66, 5.98))
    for y, n in zip(ys, names):
        box(ax, 2.6, y - 0.4, 1.9, 0.8, n, fs=FS_S)
    ax.text(3.55, 0.42, "ResNet-18", ha="center", va="center", fontsize=FS, fontweight="bold")
    arrow(ax, 2.4, 3.2, 2.6, 3.2)

    # PPA
    box(ax, 5.0, 1.0, 1.35, 4.5, "pyramid\npooling\n\n6×8\ntokens,\n960 ch", fs=FS_S)
    for y in ys:
        arrow(ax, 4.5, y, 5.0, y if 1.0 < y < 5.5 else 3.2)

    # feature mixer: 6 khối MetaFormer; khối 4–5 dùng cổng D, khối 1–5 bỏ MLP (đề xuất)
    ax.text(10.15, 5.62, "feature mixer (6 MetaFormer blocks)", ha="center", va="center", fontsize=FS, fontweight="bold")
    mix = ["C", "C", "C", "C", "D", "D"]
    x0, bw, gap = 6.85, 1.07, 0.16
    for i, m in enumerate(mix):
        x = x0 + i * (bw + gap)
        box(ax, x, 3.35, bw, 1.6, m, fc=NEW if m == "D" else KEEP, fs=10)
        if i == 0:
            box(ax, x, 1.55, bw, 1.4, "MLP", fs=FS_S)
        else:
            box(ax, x, 1.55, bw, 1.4, "no\nMLP", fc=GONE, ec=GREY, ls=(0, (2, 1.5)), fs=FS_S, color=GREY)
        ax.text(x + bw / 2, 1.22, str(i), ha="center", va="center", fontsize=FS_S, color="#555555")
        if i:
            arrow(ax, x - gap, 4.15, x, 4.15)
    arrow(ax, 6.35, 3.2, 6.85, 4.15)
    xe = x0 + 6 * (bw + gap) - gap  # cuối mixer
    xd = x0 + 4 * (bw + gap)  # đầu khối 4
    ours(ax, xd - 0.08, 3.25, xe + 0.08, 5.05, label_xy=(xe + 0.08, 5.27), ha="right")
    ours(ax, x0 + (bw + gap) - 0.08, 1.45, xe + 0.08, 3.05)

    # SIM ×4 + enricher (D D, đề xuất)
    box(ax, 14.35, 3.3, 1.7, 2.1, "semantic\ninjection\nmodules\n×4", fs=FS_S)
    arrow(ax, xe, 4.15, 14.35, 4.35)
    box(ax, 14.45, 0.75, 1.5, 1.3, "enricher\nD D", fc=NEW, fs=FS_S)
    ours(ax, 14.33, 0.63, 16.07, 2.17, label_xy=(16.13, 1.4))
    # nhánh skip đi vòng dưới feature mixer: 1/8 → enricher, các mức khác → SIM
    ax.plot([4.5, 4.78, 4.78, 15.2], [3.55, 3.55, 0.42, 0.42], color=GREY, lw=0.6)
    arrow(ax, 15.2, 0.42, 15.2, 0.63, color=GREY)
    ax.text(9.6, 0.68, "skip features: 1/8 via enricher; 1/4, 1/16, 1/32 directly", ha="center", va="center",
            fontsize=FS_S, color="#555555")
    arrow(ax, 15.2, 2.17, 15.2, 3.3)

    # head
    box(ax, 16.2, 2.25, 1.0, 2.0, "head\n\nlogits\n3×96\n×128", fs=FS_S)
    arrow(ax, 16.05, 3.6, 16.2, 3.4)

    # CPU: upsample + argmax (đề xuất: ngoài mô hình, trên host) + danh sách vật cản
    arrow(ax, 17.2, 3.25, 17.75, 3.25)
    box(ax, 17.75, 2.5, 1.6, 1.5, "bilinear\nupsample,\narg-max", fc=NEW, fs=FS_S)
    ours(ax, 17.63, 2.38, 19.47, 4.12, label_xy=(18.55, 4.32), ha="center")
    arrow(ax, 19.47, 3.25, 19.75, 3.25)
    box(ax, 19.75, 2.35, 1.55, 1.8, "mask,\nobstacle\nlist,\nbearings", fc="#ffffff", fs=FS_S)

    # chú thích
    lx = 17.75
    items = [("none", OURS, (0, (3, 2)), "Ours (proposed)"), (NEW, INK, "-", "changed vs. eWaSR"),
             (GONE, GREY, (0, (2, 1.5)), "MLP removed")]
    for k, (fc, ec, ls, t) in enumerate(items):
        y = 1.62 - k * 0.6
        ax.add_patch(FancyBboxPatch((lx, y - 0.18), 0.45, 0.36, boxstyle="round,pad=0.01", fc=fc, ec=ec,
                                    lw=1.1 if ec == OURS else 0.6, ls=ls))
        ax.text(lx + 0.62, y, t, fontsize=FS_S, va="center", color=OURS if ec == OURS else INK)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    fig.savefig(out.with_suffix(".png"), dpi=600)
    print(f"→ {out}, {out.with_suffix('.png')}")


if __name__ == "__main__":
    main()
