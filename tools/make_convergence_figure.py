"""Hình D: đồ thị hội tụ của eWaSR (E1) và eWaSR-Lite (E7, ours) khi huấn luyện trên MaSTr1325. Không chạy lại gì.

  (a) focal loss theo epoch: huấn luyện (nét liền) và kiểm định (nét đứt)
  (b) mIoU kiểm định theo epoch, chấm tròn và số (2 chữ số thập phân) ở epoch có mIoU tốt nhất

    python tools/make_convergence_figure.py                       # tự tìm runs/<run>/metrics.csv
    python tools/make_convergence_figure.py --e1 <metrics.csv> --e7 <metrics.csv>
    python tools/make_convergence_figure.py --seeds               # thêm dải min–max của 3 lần chạy (run 0, 1, 2)

Nguồn: metrics.csv do tools/train.py ghi mỗi epoch (epoch, loss, focal, sep, lr, time_min, val_loss, iou_*, miou).
Không có metrics.csv thì đọc các dòng "epoch=... loss=..." trong train.log. Truyền nhiều file cho một run (các phiên
Kaggle chạy tiếp) thì ghép theo epoch, epoch trùng lấy dòng sau. Tìm tự động ở runs/<run>/ trong repo và
~/Downloads/**/runs/<run>/ (output Kaggle đã tải về; lấy file có nhiều epoch nhất).
Training loss ghi trong metrics.csv gồm focal + λ·separation; val_loss chỉ có focal, nên hình dùng cột focal cho cả
hai để so được với nhau (λ = 0.01, phần separation rất nhỏ).
Đầu ra: paper/figs/fig_convergence.{png,tif,pdf} (rộng 6.3 in, 600 dpi) và paper/figs/convergence_summary.json.
Màu như tools/make_plots.py: xanh = E1, cam = E7 (2 ô đầu của bảng màu đã kiểm định).
"""
import argparse
import csv
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, MUTED, GRID = "#222222", "#555555", "#e6e6e3"
MODELS = [  # (khóa, tên run, nhãn, màu)
    ("e1", "e1_ewasr", "eWaSR (E1)", BLUE),
    ("e7", "e7_ewasr_h_lite", "eWaSR-Lite (E7, ours)", ORANGE),
]
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5,
                     "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


# ---------------------------------------------------------------- đọc log
def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def read_csv(p):
    return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(open(p))]


def read_train_log(p):
    rows = []
    for line in open(p, errors="ignore"):
        if not line.startswith("epoch="):
            continue
        rows.append({k: num(v) for k, v in re.findall(r"(\w+)=(\S+)", line)})
    return rows


def load_run(paths):
    """Ghép các file của một run theo epoch → danh sách dòng đã sắp xếp."""
    by_epoch = {}
    for p in paths:
        p = Path(p).expanduser()
        rows = read_csv(p) if p.suffix == ".csv" else read_train_log(p)
        for r in rows:
            if r.get("epoch") is not None:
                by_epoch[int(r["epoch"])] = r
    return [by_epoch[e] for e in sorted(by_epoch)]


def find_run(name):
    cands = [ROOT / "runs" / name / "metrics.csv", ROOT / "runs" / name / "train.log"]
    dl = Path.home() / "Downloads"
    if dl.exists():
        cands += list(dl.glob(f"**/runs/{name}/metrics.csv")) + list(dl.glob(f"**/runs/{name}/train.log"))
    best, best_n = None, 0
    for c in cands:
        if c.exists():
            n = len(load_run([c]))
            if n > best_n:
                best, best_n = c, n
    return best


def series(rows, key, scale=1.0):
    xs, ys = [], []
    for r in rows:
        if r.get(key) is not None:
            xs.append(int(r["epoch"]) + 1)
            ys.append(r[key] * scale)
    return xs, ys


def summarize(rows):
    ev = [r for r in rows if r.get("miou") is not None]
    if not ev:
        return {"epochs": len(rows)}
    b = max(ev, key=lambda r: r["miou"])
    v = min(ev, key=lambda r: r["val_loss"])
    last = ev[-1]
    return {"epochs": len(rows), "best_miou_pct": round(100 * b["miou"], 2), "best_miou_epoch": int(b["epoch"]) + 1,
            "min_val_loss": round(v["val_loss"], 5), "min_val_loss_epoch": int(v["epoch"]) + 1,
            "last_val_loss": round(last["val_loss"], 5), "last_miou_pct": round(100 * last["miou"], 2),
            "last_train_focal": round(rows[-1].get("focal") or rows[-1]["loss"], 5),
            "train_hours": round((rows[-1].get("time_min") or 0) / 60, 2),
            "iou_obstacle_water_sky_at_best": [round(100 * (b.get(f"iou_{c}") or 0), 2)
                                               for c in ("obstacle", "water", "sky")]}


# ---------------------------------------------------------------- vẽ
def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=2.5)


def band(ax, runs, key, scale, color):
    """Dải min–max giữa các lần chạy (chỉ ở các epoch mọi run đều có)."""
    data = [dict(zip(*series(r, key, scale))) for r in runs]
    common = sorted(set.intersection(*(set(d) for d in data)))
    if common:
        ax.fill_between(common, [min(d[e] for d in data) for e in common], [max(d[e] for d in data) for e in common],
                        color=color, alpha=0.15, lw=0, zorder=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--e1", nargs="+", help="metrics.csv / train.log của E1 (nhiều file = các phiên chạy tiếp)")
    ap.add_argument("--e7", nargs="+", help="metrics.csv / train.log của E7")
    ap.add_argument("--seeds", action="store_true", help="thêm dải min–max của run 0, 1, 2 (<run>_s1, <run>_s2)")
    ap.add_argument("--log-loss", action="store_true", help="trục loss theo thang log")
    ap.add_argument("--out", default=str(ROOT / "paper/figs/fig_convergence"))
    a = ap.parse_args()

    runs, summary = {}, {}
    for key, name, label, _ in MODELS:
        paths = getattr(a, key) or ([find_run(name)] if find_run(name) else None)
        if not paths:
            raise SystemExit(f"không tìm thấy metrics.csv/train.log của {name}; truyền --{key} <đường dẫn>")
        rows = load_run(paths)
        runs[key] = [rows]
        summary[name] = {"files": [str(p) for p in paths], **summarize(rows)}
        print(f"{label}: {', '.join(str(p) for p in paths)} → {summary[name]}")
        if a.seeds:
            for s in ("s1", "s2"):
                p = find_run(f"{name}_{s}")
                if p:
                    r = load_run([p])
                    runs[key].append(r)
                    summary[f"{name}_{s}"] = {"files": [str(p)], **summarize(r)}
                    print(f"  {name}_{s}: {p} → {summary[f'{name}_{s}']}")
                else:
                    print(f"  cảnh báo: không thấy {name}_{s}, dải chỉ gồm các run tìm được")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.35))
    for key, name, label, color in MODELS:
        main_rows = runs[key][0]
        loss_key = "focal" if any(r.get("focal") is not None for r in main_rows) else "loss"
        if len(runs[key]) > 1:
            band(ax1, runs[key], loss_key, 1, color)
            band(ax2, runs[key], "miou", 100, color)
        ax1.plot(*series(main_rows, loss_key), color=color, lw=1.4, solid_capstyle="round", zorder=3)
        ax1.plot(*series(main_rows, "val_loss"), color=color, lw=1.4, ls=(0, (4, 2)), dash_capstyle="round", zorder=3)
        xs, ys = series(main_rows, "miou", 100)
        ax2.plot(xs, ys, color=color, lw=1.4, solid_capstyle="round", zorder=3)
        if ys:
            i = max(range(len(ys)), key=ys.__getitem__)
            ax2.plot(xs[i], ys[i], "o", ms=5, color=color, mec="white", mew=0.8, zorder=4)
            left = key == MODELS[0][0]  # hai nhãn tách sang hai phía để không đè nhau khi hai điểm gần nhau
            ax2.annotate(f"{ys[i]:.2f}", (xs[i], ys[i]), xytext=(-4 if left else 4, 6), textcoords="offset points",
                         ha="right" if left else "left", va="bottom", fontsize=7.5, color=INK,
                         annotation_clip=False)
    for ax in (ax1, ax2):
        style(ax)
        ax.set_xlabel("Epoch")
        ax.set_xlim(left=0)
    if a.log_loss:  # vạch chia 0.002, 0.005, 0.01, ... ghi số thập phân, không ghi vạch phụ
        from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
        ax1.set_yscale("log")
        ax1.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax1.yaxis.set_minor_formatter(NullFormatter())
    ax1.set_ylabel("Focal loss")
    ax2.set_ylabel("Validation mIoU (%)")
    ax1.set_title("(a)", loc="left", fontsize=8.5, color=INK)
    ax2.set_title("(b)", loc="left", fontsize=8.5, color=INK)
    handles = [Line2D([], [], color=c, lw=1.4, label=l) for _, _, l, c in MODELS] + [
        Line2D([], [], color=MUTED, lw=1.4, label="training"),
        Line2D([], [], color=MUTED, lw=1.4, ls=(0, (4, 2)), label="validation")]
    if a.seeds:
        handles.append(plt.Rectangle((0, 0), 1, 1, color=MUTED, alpha=0.25, lw=0, label="range of 3 runs"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), fontsize=7.5, bbox_to_anchor=(0.5, 1.06),
               handlelength=2.2, columnspacing=1.2)
    fig.tight_layout(w_pad=2.0)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    from PIL import Image
    im = Image.open(out.with_suffix(".png")).convert("RGB")
    im.save(out.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600))
    (out.parent / "convergence_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(f"→ {out.with_suffix('.png')} ({im.width / 600:.2f} × {im.height / 600:.2f} in), .tif, .pdf, "
          f"{out.parent / 'convergence_summary.json'}")


if __name__ == "__main__":
    main()
