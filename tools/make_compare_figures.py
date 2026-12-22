"""Ba hình định tính BỔ SUNG cho bài báo (giữ nguyên Fig. 4 và Fig. 5). Chỉ đọc mask/khung có sẵn, không chạy mô hình.

  A  fig_mods_scenes : eWaSR-Lite (ours) INT8 trên Hailo-8L ở nhiều cảnh MODS khác nhau.
                       Cột = cảnh; hàng = ảnh + nhãn | eWaSR-Lite (ours). Thêm hàng OWLv2 bằng --owlv2-boxes.
  C  fig_lars_river  : cảnh sông LaRS val, FP32. Cột = ảnh | nhãn | E7 (ours) huấn luyện MaSTr1325 |
                       E7 (ours) huấn luyện LaRS | E1 huấn luyện LaRS.
  R  fig_compare_ref : so với mô hình tham khảo. Hàng = khung MODS (INT8, cùng hiệu chỉnh c64noeq) + ảnh LaRS val
                       (FP32, huấn luyện MaSTr1325). Cột = nhãn | eWaSR công bố | E1 | E2 | E6 | E7 (ours).

    python tools/make_compare_figures.py --list                     # gợi ý khung cho từng hình, kèm số liệu
    python tools/make_compare_figures.py --figure A C R \
        --a-frames 3/00010L 27/00230L 51/00110L 77/00400L --c-frames <ảnh LaRS> ... \
        --r-mods-frames 11/00150L 59/00320L --r-lars-frames <ảnh LaRS> <ảnh LaRS>

Khung MODS viết <id sequence>/<tên khung>, id theo thứ tự mods.json (1..94, như toolkit). Không truyền khung thì
dùng khung gợi ý. Thiếu mask nào thì ô đó để xám và in cảnh báo, không dừng.
Đầu ra (rộng 6.3 in, 600 dpi): paper/figs/fig_mods_scenes.{png,tif}, fig_lars_river.{png,tif},
fig_compare_ref.{png,tif} và compare_frames.json (khung đã dùng + số liệu từng khung để viết chú thích).
Màu: vật cản vàng, nước xanh, trời tím (VIS_COLORS) phủ 45%; nhãn MODS: khung vật cản đỏ, mép nước xanh lá.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wars.postprocess import MODS_COLORS, VIS_COLORS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
try:  # mask thiếu đã có cảnh báo riêng, tắt cảnh báo imread của OpenCV
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except AttributeError:
    pass

A_RUN = "e7_ewasr_h_lite_c64noeqmax_int8"
C_RUNS = [  # preds/lars/<run>/masks
    ("e7_ewasr_h_lite_fp32", "eWaSR-Lite (ours)\nMaSTr1325"),
    ("e7_ewasr_h_lite_lars_fp32", "eWaSR-Lite (ours)\nLaRS"),
    ("e1_ewasr_lars_fp32", "eWaSR (E1)\nLaRS"),
]
R_TITLES = ["eWaSR\n(published)", "eWaSR\n(E1)", "E2\n(D mixer)", "E6\n(no MLPs)", "eWaSR-Lite\n(E7, ours)"]
R_MODS_RUNS = ["ewasr_official_c64noeqmax_int8", "e1_ewasr_c64noeqmax_int8", "e2_ewasr_h_c64noeqmax_int8",
               "e6_ewasr_lite_c64noeqmax_int8", "e7_ewasr_h_lite_c64noeqmax_int8"]
R_LARS_RUNS = ["ewasr_official_fp32", "e1_ewasr_fp32", "e2_ewasr_h_fp32", "e6_ewasr_lite_fp32", "e7_ewasr_h_lite_fp32"]
GRAY = 200


# ---------------------------------------------------------------- đọc dữ liệu
class Mods:
    def __init__(self, root):
        self.root = root
        seqs = json.loads((root / "mods.json").read_text())["dataset"]["sequences"]
        self.seqs = {i + 1: s for i, s in enumerate(seqs)}

    def seq(self, sid):
        return self.seqs[int(sid)]["path"].strip("/").split("/")[0]

    def image(self, sid, frame):
        p = self.root / "sequences" / self.seq(sid) / "frames" / f"{frame}.jpg"
        img = cv2.imread(str(p))
        if img is None:
            sys.exit(f"không đọc được {p}")
        return img[:, :, ::-1].copy()

    def gt(self, sid, frame):
        """Khung vật cản và mép nước từ mods.json, theo pixel ảnh gốc; None nếu không đọc được."""
        for f in self.seqs[int(sid)].get("frames", []):
            if Path(str(f.get("image_file_name", f.get("image", "")))).stem != frame:
                continue
            boxes = [[b[0], b[1], b[0] + b[2], b[1] + b[3]]
                     for b in (o.get("bbox") for o in f.get("obstacles", [])) if b and len(b) == 4]
            edges = [np.stack([w["x_axis"], w["y_axis"]], 1).astype(np.int32)
                     for w in f.get("water_edges", []) if w.get("x_axis") and w.get("y_axis")]
            return boxes, edges
        return None

    def mask(self, run, sid, frame):
        bgr = cv2.imread(str(ROOT / "preds/mods" / run / self.seq(sid) / f"{frame}.png"))
        if bgr is None:
            return None
        rgb = bgr[:, :, ::-1]
        cls = np.full(rgb.shape[:2], 255, np.uint8)
        for c, col in enumerate(MODS_COLORS):
            cls[(rgb == col).all(-1)] = c
        return cls


class Lars:
    def __init__(self, root):
        self.root = root / "val"

    def image(self, stem):
        img = cv2.imread(str(self.root / "images" / f"{stem}.jpg"))
        if img is None:
            sys.exit(f"không đọc được ảnh LaRS {stem}")
        return img[:, :, ::-1].copy()

    def gt(self, stem):
        return cv2.imread(str(self.root / "semantic_masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)

    def stems(self, scene=None):
        ann = json.loads((self.root / "image_annotations.json").read_text())["annotations"]
        return [Path(a["file_name"]).stem for a in ann if scene is None or a["labels"].get("scene_type") == scene]


def lars_mask(run, stem):
    return cv2.imread(str(ROOT / "preds/lars" / run / "masks" / f"{stem}.png"), cv2.IMREAD_GRAYSCALE)


def w2o(gt, pred):
    """% điểm ảnh nước (nhãn) bị dự đoán là vật cản."""
    if gt is None or pred is None:
        return None
    pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
    water = gt == 1
    return round(100.0 * float((pred[water] == 0).mean()), 1) if water.any() else None


def frames_json(run):
    p = ROOT / f"results/mods/{run}_frames.json"
    return json.loads(p.read_text()) if p.exists() else None


def danger_stats(run):
    """(id, khung) → (số vật cản vùng nguy hiểm, TP, FN, FP) theo results/mods/<run>_frames.json."""
    data = frames_json(run)
    if data is None:
        return None
    out = {}
    for s in data["sequences"]:
        for f in s["frames"]:
            d = f["obstacles_danger"]
            tp, fn, fp = len(d.get("tp_list", [])), len(d.get("fn_list", [])), len(d.get("fp_list", []))
            out[(int(s["id"]), Path(f["img_name"]).stem)] = (tp + fn, tp, fn, fp)
    return out


# ---------------------------------------------------------------- vẽ ô
def overlay(img, cls, alpha=0.45):
    if cls is None:
        return np.full_like(img, GRAY)
    cls = cv2.resize(cls, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    col = np.zeros_like(img)
    v = cls < 3
    col[v] = np.asarray(VIS_COLORS, np.uint8)[cls[v]]
    out = img.copy()
    out[v] = (img[v] * (1 - alpha) + col[v] * alpha).astype(np.uint8)
    return out


def draw_boxes(img, boxes, color, t):
    out = img.copy()
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, t, cv2.LINE_AA)
    return out


def mods_label_tile(mods, sid, frame, img):
    t = max(2, img.shape[1] // 300)
    g = mods.gt(sid, frame)
    if g is None:
        print(f"cảnh báo: không đọc được nhãn MODS cho {sid}/{frame}, ô nhãn chỉ có ảnh (xem Mods.gt)")
        return img
    out = draw_boxes(img, g[0], (230, 30, 30), t)
    for e in g[1]:
        cv2.polylines(out, [e], False, (40, 220, 40), t, cv2.LINE_AA)
    return out


def owlv2_tile(path, mods, sid, frame, img, thr):
    frames = json.loads(Path(path).read_text())["frames"]
    seq = mods.seq(sid)
    for key in (f"{seq}/{frame}", f"{seq}/frames/{frame}", frame):
        if key in frames:
            boxes = [b[:4] for b in frames[key] if b[4] >= thr]
            return draw_boxes(img, boxes, tuple(int(c) for c in VIS_COLORS[0]), max(2, img.shape[1] // 300))
    print(f"cảnh báo: không có khung OWLv2 cho {sid}/{frame} (khung có nằm trong configs/mods_vlm_subset.txt?)")
    return np.full_like(img, GRAY)


def fit(img, w=720):
    return cv2.resize(img, (w, int(round(img.shape[0] * w / img.shape[1]))), interpolation=cv2.INTER_AREA)


def warn_missing(tile_src, what):
    if tile_src is None:
        print(f"cảnh báo: thiếu {what}")


# ---------------------------------------------------------------- ghép hình
def grid(rows, col_titles, row_labels, out, row_rot=0, width=6.3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 7,
                         "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "DejaVu Serif"]})
    nr, nc = len(rows), len(col_titles)
    label_w = 0.22 if row_rot else 0.3
    tile_w = (width - label_w) / nc
    ratios = [r[0].shape[0] / r[0].shape[1] for r in rows]
    title_h = 0.12 * max(t.count("\n") + 1 for t in col_titles) + 0.06
    height = tile_w * sum(ratios) + title_h + 0.03 * nr
    fig, axes = plt.subplots(nr, nc, figsize=(width, height), squeeze=False,
                             gridspec_kw=dict(wspace=0.03, hspace=0.04, height_ratios=ratios))
    fig.subplots_adjust(left=label_w / width, right=0.998, bottom=0.002, top=1 - title_h / height)
    for i, row in enumerate(rows):
        for j, tile in enumerate(row):
            ax = axes[i][j]
            ax.imshow(tile, aspect="auto")
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_linewidth(0.4)
            if i == 0:
                ax.set_title(col_titles[j], fontsize=7, linespacing=1.0, pad=2)
            if j == 0:
                ax.set_ylabel(row_labels[i], rotation=row_rot, fontsize=7, labelpad=3 if row_rot else 9,
                              va="center" if row_rot == 0 else "bottom")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    from PIL import Image
    im = Image.open(out.with_suffix(".png")).convert("RGB")
    im.save(out.with_suffix(".tif"), compression="tiff_lzw", dpi=(600, 600))
    print(f"→ {out.with_suffix('.png')}  ({im.width / 600:.2f} × {im.height / 600:.2f} in)")


def distinct(cands, key, n, skip=()):
    out, seen = [], set(skip)
    for c in cands:
        k = key(c)
        if k not in seen:
            seen.add(k)
            out.append(c)
        if len(out) == n:
            break
    return out


# ---------------------------------------------------------------- gợi ý khung
def suggest_a(n):
    st = danger_stats(A_RUN)
    if st is None:
        print(f"  thiếu results/mods/{A_RUN}_frames.json (chạy tools/eval_mods.py cho run này)")
        return []
    rows = sorted(st.items(), key=lambda kv: (-kv[1][0], kv[1][3]))  # nhiều vật cản vùng nguy hiểm trước
    return distinct(rows, lambda kv: kv[0][0], n)


def suggest_r_mods(n, skip_seq):
    stats = [danger_stats(r) for r in R_MODS_RUNS]
    if any(s is None for s in stats):
        miss = [r for r, s in zip(R_MODS_RUNS, stats) if s is None]
        print("  thiếu results/mods/<run>_frames.json:", ", ".join(miss))
        return []
    rows = []
    for k in stats[0]:
        if all(k in s for s in stats):
            fp = [s[k][3] for s in stats]
            fn = [s[k][2] for s in stats]
            rows.append((max(fp) - min(fp) + max(fn) - min(fn), k, fp, fn))
    rows.sort(key=lambda r: -r[0])  # các mô hình khác nhau rõ nhất
    return distinct(rows, lambda r: r[1][0], n, skip_seq)


def lars_seq(stem):
    return stem.rsplit("_", 1)[0]


def suggest_c(lars, n):
    rows = []
    for stem in lars.stems("river_like"):
        gt = lars.gt(stem)
        v = [w2o(gt, lars_mask(r, stem)) for r, _ in C_RUNS]
        if v[0] is not None and v[1] is not None:
            rows.append((v[0] - v[1], stem, v))
    rows.sort(key=lambda r: -r[0])  # W→O giảm nhiều nhất khi huấn luyện trên LaRS
    return distinct(rows, lambda r: lars_seq(r[1]), n)


def suggest_r_lars(lars, n, skip_seq):
    rows = []
    for stem in lars.stems():
        gt = lars.gt(stem)
        v = [w2o(gt, lars_mask(r, stem)) for r in R_LARS_RUNS]
        if all(x is not None for x in v):
            rows.append((max(v) - min(v), stem, v))
    if not rows:
        print("  chưa đủ mask LaRS của 5 mô hình (thiếu E2/E6? chạy tools/predict.py trước)")
    rows.sort(key=lambda r: -r[0])
    return distinct(rows, lambda r: lars_seq(r[1]), n, skip_seq)


# ---------------------------------------------------------------- dựng từng hình
def fig_a(mods, frames, titles, owlv2, thr, out):
    st = danger_stats(A_RUN) or {}
    cols, info = [], []
    for item in frames:
        sid, frame = item.split("/")
        img = mods.image(sid, frame)
        m = mods.mask(A_RUN, sid, frame)
        warn_missing(m, f"preds/mods/{A_RUN}/{mods.seq(sid)}/{frame}.png")
        col = [fit(mods_label_tile(mods, sid, frame, img)), fit(overlay(img, m))]
        if owlv2:
            col.append(fit(owlv2_tile(owlv2, mods, sid, frame, img, thr)))
        cols.append(col)
        s = st.get((int(sid), frame))
        info.append({"frame": item, "seq": mods.seq(sid),
                     "danger_gt_tp_fn_fp": list(s) if s else None})
    rows = [list(r) for r in zip(*cols)]
    labels = ["Input + labels", "eWaSR-Lite (ours)"] + (["OWLv2"] if owlv2 else [])
    titles = titles or [f"({chr(97 + i)})" for i in range(len(frames))]
    grid(rows, titles, labels, out, row_rot=90)
    return {"run": A_RUN, "frames": info}


def fig_c(lars, stems, out):
    rows, info = [], []
    for stem in stems:
        img, gt = lars.image(stem), lars.gt(stem)
        warn_missing(gt, f"nhãn LaRS {stem}")
        row, w = [fit(img), fit(overlay(img, gt))], {}
        for run, _ in C_RUNS:
            m = lars_mask(run, stem)
            warn_missing(m, f"preds/lars/{run}/masks/{stem}.png")
            row.append(fit(overlay(img, m)))
            w[run] = w2o(gt, m)
        rows.append(row)
        info.append({"image": stem, "water_to_obstacle_pct": w})
    titles = ["Input", "Ground truth"] + [t for _, t in C_RUNS]
    grid(rows, titles, [f"({chr(97 + i)})" for i in range(len(rows))], out)
    return {"frames": info}


def fig_r(mods, lars, mods_frames, lars_stems, out):
    rows, labels, info = [], [], {"mods": [], "lars": []}
    stats = [danger_stats(r) or {} for r in R_MODS_RUNS]
    for item in mods_frames:
        sid, frame = item.split("/")
        img = mods.image(sid, frame)
        row = [fit(mods_label_tile(mods, sid, frame, img))]
        for run in R_MODS_RUNS:
            m = mods.mask(run, sid, frame)
            warn_missing(m, f"preds/mods/{run}/{mods.seq(sid)}/{frame}.png")
            row.append(fit(overlay(img, m)))
        rows.append(row)
        labels.append(f"({chr(97 + len(labels))}) MODS")
        info["mods"].append({"frame": item, "danger_gt_tp_fn_fp": {
            r: list(s[(int(sid), frame)]) if (int(sid), frame) in s else None for r, s in zip(R_MODS_RUNS, stats)}})
    for stem in lars_stems:
        img, gt = lars.image(stem), lars.gt(stem)
        row, w = [fit(overlay(img, gt))], {}
        for run in R_LARS_RUNS:
            m = lars_mask(run, stem)
            warn_missing(m, f"preds/lars/{run}/masks/{stem}.png")
            row.append(fit(overlay(img, m)))
            w[run] = w2o(gt, m)
        rows.append(row)
        labels.append(f"({chr(97 + len(labels))}) LaRS")
        info["lars"].append({"image": stem, "water_to_obstacle_pct": w})
    grid(rows, ["Ground truth"] + R_TITLES, labels, out, row_rot=90)
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", nargs="+", default=["A", "C", "R"], choices=["A", "C", "R"])
    ap.add_argument("--mods-root", default=str(Path.home() / "datasets/mods"))
    ap.add_argument("--lars-root", default=str(Path.home() / "datasets/lars"))
    ap.add_argument("--a-frames", nargs="*", help="khung MODS cho hình A: <id>/<khung>")
    ap.add_argument("--a-titles", nargs="*", help='tiêu đề cột hình A, vd "(a) Harbour" "(b) Buoys" ...')
    ap.add_argument("--c-frames", nargs="*", help="ảnh LaRS val (không đuôi) cho hình C")
    ap.add_argument("--r-mods-frames", nargs="*", help="khung MODS cho hình R")
    ap.add_argument("--r-lars-frames", nargs="*", help="ảnh LaRS val cho hình R")
    ap.add_argument("--n-a", type=int, default=4)
    ap.add_argument("--n-c", type=int, default=3)
    ap.add_argument("--n-r", type=int, nargs=2, default=[2, 2], help="số khung MODS và LaRS của hình R")
    ap.add_argument("--owlv2-boxes", help="boxes.json của tools/vlm_detect.py --model owlv2 → thêm hàng OWLv2 vào hình A")
    ap.add_argument("--owlv2-thr", type=float, default=0.3)
    ap.add_argument("--list", action="store_true", help="chỉ in khung gợi ý (mỗi hình 3 lần số cần) rồi thoát")
    ap.add_argument("--out-dir", default=str(ROOT / "paper/figs"))
    a = ap.parse_args()

    mods = Mods(Path(a.mods_root).expanduser())
    lars = Lars(Path(a.lars_root).expanduser())
    k = 3 if a.list else 1
    figs = set(a.figure)

    a_frames, c_frames = a.a_frames, a.c_frames
    if "A" in figs or "R" in figs:
        if not a_frames:
            sug = suggest_a(a.n_a * k)
            print("Hình A – MODS, E7 INT8 (id/khung: vật cản vùng nguy hiểm, TP, FN, FP):")
            for (sid, fr), s in sug:
                print(f"  {sid}/{fr}: gt={s[0]} tp={s[1]} fn={s[2]} fp={s[3]}")
            a_frames = [f"{sid}/{fr}" for (sid, fr), _ in sug[:a.n_a]]
    if "C" in figs or "R" in figs:
        if not c_frames:
            sug = suggest_c(lars, a.n_c * k)
            print("Hình C – LaRS river_like (ảnh: W→O % của " + ", ".join(r for r, _ in C_RUNS) + "):")
            for _, stem, v in sug:
                print(f"  {stem}: {v}")
            c_frames = [s for _, s, _ in sug[:a.n_c]]
    r_mods, r_lars = a.r_mods_frames, a.r_lars_frames
    if "R" in figs:
        if not r_mods:
            sug = suggest_r_mods(a.n_r[0] * k, {int(x.split("/")[0]) for x in a_frames or []})
            print("Hình R – MODS INT8 (id/khung: FP vùng nguy hiểm và FN của published, E1, E2, E6, E7):")
            for _, (sid, fr), fp, fn in sug:
                print(f"  {sid}/{fr}: fp={fp} fn={fn}")
            r_mods = [f"{sid}/{fr}" for _, (sid, fr), _, _ in sug[:a.n_r[0]]]
        if not r_lars:
            sug = suggest_r_lars(lars, a.n_r[1] * k, {lars_seq(s) for s in c_frames or []})
            print("Hình R – LaRS FP32 (ảnh: W→O % của published, E1, E2, E6, E7):")
            for _, stem, v in sug:
                print(f"  {stem}: {v}")
            r_lars = [s for _, s, _ in sug[:a.n_r[1]]]
    if a.list:
        return

    out_dir = Path(a.out_dir)
    log_path = out_dir / "compare_frames.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    if "A" in figs and a_frames:
        log["A_fig_mods_scenes"] = fig_a(mods, a_frames, a.a_titles, a.owlv2_boxes, a.owlv2_thr,
                                         out_dir / "fig_mods_scenes")
    if "C" in figs and c_frames:
        log["C_fig_lars_river"] = fig_c(lars, c_frames, out_dir / "fig_lars_river")
    if "R" in figs and (r_mods or r_lars):
        log["R_fig_compare_ref"] = fig_r(mods, lars, r_mods or [], r_lars or [], out_dir / "fig_compare_ref")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(log, indent=1, ensure_ascii=False))
    print("→", log_path)
    print("Lệnh tái tạo:", "--a-frames", *(a_frames or []), "--c-frames", *(c_frames or []),
          "--r-mods-frames", *(r_mods or []), "--r-lars-frames", *(r_lars or []))


if __name__ == "__main__":
    main()
