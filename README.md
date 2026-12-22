# eWaSR-Lite

Real-time maritime obstacle segmentation (water / sky / obstacle) for low-cost unmanned surface vehicles, running on a
**Raspberry Pi 5 with a Hailo-8L accelerator**.

eWaSR-Lite is a variant of [eWaSR](https://github.com/tersekmatija/eWaSR) for dataflow accelerators. On the Hailo-8L the
speed of eWaSR is limited mainly by the number of compiler *contexts*, which is driven by the channel MLPs of its feature
mixer. The published eWaSR weights have silenced five of these six MLPs, but they stay active whenever the network is
retrained. eWaSR-Lite removes them structurally and replaces the channel-reducing spatial attention with a depthwise
gate:

- 61% fewer parameters (23.4 M vs 60.3 M), 4 instead of 8 contexts on the Hailo-8L;
- 29.7 FPS on the accelerator, 22.7 FPS end-to-end on MODS frames (eWaSR retrained with the same recipe: 17.5–18.8 / 14.6–15.8 FPS);
- the same MODS accuracy (F1 92.1 ± 0.3 vs 91.8 ± 0.7 %, three training runs each);
- stable INT8 accuracy across calibration sets (danger-zone F1 85.1–85.7 %, vs 37–86 % for eWaSR).

## Results

MODS (94 sequences, official toolkit), Raspberry Pi 5 + Hailo-8L, input 384×512, INT8 (64 calibration images,
cross-layer equalization off, compiler optimization level max).

| Model | Params | Contexts | Accelerator FPS | End-to-end FPS | F1 (FP32) | Danger-zone F1 (INT8, 3 calibration sets) |
|---|---|---|---|---|---|---|
| eWaSR, retrained | 60.3 M | 7–8 | 17.5 | 14.6 | 91.8 ± 0.7 | 58.5 (37.3–86.0) |
| **eWaSR-Lite** | 23.4 M | 4 | 29.7 | 22.7 | 92.1 ± 0.3 | 85.5 (85.1–85.7) |
| eWaSR, published weights | 60.3 M | 4–5 | 23.2–28.7 | 21.8 | 92.5 | 90.3 (90.3–90.4) |

Retrained on [LaRS](https://lojzezust.github.io/lars-dataset/) (rivers, lakes, seas), eWaSR again needs 8 contexts
(14.7 FPS) while eWaSR-Lite keeps 4 (29.1 FPS). On two river and lake datasets used neither for training nor for model
selection, retraining on LaRS reduces the water labelled as obstacle on ROSEBUD from 45.4% to 2.2% and raises the water
IoU on Tampere-WaterSeg from 81.9% to 96.7%; the INT8 network on the accelerator changes these values by at most 0.1
points. All numbers behind the paper are in [docs/data](docs/data).

### Comparison with vision-language models

Three detectors that find objects named in a text prompt, run without fine-tuning on an NVIDIA T4, were scored with the
same MODS toolkit on a subset of 12 sequences (1161 frames); each box is filled as an obstacle mask
([docs/data/vlm_mods_subset.csv](docs/data/vlm_mods_subset.csv)).

| Model | Hardware | F1 | Danger-zone F1 | Time per frame |
|---|---|---|---|---|
| **eWaSR-Lite, INT8** | Raspberry Pi 5 + Hailo-8L | 92.9 | 87.5 | 0.044 s |
| OWLv2, score ≥ 0.2 | T4 | 92.0 | 59.6 | 0.59 s |
| OWLv2, score ≥ 0.3 | T4 | 81.8 | 76.6 | 0.59 s |
| PaliGemma 2 3B | T4 | 74.6 | 67.3 | 3.0 s |
| Qwen2.5-VL 3B | T4 | 71.2 | 49.6 | 12.9 s |

The VLMs name the obstacles, which a segmentation network cannot, but they are less accurate close to the vessel and
13 to 290 times slower; none of them can be compiled for the Hailo-8L.

## Repository layout

```
wars/        library: models (eWaSR and variants), losses, datasets, post-processing, metrics
tools/       training, prediction, ONNX export, MODS / LaRS evaluation, figures
hailo/       Hailo Dataflow Compiler: ONNX → quantized HAR → HEF, INT8 emulator
pi/          on-device pipeline for Raspberry Pi 5 + HailoRT
configs/     training configurations (YAML) and MaSTr1325 splits
notebooks/   Kaggle training notebook
docs/data/   measured results (CSV / JSON)
```

Model variants (`wars/models/__init__.py`): `ewasr` (eWaSR), `ewasr_h` (D mixer), `ewasr_lite` (reduced MLPs, S mixer),
`ewasr_h_lite` (**eWaSR-Lite**: reduced MLPs, D mixer). Attribute names follow the original eWaSR code, so the published
eWaSR weights load directly (`tools/predict.py --model ewasr --weights weights/ewasr_resnet18.pth`).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch torchvision          # CPU is enough for inference and evaluation
pip install -r requirements.txt
python tools/smoke_test.py              # train → resume → export → predict on synthetic data (~1 min, CPU)
```

Pretrained weights (eWaSR-Lite trained on MaSTr1325: PyTorch, ONNX, Hailo-8L HEF) are attached to the
[GitHub release](../../releases).

## Usage

```bash
# Training (resumes from <out>/last.pt; override any config key with --set)
python tools/train.py --config configs/ewasr_h.yaml --out runs/ewasr_lite \
    --set model.name=ewasr_h_lite model.init_weights=null data.mastr_root=/path/to/mastr1325

# Export to ONNX (static shapes, checked against PyTorch)
python tools/export_onnx.py --model ewasr_h_lite --weights runs/ewasr_lite/best.pth --size 384 512

# MODS: predict colour masks per sequence, then score with the official toolkit
python tools/predict.py --onnx exports/ewasr_h_lite_384x512.onnx --mods /path/to/mods --out preds/mods/ewasr_lite
python tools/eval_mods.py --pred preds/mods/ewasr_lite --mods-root /path/to/mods --out-json results/mods/ewasr_lite.json --stats

# Hailo-8L (inside the Hailo AI Software Suite / DFC 3.34): quantize, then compile
python hailo/compile.py --onnx exports/ewasr_h_lite_384x512.onnx --calib-dir /path/to/mastr1325/images --calib-n 64 \
    --opt-level 0 --alls-extra hailo/no_bn_checker.alls --no-equalization --no-compile --out hailo/build/ewasr_lite
python hailo/compile.py --onnx exports/ewasr_h_lite_384x512.onnx --from-quantized \
    --quantized-har hailo/build/ewasr_lite_quantized.har --alls-extra hailo/perf_max.alls --out hailo/build/ewasr_lite_max

# Raspberry Pi 5 (HailoRT 4.23; only numpy + OpenCV needed)
python3 pi/run.py --hef ewasr_lite_max.hef --images /path/to/frames --out results/ewasr_lite --hfov 70
hailortcli benchmark -t 15 ewasr_lite_max.hef
```

```bash
# Vision-language detectors (GPU): boxes.json per model, then fill the boxes as masks and score on the MODS subset
python tools/vlm_detect.py --model owlv2 --mods-root /path/to/mods --sequences-file configs/mods_vlm_subset.txt --out runs/vlm_owlv2
D=runs MODELS="vlm_owlv2" THR=0.2 tools/score_vlm.sh

# External test sets
python tools/eval_water.py --pred-masks preds/tampere/ewasr_lite/masks --gt-root /path/to/Tampere-WaterSeg --below-row 390
python tools/eval_rosebud.py --pred-masks preds/rosebud/ewasr_lite/masks --root /path/to/rosebud/HD

# Figures: qualitative comparisons, convergence curves, comparison videos
python tools/make_compare_figures.py --list
python tools/make_convergence_figure.py --e1 <metrics.csv> --e7 <metrics.csv> --seeds --log-loss
python tools/make_compare_video.py --seq <MODS sequence> --mask-dir <masks> --boxes "OWLv2=<boxes.json>:0.2" --out demo.mp4
```

`tools/eval_mods.py` clones the [MODS evaluation toolkit](https://github.com/bborja/mods_evaluation) at a pinned commit
and applies `third_party/mods_evaluation.patch` (NumPy 2 compatibility and a machine-readable summary).

## Data

The datasets are not redistributed here; download them from their authors:
[MaSTr1325](https://www.vicos.si/resources/mastr1325/) (training),
[MODS](https://github.com/bborja/mods_evaluation) (evaluation),
[LaRS](https://lojzezust.github.io/lars-dataset/) (river scenes),
[Tampere-WaterSeg](https://etsin.fairdata.fi/dataset/e0c6ef65-6e1e-4739-abe3-0455697df5ab) and
[ROSEBUD](https://purr.purdue.edu/publications/4072) (external test sets).

## License and acknowledgements

Apache-2.0. The model and loss code is adapted from [eWaSR](https://github.com/tersekmatija/eWaSR) and
[WaSR](https://github.com/lojzezust/WaSR) (Apache-2.0); see [NOTICE](NOTICE). We thank the ViCoS lab, University of
Ljubljana, for MaSTr1325, MODS, LaRS and the evaluation toolkit.
