# CPS 843 Final Project: Classical, Sparse and Learned Image Denoising

Jana Habibi, Group 6, Toronto Metropolitan University

This repository contains all code for the final project report *How Much Does Complexity Buy? A Comparison of
Classical, Sparse and Learned Image Denoising under Gaussian and Impulse Noise*.

Ten denoisers are compared on the same images, noise samples and metrics:
Gaussian, median, adaptive median (own implementation), bilateral, total variation, non-local means,
DCT-OMP and K-SVD (own implementation), BM3D, and a small blind DnCNN (own implementation and training).

## Files

| File | Purpose |
| --- | --- |
| `denoise_lib.py` | data loading, noise models, metrics, and every denoising method (adaptive median, DCT dictionary, OMP coding, K-SVD training and patch aggregation are implemented here) |
| `run_experiments.py` | tunes each method on the 3 validation images, then tests on the 9 test images (5 noise settings) and on 10 own photos; writes `results.json` and `outputs.npz` |
| `train_dncnn.py` | trains the 12-layer blind DnCNN on the CPU (training photos only, never test images) |
| `eval_dncnn.py` | runs the trained DnCNN on exactly the same noisy test images and adds it to the results |
| `make_figures.py` | edge-detection study, result tables and all figures |
| `make_diagram.py` | pipeline diagram (Fig. 1) |

## How to reproduce

```bash
pip install -r requirements.txt
python3 train_dncnn.py train_photos 3000        # about 70 min on a 2-core CPU
python3 run_experiments.py                       # about 30 min
python3 eval_dncnn.py
python3 make_figures.py
python3 make_diagram.py
```

All random noise uses fixed seeds, so the numbers in the report are reproduced exactly.
The test images are the standard images shipped with scikit-image. My own photos are in `test_photos/`
and the DnCNN training photos are in `train_photos/`. To keep the repository small they are stored here as
high-quality JPEG copies (short side 1200 px); the experiments downscale them to 320 px anyway, so the
results on these photos may differ from the report only in the second decimal place.

Other folders: `figures/` (all figures of the report), `report/` (LaTeX source of the report),
`results.json` / `edges.json` (all measured scores), `dncnn_small.pt` (trained DnCNN weights).

## Third-party code

* BM3D: reference implementation by Mäkinen, Azzari and Foi (`bm3d` package on PyPI).
* Total variation and non-local means: scikit-image.
* Orthogonal matching pursuit (Gram version): scikit-learn.
* Gaussian, bilateral filtering and Canny: OpenCV. PyTorch for the DnCNN.
