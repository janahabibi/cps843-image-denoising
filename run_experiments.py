"""
cps 843 final project - main experiments
1) tune the free parameters of every classical method on the validation images (per noise setting)
2) run every method on the 9 test images for 5 noise settings, and on 10 of my own photos at sigma = 25
3) save all scores to results.json and all outputs (8-bit) to outputs.npz for the figures
"""
import json
import time
import glob
import itertools
import numpy as np
from skimage import io
import denoise_lib as L

SETTINGS = [("gauss", 10), ("gauss", 25), ("gauss", 50), ("sp", 0.05), ("sp", 0.20)]

# parameter grids searched on the validation set (a value that is a factor of sigma is scaled inside)
GRIDS = {
    "Gaussian": [{"s_blur": s} for s in [0.3, 0.4, 0.5, 0.6, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]],
    "Median": [{"ksize": k} for k in [3, 5, 7, 9]],
    "Adaptive median": [{"s_max": s} for s in [3, 5, 7, 9, 11, 13]],
    "Bilateral": [{"a": a, "sigma_space": ss} for a in [0.5, 1, 1.5, 2, 2.5, 3, 4, 6, 8, 12, 16] for ss in [0.5, 0.75, 1, 1.5, 2, 3, 5]],
    "TV": [{"weight": w} for w in [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.7, 1.0, 1.5]],
    "NLM": [{"h_factor": h} for h in [0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]],
}
# methods with fixed settings taken from their papers (no tuning)
FIXED = ["DCT-OMP", "K-SVD", "BM3D"]
METHODS = list(GRIDS) + FIXED


def run_method(name, noisy, sigma, prm):
    """apply one method; sigma is the noise level on the 0-255 scale."""
    if name == "Gaussian":
        return L.gaussian_filter(noisy, prm["s_blur"])
    if name == "Median":
        return L.median_filter(noisy, prm["ksize"])
    if name == "Adaptive median":
        return L.adaptive_median(noisy, prm["s_max"])
    if name == "Bilateral":
        return L.bilateral(noisy, prm["a"] * sigma / 255.0, prm["sigma_space"])
    if name == "TV":
        return L.tv_denoise(noisy, prm["weight"])
    if name == "NLM":
        return L.nl_means(noisy, sigma, prm["h_factor"])
    if name == "DCT-OMP":
        return L.sparse_denoise(noisy, sigma, learn=False)[0]
    if name == "K-SVD":
        return L.sparse_denoise(noisy, sigma, learn=True)[0]
    if name == "BM3D":
        return L.bm3d_denoise(noisy, sigma)
    raise ValueError(name)


def noisy_set(images, setting, seed):
    """noisy copies with a fixed seed per setting, plus the sigma each method is given."""
    rng = np.random.default_rng(seed)
    out = []
    for clean in images:
        n = L.make_noisy(clean, setting, rng)
        sig = setting[1] if setting[0] == "gauss" else L.effective_sigma(clean, n)
        out.append((clean, n, sig))
    return out


def tune(val, setting):
    """grid search: keep the parameters with the best mean psnr on the validation images."""
    best = {}
    for name, grid in GRIDS.items():
        if name == "Adaptive median" and setting[0] == "gauss":
            grid = [{"s_max": 5}]  # designed for impulses only; one setting is enough for gaussian noise
        scores = [np.mean([L.psnr(c, run_method(name, n, s, prm)) for c, n, s in val]) for prm in grid]
        best[name] = grid[int(np.argmax(scores))]
        print("  %-16s best %s  (val psnr %.2f)" % (name, best[name], max(scores)), flush=True)
    for name in FIXED:
        best[name] = {}
    return best


def main():
    val_imgs = [L.load_sk(n) for n in L.VAL_IMAGES]
    test_imgs = [L.load_sk(n) for n in L.TEST_IMAGES]
    photo_paths = sorted(glob.glob("test_photos/*.*"))
    photos = [L.to_gray_crop(io.imread(p), 256, short_side=320) for p in photo_paths]

    results = {"settings": [list(s) for s in SETTINGS], "methods": METHODS, "test_images": L.TEST_IMAGES,
               "params": {}, "test": {}, "photos": {}}
    outputs = {}
    for si, setting in enumerate(SETTINGS):
        key = "%s_%g" % setting
        print("\n== %s: tuning on %d validation images" % (key, len(val_imgs)), flush=True)
        params = tune(noisy_set(val_imgs, setting, 100 + si), setting)
        results["params"][key] = params

        print("== %s: testing" % key, flush=True)
        test = noisy_set(test_imgs, setting, 200 + si)
        res = {m: {"psnr": [], "ssim": [], "time": []} for m in ["Noisy"] + METHODS}
        for ii, (c, n, s) in enumerate(test):
            res["Noisy"]["psnr"].append(L.psnr(c, n))
            res["Noisy"]["ssim"].append(L.ssim(c, n))
            res["Noisy"]["time"].append(0.0)
            outputs["%s|%d|Noisy" % (key, ii)] = L.to_u8(n)
            for m in METHODS:
                t = time.time()
                out = run_method(m, n, s, params[m])
                res[m]["time"].append(time.time() - t)
                res[m]["psnr"].append(L.psnr(c, out))
                res[m]["ssim"].append(L.ssim(c, out))
                outputs["%s|%d|%s" % (key, ii, m)] = L.to_u8(out)
        results["test"][key] = res
        for m in res:
            print("  %-16s PSNR %.2f  SSIM %.3f  time %.2f s" % (m, np.mean(res[m]["psnr"]),
                                                              np.mean(res[m]["ssim"]),
                                                              np.mean(res[m]["time"])), flush=True)

    # own photos: gaussian noise sigma = 25 with the parameters tuned for that setting
    print("\n== own photos (sigma = 25)", flush=True)
    params = results["params"]["gauss_25"]
    ph = noisy_set(photos, ("gauss", 25), 300)
    res = {m: {"psnr": [], "ssim": []} for m in ["Noisy"] + METHODS}
    for ii, (c, n, s) in enumerate(ph):
        res["Noisy"]["psnr"].append(L.psnr(c, n))
        res["Noisy"]["ssim"].append(L.ssim(c, n))
        outputs["photo|%d|Noisy" % ii] = L.to_u8(n)
        outputs["photo|%d|Clean" % ii] = L.to_u8(c)
        for m in METHODS:
            if m == "Adaptive median":
                continue
            out = run_method(m, n, s, params[m])
            res[m]["psnr"].append(L.psnr(c, out))
            res[m]["ssim"].append(L.ssim(c, out))
            outputs["photo|%d|%s" % (ii, m)] = L.to_u8(out)
    results["photos"] = res
    for m in res:
        if res[m]["psnr"]:
            print("  %-16s PSNR %.2f  SSIM %.3f" % (m, np.mean(res[m]["psnr"]), np.mean(res[m]["ssim"])))

    for ii, c in enumerate(test_imgs):
        outputs["clean|%d" % ii] = L.to_u8(c)
    json.dump(results, open("results.json", "w"), indent=1)
    np.savez_compressed("outputs.npz", **outputs)
    print("saved results.json and outputs.npz")


if __name__ == "__main__":
    main()
