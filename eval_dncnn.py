"""
cps 843 final project - evaluate the trained dncnn on exactly the same noisy test images
(the same seeds as run_experiments.py) and add its scores and outputs to results.json / outputs.npz.
"""
import json
import time
import glob
import numpy as np
import torch
from skimage import io
import denoise_lib as L
from train_dncnn import DnCNN
from run_experiments import SETTINGS, noisy_set

torch.set_num_threads(2)


def main():
    model = DnCNN()
    model.load_state_dict(torch.load("dncnn_small.pt"))
    model.eval()

    def denoise(noisy):
        with torch.no_grad():
            x = torch.from_numpy(noisy.astype(np.float32))[None, None]
            return model(x)[0, 0].numpy().astype(np.float64)

    results = json.load(open("results.json"))
    outputs = dict(np.load("outputs.npz"))
    test_imgs = [L.load_sk(n) for n in L.TEST_IMAGES]
    if "DnCNN" not in results["methods"]:
        results["methods"].append("DnCNN")
    for si, setting in enumerate(SETTINGS):
        key = "%s_%g" % setting
        res = {"psnr": [], "ssim": [], "time": []}
        for ii, (c, n, s) in enumerate(noisy_set(test_imgs, setting, 200 + si)):
            t = time.time()
            out = denoise(n)
            res["time"].append(time.time() - t)
            res["psnr"].append(L.psnr(c, out))
            res["ssim"].append(L.ssim(c, out))
            outputs["%s|%d|DnCNN" % (key, ii)] = L.to_u8(out)
        results["test"][key]["DnCNN"] = res
        print("%-10s DnCNN PSNR %.2f  SSIM %.3f" % (key, np.mean(res["psnr"]), np.mean(res["ssim"])))

    photos = [L.to_gray_crop(io.imread(p), 256, short_side=320) for p in sorted(glob.glob("test_photos/*.*"))]
    res = {"psnr": [], "ssim": []}
    for ii, (c, n, s) in enumerate(noisy_set(photos, ("gauss", 25), 300)):
        out = denoise(n)
        res["psnr"].append(L.psnr(c, out))
        res["ssim"].append(L.ssim(c, out))
        outputs["photo|%d|DnCNN" % ii] = L.to_u8(out)
    results["photos"]["DnCNN"] = res
    print("photos     DnCNN PSNR %.2f  SSIM %.3f" % (np.mean(res["psnr"]), np.mean(res["ssim"])))
    json.dump(results, open("results.json", "w"), indent=1)
    np.savez_compressed("outputs.npz", **outputs)


if __name__ == "__main__":
    main()
