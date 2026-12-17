"""
cps 843 final project - train a small blind dncnn (zhang et al., 2017) on the cpu.
the network predicts the noise (residual learning); training noise levels are drawn from [0, 55].
training images are kept separate from all validation and test images.
usage: python3 train_dncnn.py <folder with training photos> <iterations>
"""
import os
import sys
import glob
import time
import json
import numpy as np
import torch
import torch.nn as nn
from skimage import io
import denoise_lib as L

torch.set_num_threads(1)
torch.manual_seed(843)
EXTRA_SK = ["hubble_deep_field.jpg", "ihc.png", "retina.jpg", "cell.png", "microaneurysms.png", "color.png"]


class DnCNN(nn.Module):
    """conv+relu, (depth-2) x conv+bn+relu, conv; the output is the estimated noise."""

    def __init__(self, depth=12, ch=48):
        super().__init__()
        layers = [nn.Conv2d(1, ch, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [nn.Conv2d(ch, ch, 3, padding=1, bias=False), nn.BatchNorm2d(ch), nn.ReLU(inplace=True)]
        layers += [nn.Conv2d(ch, 1, 3, padding=1)]
        self.net = nn.Sequential(*layers)

    def forward(self, y):
        return y - self.net(y)  # clean estimate = noisy input - predicted noise


def load_training_images(folder):
    """own photos at two scales plus a few built-in images that are not used for testing."""
    imgs = []
    for p in sorted(glob.glob(os.path.join(folder, "*.*"))):
        raw = io.imread(p)
        for short in (256, 400):
            g = L.to_gray_crop(raw, size=short, short_side=short)
            imgs.append(g)
    for name in EXTRA_SK:
        imgs.append(L.to_gray_crop(io.imread(os.path.join(L.SK_DATA, name)), 256))
    return imgs


def sample_batch(imgs, rng, n=64, p=40):
    """random p x p crops with random flips/rotations and a random noise level per crop."""
    clean = np.empty((n, 1, p, p), np.float32)
    for i in range(n):
        im = imgs[rng.integers(len(imgs))]
        y, x = rng.integers(im.shape[0] - p + 1), rng.integers(im.shape[1] - p + 1)
        c = np.rot90(im[y:y + p, x:x + p], rng.integers(4))
        clean[i, 0] = c[:, ::-1] if rng.random() < 0.5 else c
    sig = rng.uniform(0, 55, (n, 1, 1, 1)).astype(np.float32) / 255.0
    noisy = clean + rng.normal(size=clean.shape).astype(np.float32) * sig
    return torch.from_numpy(noisy), torch.from_numpy(clean)


def main(folder, iters):
    rng = np.random.default_rng(843)
    imgs = load_training_images(folder)
    print("training images:", len(imgs), flush=True)
    model = DnCNN()
    print("parameters:", sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [int(iters * 0.6), int(iters * 0.85)], 0.1)
    loss_fn = nn.MSELoss(reduction="sum")
    history, t0 = [], time.time()
    for it in range(1, iters + 1):
        noisy, clean = sample_batch(imgs, rng)
        loss = loss_fn(model(noisy), clean) / (2 * noisy.shape[0])  # loss from the dncnn paper
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        history.append(float(loss))
        if it % 100 == 0:
            print("iter %d  loss %.4f  (%.0f s)" % (it, np.mean(history[-100:]), time.time() - t0), flush=True)
    torch.save(model.state_dict(), "dncnn_small.pt")
    json.dump({"loss": history, "seconds": time.time() - t0, "images": len(imgs)},
              open("dncnn_training.json", "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))
