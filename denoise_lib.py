"""
cps 843 final project - image denoising library
data loading, noise models, quality metrics and all denoising methods compared in the report.
all images are float64 grayscale in [0, 1]; noise levels (sigma) are given on the 0-255 scale.
"""
import os
import numpy as np
import cv2
import skimage
from scipy import ndimage
from skimage import color, io, img_as_float
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import denoise_tv_chambolle, denoise_nl_means
from sklearn.linear_model import orthogonal_mp_gram

SK_DATA = os.path.join(os.path.dirname(skimage.__file__), "data")
VAL_IMAGES = ["coffee.png", "gravel.png", "coins.png"]
TEST_IMAGES = ["camera.png", "astronaut.png", "chelsea.png", "rocket.jpg", "motorcycle_left.png",
               "brick.png", "grass.png", "moon.png", "text.png"]


# =============================================================================
# data and noise
# =============================================================================
def to_gray_crop(img, size=256, short_side=None):
    """convert to grayscale [0, 1], resize the short side and take a centred size x size crop."""
    if img.ndim == 3:
        img = color.rgb2gray(img[..., :3])
    img = img_as_float(img)
    s = (short_side or size) / min(img.shape)
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = img.shape
    y0, x0 = (h - size) // 2, (w - size) // 2
    return np.clip(img[y0:y0 + size, x0:x0 + size], 0, 1)


def load_sk(name, size=256):
    """load one of scikit-image's built-in test images."""
    return to_gray_crop(io.imread(os.path.join(SK_DATA, name)), size)


def add_gaussian(img, sigma, rng):
    """additive white gaussian noise (sigma on the 0-255 scale), clipped to the valid range."""
    return np.clip(img + rng.normal(0.0, sigma / 255.0, img.shape), 0, 1)


def add_salt_pepper(img, density, rng):
    """impulse noise: a fraction `density` of pixels is set to 0 or 1 with equal chance."""
    out = img.copy()
    u = rng.random(img.shape)
    out[u < density / 2] = 0.0
    out[(u >= density / 2) & (u < density)] = 1.0
    return out


def make_noisy(img, setting, rng):
    """setting is ('gauss', sigma) or ('sp', density)."""
    kind, level = setting
    return add_gaussian(img, level, rng) if kind == "gauss" else add_salt_pepper(img, level, rng)


def effective_sigma(clean, noisy):
    """standard deviation of the actual noise (0-255 scale); used as the sigma input for impulse noise."""
    return float(np.std(noisy - clean) * 255.0)


def psnr(clean, out):
    return peak_signal_noise_ratio(clean, np.clip(out, 0, 1), data_range=1.0)


def ssim(clean, out):
    return structural_similarity(clean, np.clip(out, 0, 1), data_range=1.0)


def to_u8(img):
    return (np.clip(img, 0, 1) * 255.0).round().astype(np.uint8)


# =============================================================================
# local filters
# =============================================================================
def gaussian_filter(noisy, s_blur):
    """isotropic gaussian low-pass filter with standard deviation s_blur (pixels)."""
    k = 2 * int(np.ceil(3 * s_blur)) + 1
    return cv2.GaussianBlur(noisy, (k, k), s_blur, borderType=cv2.BORDER_REFLECT)


def median_filter(noisy, ksize):
    """standard median filter on a ksize x ksize window."""
    return ndimage.median_filter(noisy, size=ksize, mode="reflect")


def adaptive_median(noisy, s_max):
    """
    adaptive median filter (gonzalez & woods): the window grows from 3x3 up to s_max x s_max until the
    median is not an impulse; the centre pixel is only replaced if it is itself an extreme value.
    """
    out = noisy.copy()
    undecided = np.ones(noisy.shape, dtype=bool)
    for s in range(3, s_max + 1, 2):
        zmin = ndimage.minimum_filter(noisy, size=s, mode="reflect")
        zmax = ndimage.maximum_filter(noisy, size=s, mode="reflect")
        zmed = ndimage.median_filter(noisy, size=s, mode="reflect")
        level_a = (zmed > zmin) & (zmed < zmax) & undecided        # median is not an impulse
        keep = level_a & (noisy > zmin) & (noisy < zmax)            # centre pixel is not an impulse
        out[level_a & ~keep] = zmed[level_a & ~keep]
        undecided &= ~level_a
        if s == s_max:                                              # window limit reached
            out[undecided] = zmed[undecided]
    return out


def bilateral(noisy, sigma_color, sigma_space):
    """bilateral filter: weights combine spatial distance and intensity difference (sigma_color in [0,1])."""
    d = 2 * int(np.ceil(2 * sigma_space)) + 1
    return cv2.bilateralFilter(noisy.astype(np.float32), d, float(sigma_color), float(sigma_space),
                               borderType=cv2.BORDER_REFLECT).astype(np.float64)


def tv_denoise(noisy, weight):
    """total-variation (rof) denoising solved with chambolle's projection algorithm."""
    return denoise_tv_chambolle(noisy, weight=weight)


def nl_means(noisy, sigma, h_factor, patch=7, search=21):
    """non-local means: weighted average of pixels whose surrounding patches look alike."""
    s = sigma / 255.0
    return denoise_nl_means(noisy, h=h_factor * s, sigma=s, patch_size=patch,
                            patch_distance=search // 2, fast_mode=True)


def bm3d_denoise(noisy, sigma):
    """bm3d (block matching + collaborative 3d filtering), reference implementation from the bm3d package."""
    import bm3d
    return bm3d.bm3d(noisy, sigma_psd=sigma / 255.0)


# =============================================================================
# sparse coding over a dictionary (fixed dct and learned k-svd)
# =============================================================================
def dct_dictionary(patch=8, atoms=256):
    """overcomplete 2d dct dictionary (patch^2 x atoms), the usual starting point for k-svd."""
    k = int(np.sqrt(atoms))
    d1 = np.zeros((patch, k))
    for j in range(k):
        v = np.cos(np.arange(patch) * j * np.pi / k)
        if j > 0:
            v -= v.mean()
        d1[:, j] = v / np.linalg.norm(v)
    return np.kron(d1, d1)


def extract_patches(img, p, stride=1):
    """all p x p patches as columns of a matrix, plus their top-left coordinates."""
    h, w = img.shape
    ys = list(range(0, h - p + 1, stride))
    xs = list(range(0, w - p + 1, stride))
    if ys[-1] != h - p:
        ys.append(h - p)
    if xs[-1] != w - p:
        xs.append(w - p)
    win = np.lib.stride_tricks.sliding_window_view(img, (p, p))
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    patches = win[yy.ravel(), xx.ravel()].reshape(-1, p * p).T
    return patches, yy.ravel(), xx.ravel()


def omp_code(D, Y, tol):
    """sparse codes for all columns of Y: stop when the residual energy of a patch is below tol."""
    G = D.T @ D
    codes = np.zeros((D.shape[1], Y.shape[1]))
    nrm = np.sum(Y ** 2, axis=0)
    active = nrm > tol                       # patches already below the error need no atoms at all
    if active.any():
        c = orthogonal_mp_gram(G, D.T @ Y[:, active], tol=tol, norms_squared=nrm[active], copy_Gram=False)
        codes[:, active] = c.reshape(D.shape[1], -1)
    return codes


def ksvd_train(Y, D, tol, iters, rng):
    """
    k-svd (aharon, elad & bruckstein): alternate omp sparse coding and an svd update of each atom
    together with the coefficients that use it.
    """
    D = D.copy()
    for _ in range(iters):
        X = omp_code(D, Y, tol)
        for k in rng.permutation(D.shape[1]):
            users = np.nonzero(X[k])[0]
            if users.size == 0:
                # unused atom: replace it with the worst-represented patch
                err = np.sum((Y - D @ X) ** 2, axis=0)
                d = Y[:, np.argmax(err)]
                D[:, k] = d / (np.linalg.norm(d) + 1e-12)
                continue
            X[k, users] = 0.0
            E = Y[:, users] - D @ X[:, users]           # error without atom k, on its users only
            u, s, vt = np.linalg.svd(E, full_matrices=False)
            D[:, k] = u[:, 0]
            X[k, users] = s[0] * vt[0]
    return D


def sparse_denoise(noisy, sigma, learn=True, patch=8, atoms=256, iters=10, n_train=12000,
                   C=1.15, lam_factor=30.0, seed=0):
    """
    patch-based sparse-coding denoiser (elad & aharon 2006). each patch (mean removed) is coded with omp
    until its error falls below (C*sigma)^2 per pixel; the patches are put back and averaged, and the
    result is blended with the noisy image using lambda = lam_factor / sigma.
    learn=False keeps the fixed dct dictionary; learn=True adapts it to the noisy image with k-svd.
    returns the denoised image and the dictionary that was used.
    """
    rng = np.random.default_rng(seed)
    s = sigma / 255.0
    tol = patch * patch * (C * s) ** 2
    Y, yy, xx = extract_patches(noisy, patch)
    means = Y.mean(axis=0)
    Yc = Y - means
    D = dct_dictionary(patch, atoms)
    if learn:
        idx = rng.choice(Yc.shape[1], min(n_train, Yc.shape[1]), replace=False)
        D = ksvd_train(Yc[:, idx], D, tol, iters, rng)
    R = D @ omp_code(D, Yc, tol) + means
    acc = np.zeros_like(noisy)
    cnt = np.zeros_like(noisy)
    for i in range(R.shape[1]):
        acc[yy[i]:yy[i] + patch, xx[i]:xx[i] + patch] += R[:, i].reshape(patch, patch)
        cnt[yy[i]:yy[i] + patch, xx[i]:xx[i] + patch] += 1.0
    lam = lam_factor / sigma
    return (lam * noisy + acc) / (lam + cnt), D
