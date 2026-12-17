"""
cps 843 final project - figures, tables and the downstream edge-detection test
reads results.json and outputs.npz written by run_experiments.py and eval_dncnn.py
"""
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import denoise_lib as L

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 8,
                     "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})
FIG = "figures/"
ORDER = ["Gaussian", "Median", "Adaptive median", "Bilateral", "TV", "NLM", "DCT-OMP", "K-SVD", "BM3D", "DnCNN"]
SHORT = {"Adaptive median": "AMF"}
R = json.load(open("results.json"))
O = np.load("outputs.npz")
METHODS = [m for m in ORDER if m in R["methods"]]
KEYS = ["gauss_10", "gauss_25", "gauss_50", "sp_0.05", "sp_0.2"]


def img(key):
    return O[key].astype(np.float64) / 255.0


def mean_std(key, m, metric):
    v = np.array(R["test"][key][m][metric])
    return v.mean(), v.std()


# =============================================================================
# tables (printed as latex rows)
# =============================================================================
def latex_tables():
    print("% table: psnr / ssim on the 9 test images")
    for m in ["Noisy"] + METHODS:
        cells = []
        for key in KEYS:
            p, _ = mean_std(key, m, "psnr")
            s, _ = mean_std(key, m, "ssim")
            cells.append((p, s))
        print(m, " & ".join("%.2f / %.3f" % c for c in cells))
    print("\n% best per column")
    for key in KEYS:
        ps = {m: mean_std(key, m, "psnr")[0] for m in METHODS}
        ss = {m: mean_std(key, m, "ssim")[0] for m in METHODS}
        print(key, "best psnr", max(ps, key=ps.get), "%.2f" % max(ps.values()),
              "| best ssim", max(ss, key=ss.get), "%.3f" % max(ss.values()))
    print("\n% per-image psnr at sigma = 25 (wins and gap to bm3d)")
    names = R["test_images"]
    for ii, n in enumerate(names):
        row = {m: R["test"]["gauss_25"][m]["psnr"][ii] for m in METHODS}
        best = max(row, key=row.get)
        print("%-20s best %-8s %.2f | ksvd %.2f nlm %.2f bm3d %.2f dncnn %s" % (
            n, best, row[best], row["K-SVD"], row["NLM"], row["BM3D"],
            "%.2f" % row["DnCNN"] if "DnCNN" in row else "-"))
    print("\n% std of psnr across test images, sigma = 25")
    for m in METHODS:
        print("%-16s mean %.2f std %.2f  time %.3f s" % (m, *mean_std("gauss_25", m, "psnr"),
                                                       np.mean(R["test"]["gauss_25"][m]["time"])))
    print("\n% chosen parameters")
    for key in KEYS:
        print(key, R["params"][key])
    print("\n% own photos (sigma = 25)")
    for m in ["Noisy"] + METHODS:
        if m in R["photos"] and R["photos"][m]["psnr"]:
            print("%-16s %.2f / %.3f" % (m, np.mean(R["photos"][m]["psnr"]), np.mean(R["photos"][m]["ssim"])))


# =============================================================================
# downstream test: canny edges on the denoised image vs. canny edges on the clean image
# =============================================================================
def canny(u8):
    return cv2.Canny(cv2.GaussianBlur(u8, (5, 5), 1.0), 40, 100, L2gradient=True) > 0


def edge_f1(ref, est, tol=2):
    """precision / recall with a small position tolerance (distance transform), then f1."""
    if est.sum() == 0 or ref.sum() == 0:
        return 0.0
    d_ref = cv2.distanceTransform((~ref).astype(np.uint8), cv2.DIST_L2, 3)
    d_est = cv2.distanceTransform((~est).astype(np.uint8), cv2.DIST_L2, 3)
    precision = (d_ref[est] <= tol).mean()
    recall = (d_est[ref] <= tol).mean()
    return 2 * precision * recall / (precision + recall + 1e-12)


def edge_study():
    out = {}
    for key in ["gauss_25", "sp_0.2"]:
        out[key] = {}
        for m in ["Noisy"] + METHODS:
            f = [edge_f1(canny(O["clean|%d" % i]), canny(O["%s|%d|%s" % (key, i, m)]))
                 for i in range(len(R["test_images"]))]
            out[key][m] = f
            print("edges %-9s %-16s F1 %.3f" % (key, m, np.mean(f)))
    json.dump(out, open("edges.json", "w"), indent=1)
    return out


# =============================================================================
# figures
# =============================================================================
def fig_curves():
    """psnr and ssim against the gaussian noise level."""
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 2.35))
    sig = [10, 25, 50]
    styles = {"Gaussian": ("#9e9e9e", "o", "--"), "Median": ("#795548", "v", "--"),
              "Bilateral": ("#8bc34a", "s", "--"), "TV": ("#2e7d32", "D", "-"),
              "NLM": ("#f9a825", "^", "-"), "DCT-OMP": ("#ce93d8", "x", ":"),
              "K-SVD": ("#7b1fa2", "P", "-"), "BM3D": ("#c62828", "*", "-"), "DnCNN": ("#1565c0", "h", "-")}
    for ax, metric in zip(axes, ["psnr", "ssim"]):
        for m, (c, mk, ls) in styles.items():
            if m not in METHODS:
                continue
            v = [mean_std("gauss_%d" % s, m, metric)[0] for s in sig]
            ax.plot(sig, v, ls, color=c, marker=mk, ms=3.2, lw=1, label=m)
        noisy = [mean_std("gauss_%d" % s, "Noisy", metric)[0] for s in sig]
        ax.plot(sig, noisy, ":", color="black", lw=0.8, label="Noisy")
        ax.set_xticks(sig)
        ax.set_xlabel("noise level $\\sigma$")
        ax.set_ylabel("PSNR (dB)" if metric == "psnr" else "SSIM")
        ax.grid(alpha=0.3)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, handlelength=1.8, fontsize=5.8,
               columnspacing=0.9)
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.17, 1, 1))
    fig.savefig(FIG + "fig_curves.pdf")


def fig_time():
    """quality versus run time at sigma = 25."""
    fig, ax = plt.subplots(figsize=(3.5, 1.9))
    for m in METHODS:
        if m == "Adaptive median":
            continue
        t = max(np.mean(R["test"]["gauss_25"][m]["time"]), 1e-4)
        p = mean_std("gauss_25", m, "psnr")[0]
        ax.scatter(t, p, s=16, color="#1565c0" if m == "DnCNN" else "#333333", zorder=3)
        off = (4, -7) if m == "DnCNN" else (3, 2)
        ax.annotate(m, (t, p), textcoords="offset points",
                    xytext=off, fontsize=6, color="#1565c0" if m == "DnCNN" else "black")
    ax.set_xscale("log")
    ax.margins(x=0.08, y=0.14)
    ax.set_xlabel("run time per 256$\\times$256 image (s, log scale, CPU)")
    ax.set_ylabel("PSNR (dB) at $\\sigma$ = 25")
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG + "fig_time.pdf")


def crop_grid(key, ii, methods, box, name, ncol, width=7.16, title_fs=7):
    """side-by-side crops of the clean, noisy and denoised images."""
    y0, y1, x0, x1 = box
    panels = [("Clean", img("clean|%d" % ii))]
    for m in ["Noisy"] + methods:
        o = img("%s|%d|%s" % (key, ii, m))
        lab = m if m == "Noisy" else "%s %.2f dB" % (SHORT.get(m, m), R["test"][key][m]["psnr"][ii])
        if m == "Noisy":
            lab = "Noisy %.2f dB" % R["test"][key]["Noisy"]["psnr"][ii]
        panels.append((lab, o))
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, width / ncol * nrow * 1.08 + 0.18))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, (lab, im) in zip(np.ravel(axes), panels):
        ax.imshow(im[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(lab, fontsize=title_fs, pad=2)
    fig.tight_layout(pad=0.15, w_pad=0.2, h_pad=0.35)
    fig.savefig(FIG + name, dpi=300)


def fig_dictionary():
    """dct starting dictionary vs. the k-svd dictionary learned from a noisy image."""
    rng = np.random.default_rng(7)
    clean = L.load_sk("brick.png")
    noisy = L.add_gaussian(clean, 25, rng)
    _, D = L.sparse_denoise(noisy, 25, learn=True)
    D0 = L.dct_dictionary()

    def tile(D):
        p, k = 8, 16
        out = np.ones((k * (p + 1) + 1, k * (p + 1) + 1))
        for i in range(D.shape[1]):
            a = D[:, i].reshape(p, p)
            a = (a - a.min()) / (a.max() - a.min() + 1e-12)
            r, c = divmod(i, k)
            out[1 + r * (p + 1):1 + r * (p + 1) + p, 1 + c * (p + 1):1 + c * (p + 1) + p] = a
        return out
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.42))
    axes[0].imshow(clean[64:192, 64:192], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Brick (crop)", fontsize=7, pad=2)
    axes[1].imshow(tile(D0), cmap="gray", interpolation="nearest")
    axes[1].set_title("DCT start (256 atoms)", fontsize=7, pad=2)
    axes[2].imshow(tile(D), cmap="gray", interpolation="nearest")
    axes[2].set_title("K-SVD, $\\sigma$ = 25", fontsize=7, pad=2)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(pad=0.15, w_pad=0.3)
    fig.savefig(FIG + "fig_dictionary.pdf", dpi=300)


def fig_edges():
    """canny edge maps after denoising (sigma = 25)."""
    ii = R["test_images"].index("camera.png")
    ms = ["Noisy", "Gaussian", "TV", "NLM", "BM3D", "DnCNN" if "DnCNN" in METHODS else "K-SVD"]
    E = json.load(open("edges.json"))["gauss_25"]
    fig, axes = plt.subplots(1, 7, figsize=(7.16, 1.38))
    ref = canny(O["clean|%d" % ii])
    axes[0].imshow(~ref, cmap="gray")
    axes[0].set_title("Clean edges", fontsize=7, pad=2)
    for ax, m in zip(axes[1:], ms):
        e = canny(O["gauss_25|%d|%s" % (ii, m)])
        ax.imshow(~e, cmap="gray")
        ax.set_title("%s F1 %.2f" % (m, E[m][ii]), fontsize=7, pad=2)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(pad=0.1, w_pad=0.15)
    fig.savefig(FIG + "fig_edges.pdf", dpi=300)


def fig_photo(ii=7, box=(40, 200, 0, 160)):
    """one of my own photos at sigma = 25."""
    y0, y1, x0, x1 = box
    ms = ["Noisy", "TV", "NLM", "K-SVD", "BM3D"] + (["DnCNN"] if "DnCNN" in METHODS else [])
    fig, axes = plt.subplots(1, len(ms) + 1, figsize=(7.16, 1.52))
    axes[0].imshow(img("photo|%d|Clean" % ii)[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("Own photo (clean)", fontsize=7, pad=2)
    for ax, m in zip(axes[1:], ms):
        ax.imshow(img("photo|%d|%s" % (ii, m))[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=1)
        ax.set_title("%s %.2f dB" % (m, R["photos"][m]["psnr"][ii]), fontsize=7, pad=2)
    for ax in axes:
        ax.axis("off")
    fig.tight_layout(pad=0.1, w_pad=0.15)
    fig.savefig(FIG + "fig_photo.pdf", dpi=300)


# =============================================================================
# latex tables written straight from the results (no hand copying)
# =============================================================================
def write_latex_tables():
    T = "report/"
    cols = ["gauss_10", "gauss_25", "gauss_50", "sp_0.05", "sp_0.2"]
    names = {"Adaptive median": "Adaptive median (AMF)", "TV": "Total variation (TV)", "NLM": "Non-local means",
             "DCT-OMP": "DCT-OMP (fixed dict.)", "K-SVD": "K-SVD (learned dict.)"}
    best_p = {k: max(METHODS, key=lambda m: mean_std(k, m, "psnr")[0]) for k in cols}
    best_s = {k: max(METHODS, key=lambda m: mean_std(k, m, "ssim")[0]) for k in cols}
    second_p = {k: sorted(METHODS, key=lambda m: -mean_std(k, m, "psnr")[0])[1] for k in cols}
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Mean PSNR (dB) / SSIM on the nine test images. Best result per column in bold, second-best PSNR underlined.}",
             r"\label{tab:main}", r"\footnotesize", r"\setlength{\tabcolsep}{5pt}",
             r"\begin{tabular}{llccccc}", r"\toprule",
             r" & & \multicolumn{3}{c}{Gaussian noise} & \multicolumn{2}{c}{Salt-and-pepper noise} \\",
             r"\cmidrule(lr){3-5}\cmidrule(lr){6-7}",
             r"Family & Method & $\sigma=10$ & $\sigma=25$ & $\sigma=50$ & $p=5\%$ & $p=20\%$ \\", r"\midrule"]
    fam = {"Gaussian": "Local", "Median": "", "Adaptive median": "", "Bilateral": "Edge-pres.", "TV": "",
           "NLM": "Non-local", "BM3D": "", "DCT-OMP": "Sparse", "K-SVD": "", "DnCNN": "CNN"}
    order = ["Gaussian", "Median", "Adaptive median", "Bilateral", "TV", "NLM", "BM3D", "DCT-OMP", "K-SVD", "DnCNN"]
    lines.append(r" & Noisy input & " + " & ".join("%.2f / %.3f" % (mean_std(k, "Noisy", "psnr")[0],
                                                                   mean_std(k, "Noisy", "ssim")[0]) for k in cols) + r" \\")
    lines.append(r"\midrule")
    for m in order:
        if m not in METHODS:
            continue
        if fam[m] and m != "Gaussian":
            lines.append(r"\midrule")
        cells = []
        for k in cols:
            p, s = mean_std(k, m, "psnr")[0], mean_std(k, m, "ssim")[0]
            ps = "%.2f" % p
            ps = r"\textbf{%s}" % ps if m == best_p[k] else (r"\underline{%s}" % ps if m == second_p[k] else ps)
            ss = "%.3f" % s
            ss = r"\textbf{%s}" % ss if m == best_s[k] else ss
            cells.append(ps + " / " + ss)
        lines.append("%s & %s & %s \\\\" % (fam[m], names.get(m, m), " & ".join(cells)))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    open(T + "tab_main.tex", "w").write("\n".join(lines) + "\n")

    # tuned parameters
    P = R["params"]
    rows = [("Gaussian, $s$ (px)", lambda k: "%g" % P[k]["Gaussian"]["s_blur"]),
            ("Median, $k$", lambda k: "%d" % P[k]["Median"]["ksize"]),
            ("AMF, $S_{max}$", lambda k: "%d" % P[k]["Adaptive median"]["s_max"] + ("$^*$" if k.startswith("gauss") else "")),
            ("Bilateral, $\\sigma_r/\\sigma$, $\\sigma_s$", lambda k: "%g, %g" % (P[k]["Bilateral"]["a"], P[k]["Bilateral"]["sigma_space"])),
            ("TV, $\\lambda$", lambda k: "%g" % P[k]["TV"]["weight"]),
            ("NLM, $h/\\sigma$", lambda k: "%g" % P[k]["NLM"]["h_factor"])]
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Parameters chosen on the validation set}", r"\label{tab:params}", r"\footnotesize",
             r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lccccc}", r"\toprule",
             r"Method, parameter & $\sigma$=10 & $\sigma$=25 & $\sigma$=50 & $p$=5\% & $p$=20\% \\", r"\midrule"]
    for lab, f in rows:
        lines.append(lab + " & " + " & ".join(f(k) for k in cols) + r" \\")
    lines += [r"\bottomrule", r"\multicolumn{6}{l}{\scriptsize $^*$fixed: the AMF is only meant for impulse noise.}",
              r"\end{tabular}", r"\end{table}"]
    open(T + "tab_params.tex", "w").write("\n".join(lines) + "\n")

    # run time, own photos and edge f1 at sigma = 25
    E = json.load(open("edges.json"))
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Run time, own photos and edge F1 ($\sigma=25$ unless stated)}", r"\label{tab:extra}",
             r"\footnotesize", r"\setlength{\tabcolsep}{3.2pt}", r"\begin{tabular}{lcccc}", r"\toprule",
             r"Method & Time (s) & Own photos & Edge F1 & Edge F1 \\",
             r" & per image & PSNR / SSIM & $\sigma$=25 & $p$=20\% \\", r"\midrule"]
    best_f = max(METHODS, key=lambda m: np.mean(E["gauss_25"][m]))
    best_f2 = max(METHODS, key=lambda m: np.mean(E["sp_0.2"][m]))
    ph_methods = [m for m in METHODS if m in R["photos"] and R["photos"][m]["psnr"]]
    best_ph = max(ph_methods, key=lambda m: np.mean(R["photos"][m]["psnr"]))
    lines.append(r"Noisy input & -- & %.2f / %.3f & %.3f & %.3f \\" % (
        np.mean(R["photos"]["Noisy"]["psnr"]), np.mean(R["photos"]["Noisy"]["ssim"]),
        np.mean(E["gauss_25"]["Noisy"]), np.mean(E["sp_0.2"]["Noisy"])))
    for m in order:
        if m not in METHODS:
            continue
        t = np.mean(R["test"]["gauss_25"][m]["time"])
        ts = "$<$0.001" if t < 0.001 else ("%.3f" % t if t < 0.1 else "%.2f" % t)
        if m in ph_methods:
            ph = "%.2f / %.3f" % (np.mean(R["photos"][m]["psnr"]), np.mean(R["photos"][m]["ssim"]))
            ph = r"\textbf{%s}" % ph if m == best_ph else ph
        else:
            ph = "--"
        f1 = "%.3f" % np.mean(E["gauss_25"][m])
        f1 = r"\textbf{%s}" % f1 if m == best_f else f1
        f2 = "%.3f" % np.mean(E["sp_0.2"][m])
        f2 = r"\textbf{%s}" % f2 if m == best_f2 else f2
        lines.append("%s & %s & %s & %s & %s \\\\" % (m if m != "Adaptive median" else "AMF", ts, ph, f1, f2))
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    open(T + "tab_extra.tex", "w").write("\n".join(lines) + "\n")
    print("latex tables written")


if __name__ == "__main__":
    latex_tables()
    edge_study()
    write_latex_tables()
    fig_curves()
    fig_time()
    fig_dictionary()
    fig_edges()
    fig_photo()
    ii = R["test_images"].index("astronaut.png")
    gm = [m for m in ["Gaussian", "TV", "NLM", "K-SVD", "BM3D", "DnCNN"] if m in METHODS]
    crop_grid("gauss_25", ii, gm, (20, 148, 70, 198), "fig_gauss25.pdf", 8, title_fs=6.3)
    crop_grid("sp_0.2", R["test_images"].index("camera.png"),
              ["Median", "Adaptive median", "NLM", "BM3D"] + (["DnCNN"] if "DnCNN" in METHODS else []),
              (20, 148, 60, 188), "fig_sp20.pdf", 7, title_fs=6.3)
    print("figures done")
