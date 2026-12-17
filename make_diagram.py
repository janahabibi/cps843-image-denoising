"""
cps 843 final project - pipeline diagram of the experimental framework (figure 1 of the report)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(3.5, 2.05))
ax.set_xlim(0, 100)
ax.set_ylim(-1, 40)
ax.axis("off")


def box(x, y, w, h, text, fc, fs=5.0, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=0.8",
                                fc=fc, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", shrinkA=0, shrinkB=0))


# inputs
box(1, 25, 14, 10, "Clean image $x$\n3 val. + 9 test\nimages + 10\nown photos", "#e8eef7", fs=4.7)
box(1, 6, 14, 12, "Noise model\nGaussian\n$\\sigma$ = 10, 25, 50\nSalt & pepper\n$p$ = 5%, 20%", "#fbe9e7", fs=4.8)
arrow(8, 25, 8, 18.6)
box(19, 13, 11, 10, "Noisy\nimage\n$y = x + n$", "#f3f3f3")
arrow(15.6, 12, 18.6, 16)

# method families
fam = [("Local filters\nGaussian, median,\nadaptive median", "#eef6ea", 31),
       ("Edge-preserving\nbilateral,\ntotal variation", "#eef6ea", 22.5),
       ("Non-local / patch\nNLM, BM3D", "#fff6e0", 14),
       ("Sparse & learned\nDCT-OMP, K-SVD,\nDnCNN", "#f1e8f7", 5.5)]
for text, fc, y in fam:
    box(35, y, 22, 7.2, text, fc, fs=4.9)
    arrow(30.4, 18, 34.6, y + 3.6)

# tuning
ax.text(46, 1.4, "free parameters tuned on the validation images", ha="center", fontsize=4.6)

# outputs and evaluation
box(61, 13, 12, 10, "Denoised\nimage $\\hat{x}$", "#f3f3f3")
for _, _, y in fam:
    arrow(57.4, y + 3.6, 60.6, 18)
box(78, 25, 21, 10, "Image quality\nPSNR (dB), SSIM\nrun time", "#e8eef7")
box(78, 6, 21, 12, "Downstream task\nCanny edges vs.\nclean-image edges\n(F1 score)", "#e8eef7")
arrow(73.6, 19.5, 77.6, 29)
arrow(73.6, 16.5, 77.6, 12)
ax.text(8, 37.5, "Data", ha="center", fontsize=5.6, fontweight="bold")
ax.text(46, 39, "Denoising methods (10)", ha="center", fontsize=5.6, fontweight="bold")
ax.text(88.5, 37.5, "Evaluation", ha="center", fontsize=5.6, fontweight="bold")
fig.tight_layout(pad=0.05)
fig.savefig("figures/fig1_pipeline.pdf")
fig.savefig("figures/fig1_pipeline.png", dpi=300)
