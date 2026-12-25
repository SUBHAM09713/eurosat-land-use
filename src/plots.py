"""Charts for the README."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data import CLASSES


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=0.3)


def make_all(m, cells_path, out):
    out.mkdir(exist_ok=True)
    names = list(m["results"]["random"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    yy = np.arange(len(names))
    r = [m["results"]["random"][n]["accuracy"] * 100 for n in names]
    s = [m["results"]["spatial"][n]["accuracy"] * 100 for n in names]
    ax.barh(yy + 0.2, r, 0.4, color="#b0c4de", label="random split (neighbouring patches in train)")
    ax.barh(yy - 0.2, s, 0.4, color="#2e6fdb", label="spatial split (unseen regions)")
    for i in range(len(names)):
        ax.text(r[i] + 0.3, yy[i] + 0.2, f"{r[i]:.1f}", va="center", fontsize=8)
        ax.text(s[i] + 0.3, yy[i] - 0.2, f"{s[i]:.1f}", va="center", fontsize=8)
    ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=8.5); ax.invert_yaxis()
    lo = min(r + s)
    ax.set_xlim(max(0, lo - 10), 101); ax.set_xlabel("test accuracy (%)")
    ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2); _style(ax)
    fig.tight_layout(); fig.savefig(out / "random_vs_spatial.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 2.8))
    bi = m["band_importance"]
    keys = sorted(bi, key=lambda k: bi[k])
    ax.barh(keys, [bi[k] * 100 for k in keys], color="#2f9e6e")
    ax.set_xlabel("accuracy lost when the band group is scrambled (points)"); _style(ax)
    fig.tight_layout(); fig.savefig(out / "band_importance.png", dpi=150); plt.close(fig)

    z = np.load(cells_path)
    fig, ax = plt.subplots(figsize=(6, 5))
    te = np.zeros(len(z["lon"]), bool); te[z["test_spatial"]] = True
    ax.scatter(z["lon"][~te], z["lat"][~te], s=1, c="#b0c4de", label="train / val regions")
    ax.scatter(z["lon"][te], z["lat"][te], s=1, c="#d9481f", label="test regions")
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.legend(markerscale=8, frameon=False, fontsize=8)
    ax.set_title("Spatial split: whole 0.5° cells held out", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "split_map.png", dpi=150); plt.close(fig)

    cm = np.array(m["confusion"], float)
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10)); ax.set_xticklabels(CLASSES, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(10)); ax.set_yticklabels(CLASSES, fontsize=8)
    for i in range(10):
        for j in range(10):
            if cmn[i, j] >= 0.01:
                ax.text(j, i, f"{cmn[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{m['best_spatial_model']}, spatial test set (%)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "confusion_spatial.png", dpi=150); plt.close(fig)
