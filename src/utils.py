import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def setup_matplotlib():
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "WenQuanYi Zen Hei",
        "SimHei",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["savefig.facecolor"] = "white"


def load_color(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return img, cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def bgr_to_rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def to_uint8(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.min()
    peak = x.max()
    if peak <= 1e-12:
        return np.zeros(x.shape, dtype=np.uint8)
    return np.clip(x / peak * 255.0, 0, 255).astype(np.uint8)


def gaussian_kernel(size=5, sigma=None):
    if size % 2 == 0:
        raise ValueError("size must be odd")
    if sigma is None:
        sigma = 0.3 * ((size - 1) * 0.5 - 1) + 0.8
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / (2.0 * sigma ** 2))
    return kernel / kernel.sum()


def convolve2d(image, kernel, mode="reflect"):
    image = np.asarray(image, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    kh, kw = kernel.shape
    if kh % 2 == 0 or kw % 2 == 0:
        raise ValueError("kernel size must be odd")
    ph, pw = kh // 2, kw // 2
    padded = np.pad(image, ((ph, ph), (pw, pw)), mode=mode)
    h, w = image.shape
    out = np.zeros((h, w), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            weight = kernel[i, j]
            if abs(weight) < 1e-12:
                continue
            out += weight * padded[i:i + h, j:j + w]
    return out


def save_figure(fig, path, dpi=130):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def imshow(ax, img, title, cmap=None, vmin=None, vmax=None):
    if img.ndim == 3:
        ax.imshow(bgr_to_rgb(img))
    else:
        if vmin is None and vmax is None and np.asarray(img).dtype == np.uint8:
            vmin, vmax = 0, 255
        ax.imshow(img, cmap=cmap or "gray", vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=11)
    ax.set_xticks([])
    ax.set_yticks([])
