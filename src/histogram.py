import cv2
import matplotlib.pyplot as plt
import numpy as np

from .utils import imshow, save_figure


def histogram_equalization(gray):
    g = np.asarray(gray, dtype=np.uint8)
    h, w = g.shape
    total = h * w

    hist = np.bincount(g.ravel(), minlength=256).astype(np.float64)
    cdf = hist.cumsum()

    cdf_nonzero = cdf[cdf > 0]
    cdf_min = cdf_nonzero[0] if cdf_nonzero.size else 0.0
    if total - cdf_min <= 0:
        lut = np.arange(256, dtype=np.uint8)
    else:
        lut = np.round((cdf - cdf_min) / (total - cdf_min) * 255.0)
        lut = np.clip(lut, 0, 255).astype(np.uint8)

    equalized = lut[g]
    hist_eq = np.bincount(equalized.ravel(), minlength=256)
    return equalized, hist, hist_eq, lut, cdf


def run(color, gray, outdir, tag="04"):
    print("\n=== 4. Histogram equalization ===")
    equalized, hist, hist_eq, lut, cdf = histogram_equalization(gray)

    before_std = float(gray.std())
    after_std = float(equalized.std())
    print(f"  std: {before_std:.2f} -> {after_std:.2f}")

    ref = cv2.equalizeHist(gray)
    print(f"  mean abs diff vs cv2.equalizeHist: "
          f"{np.abs(equalized.astype(int) - ref.astype(int)).mean():.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9))
    imshow(axes[0, 0], gray, "① 原图（灰度）")
    axes[0, 1].plot(hist, color="#888780")
    axes[0, 1].set_title("② 原图直方图", fontsize=11)
    axes[0, 1].set_xlabel("灰度值")
    axes[0, 1].set_ylabel("像素数")
    axes[0, 1].set_xlim(0, 255)
    imshow(axes[1, 0], equalized, "③ 均衡化后")
    axes[1, 1].plot(hist_eq, color="#378ADD")
    axes[1, 1].set_title("④ 均衡化后直方图（分布被拉开）", fontsize=11)
    axes[1, 1].set_xlabel("灰度值")
    axes[1, 1].set_ylabel("像素数")
    axes[1, 1].set_xlim(0, 255)
    fig.tight_layout()
    save_figure(fig, f"{outdir}/{tag}_hist_eq.png")

    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.plot(cdf / cdf.max() * 255, color="#888780", label="归一化 CDF")
    ax.plot(lut, color="#378ADD", label="映射表 LUT")
    ax.set_xlabel("输入灰度")
    ax.set_ylabel("输出灰度")
    ax.set_title("直方图均衡化的映射函数", fontsize=12)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, f"{outdir}/{tag}_hist_mapping.png")

    cv2.imwrite(f"{outdir}/{tag}_hist_eq_result.png", equalized)
    return {"equalized": equalized, "before_std": before_std, "after_std": after_std}
