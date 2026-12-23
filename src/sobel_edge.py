import cv2
import matplotlib.pyplot as plt
import numpy as np

from .utils import convolve2d, imshow, save_figure, to_uint8

SOBEL_X = np.array([[-1, 0, 1],
                    [-2, 0, 2],
                    [-1, 0, 1]], dtype=np.float64)
SOBEL_Y = np.array([[-1, -2, -1],
                    [0, 0, 0],
                    [1, 2, 1]], dtype=np.float64)


def gradients(gray, kernel_x=SOBEL_X, kernel_y=SOBEL_Y):
    g = np.asarray(gray, dtype=np.float64)
    return convolve2d(g, kernel_x), convolve2d(g, kernel_y)


def magnitude_direction(gx, gy):
    mag = np.hypot(gx, gy)
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    return mag, ang


def run(color, gray, outdir):
    print("\n=== 1. Sobel ===")
    gx, gy = gradients(gray)
    mag, ang = magnitude_direction(gx, gy)

    gx_cv = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy_cv = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    diff_x = float(np.abs(gx - gx_cv)[2:-2, 2:-2].max())
    diff_y = float(np.abs(gy - gy_cv)[2:-2, 2:-2].max())
    print(f"  max diff vs cv2.Sobel: Gx={diff_x:.3e}, Gy={diff_y:.3e}")

    span_x = np.percentile(np.abs(gx), 99)
    span_y = np.percentile(np.abs(gy), 99)
    ang_show = np.ma.masked_where(mag < 0.05 * mag.max(), ang)

    fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
    imshow(axes[0, 0], color, "原图")
    imshow(axes[0, 1], gx, "Gx（水平方向梯度，红正蓝负）", cmap="RdBu_r",
           vmin=-span_x, vmax=span_x)
    imshow(axes[0, 2], gy, "Gy（垂直方向梯度，红正蓝负）", cmap="RdBu_r",
           vmin=-span_y, vmax=span_y)
    imshow(axes[1, 0], to_uint8(mag), "梯度幅值 |G|")
    cmap = plt.get_cmap("hsv").copy()
    cmap.set_bad("white")
    im = axes[1, 1].imshow(ang_show, cmap=cmap, vmin=0, vmax=180)
    axes[1, 1].set_title("梯度方向 θ（0-180°，仅显示强梯度处）", fontsize=11)
    axes[1, 1].set_xticks([])
    axes[1, 1].set_yticks([])
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.02)
    axes[1, 2].hist(mag.ravel(), bins=64, color="#378ADD")
    axes[1, 2].set_title("梯度幅值直方图", fontsize=11)
    axes[1, 2].set_xlabel("幅值")
    axes[1, 2].set_ylabel("像素数")
    fig.tight_layout()
    save_figure(fig, f"{outdir}/01_sobel.png")

    cv2.imwrite(f"{outdir}/01_sobel_magnitude.png", to_uint8(mag))
    return {"gx": gx, "gy": gy, "mag": mag, "ang": ang}
