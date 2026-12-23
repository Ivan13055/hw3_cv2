import cv2
import matplotlib.pyplot as plt
import numpy as np

from .sobel_edge import gradients, magnitude_direction
from .utils import convolve2d, gaussian_kernel, imshow, save_figure, to_uint8


def non_max_suppression(mag, ang):
    # 把角度量化到 0/45/90/135 四个方向，沿梯度方向比较
    quant = np.zeros_like(ang)
    quant[(ang >= 22.5) & (ang < 67.5)] = 45
    quant[(ang >= 67.5) & (ang < 112.5)] = 90
    quant[(ang >= 112.5) & (ang < 157.5)] = 135

    p = np.pad(mag, 1, mode="edge")
    center = p[1:-1, 1:-1]
    keep = np.zeros_like(mag, dtype=bool)

    m = quant == 0
    keep |= m & (center >= p[1:-1, :-2]) & (center >= p[1:-1, 2:])
    m = quant == 45
    keep |= m & (center >= p[:-2, :-2]) & (center >= p[2:, 2:])
    m = quant == 90
    keep |= m & (center >= p[:-2, 1:-1]) & (center >= p[2:, 1:-1])
    m = quant == 135
    keep |= m & (center >= p[:-2, 2:]) & (center >= p[2:, :-2])

    return np.where(keep, mag, 0.0), quant


def hysteresis(strong, weak, max_iter=200):
    # 弱边缘与强边缘 8 邻域连通才保留
    edges = strong.copy()
    for _ in range(max_iter):
        p = np.pad(edges, 1, mode="constant", constant_values=False)
        neighbor = (
            p[:-2, :-2] | p[:-2, 1:-1] | p[:-2, 2:]
            | p[1:-1, :-2] | p[1:-1, 2:]
            | p[2:, :-2] | p[2:, 1:-1] | p[2:, 2:]
        )
        new_edges = edges | (neighbor & weak)
        if np.array_equal(new_edges, edges):
            break
        edges = new_edges
    return edges


def canny_manual(gray, sigma=1.4, low_ratio=0.05, high_ratio=0.15, kernel_size=None):
    g = np.asarray(gray, dtype=np.float64)

    if kernel_size is None:
        kernel_size = int(2 * round(3 * sigma) + 1)
    blurred = convolve2d(g, gaussian_kernel(kernel_size, sigma))

    gx, gy = gradients(blurred)
    mag, ang = magnitude_direction(gx, gy)

    nms, quant = non_max_suppression(mag, ang)

    peak = nms.max()
    high = high_ratio * peak
    low = low_ratio * peak
    strong = nms >= high
    weak = (nms >= low) & (nms < high)
    edges = hysteresis(strong, weak)

    return {
        "blurred": blurred,
        "gx": gx, "gy": gy,
        "mag": mag, "ang": ang,
        "nms": nms, "quant": quant,
        "strong": strong, "weak": weak,
        "edges": edges,
        "high": high, "low": low,
        "kernel_size": kernel_size,
    }


def run(color, gray, outdir, sigma=1.4, low_ratio=0.05, high_ratio=0.15):
    print("\n=== 2. Canny ===")
    r = canny_manual(gray, sigma, low_ratio, high_ratio)
    print(f"  kernel {r['kernel_size']}x{r['kernel_size']}, sigma={sigma}")
    print(f"  high={r['high']:.2f}, low={r['low']:.2f}")
    print(f"  strong={int(r['strong'].sum())}, weak={int(r['weak'].sum())}, "
          f"edges={int(r['edges'].sum())}")

    # 和 cv2.Canny 对比：两边梯度量纲不同，网格搜一组最接近的阈值
    blurred_u8 = np.clip(r["blurred"], 0, 255).astype(np.uint8)
    mine = r["edges"].astype(bool)
    best = {"iou": -1.0, "edges": None, "lo": 0, "hi": 0}
    for lo in range(20, 81, 10):
        for hi in (lo * 2, lo * 3, lo * 4):
            cand = cv2.Canny(blurred_u8, lo, hi) > 0
            iou = np.logical_and(mine, cand).sum() / max(np.logical_or(mine, cand).sum(), 1)
            if iou > best["iou"]:
                best = {"iou": float(iou), "edges": cand, "lo": lo, "hi": hi}
    print(f"  cv2.Canny({best['lo']},{best['hi']}): {int(best['edges'].sum())} px, "
          f"IoU={best['iou']:.3f}")

    fig, axes = plt.subplots(2, 3, figsize=(13.2, 8.4))
    imshow(axes[0, 0], color, "① 原图")
    imshow(axes[0, 1], to_uint8(r["blurred"]), f"② 高斯滤波 (σ={sigma})")
    imshow(axes[0, 2], to_uint8(r["mag"]), "③ 梯度幅值 |G|")
    imshow(axes[1, 0], 255 - to_uint8(r["nms"]), "④ NMS 后（细化到单像素，反白显示）")
    over = np.dstack([to_uint8(r["nms"])] * 3)
    over[r["strong"]] = (255, 60, 60)
    over[r["weak"]] = (60, 120, 255)
    imshow(axes[1, 1], over, "⑤ 双阈值：红=强边缘 蓝=弱边缘")
    imshow(axes[1, 2], 255 - r["edges"].astype(np.uint8) * 255,
           "⑥ 边缘连接后的最终结果")
    fig.tight_layout()
    save_figure(fig, f"{outdir}/02_canny_steps.png")

    cv2.imwrite(f"{outdir}/02_canny_edges.png", 255 - r["edges"].astype(np.uint8) * 255)

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.9))
    for idx, s in enumerate([0.6, 1.0, 1.4, 2.2]):
        rr = canny_manual(gray, sigma=s, low_ratio=low_ratio, high_ratio=high_ratio)
        ax = axes[idx]
        ax.imshow(255 - rr["edges"].astype(np.uint8) * 255, cmap="gray")
        ax.set_title(f"σ={s}  边缘 {int(rr['edges'].sum())} px", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("σ 对边缘检测的影响：σ 越大去噪越强，细节边缘越少", fontsize=12)
    fig.tight_layout()
    save_figure(fig, f"{outdir}/02_canny_sigma_compare.png")

    diff = np.zeros((*mine.shape, 3), dtype=np.uint8)
    diff[mine & best["edges"]] = (0, 0, 0)
    diff[mine & ~best["edges"]] = (210, 60, 60)
    diff[~mine & best["edges"]] = (60, 90, 220)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    axes[0].imshow(255 - mine.astype(np.uint8) * 255, cmap="gray")
    axes[0].set_title(f"手写 Canny（{int(mine.sum())} px）", fontsize=11)
    axes[1].imshow(255 - best["edges"].astype(np.uint8) * 255, cmap="gray")
    axes[1].set_title(f"cv2.Canny({best['lo']},{best['hi']})（{int(best['edges'].sum())} px）", fontsize=11)
    axes[2].imshow(diff)
    axes[2].set_title(f"差异图  IoU={best['iou']:.3f}", fontsize=11)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    save_figure(fig, f"{outdir}/02_canny_vs_opencv.png")

    return r
