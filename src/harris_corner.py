import cv2
import matplotlib.pyplot as plt
import numpy as np

from .sobel_edge import gradients
from .utils import convolve2d, gaussian_kernel, imshow, save_figure, to_uint8


def harris_response(gray, window_size=5, k=0.04, pre_sigma=1.0, win_sigma=None):
    g = np.asarray(gray, dtype=np.float64)
    smoothed = convolve2d(g, gaussian_kernel(3, pre_sigma))

    ix, iy = gradients(smoothed)
    ixx, iyy, ixy = ix * ix, iy * iy, ix * iy

    if win_sigma is None:
        win_sigma = max(window_size / 3.0, 0.8)
    window = gaussian_kernel(window_size, win_sigma)
    sxx = convolve2d(ixx, window)
    syy = convolve2d(iyy, window)
    sxy = convolve2d(ixy, window)

    det_m = sxx * syy - sxy * sxy
    trace_m = sxx + syy
    response = det_m - k * trace_m ** 2

    return response, {"ix": ix, "iy": iy, "sxx": sxx, "syy": syy,
                      "sxy": sxy, "det": det_m, "trace": trace_m,
                      "win_sigma": win_sigma}


def local_max_nms(response, size=3, threshold_ratio=0.01):
    thresh = threshold_ratio * response.max()
    candidate = response > thresh

    half = size // 2
    p = np.pad(response, half, mode="constant", constant_values=-np.inf)
    h, w = response.shape
    is_max = np.ones_like(response, dtype=bool)
    for i in range(2 * half + 1):
        for j in range(2 * half + 1):
            if i == half and j == half:
                continue
            is_max &= response >= p[i:i + h, j:j + w]

    corners = candidate & is_max
    ys, xs = np.nonzero(corners)
    return np.column_stack([xs, ys]), thresh


def draw_corners(color, points, radius=3, thickness=1):
    out = color.copy()
    for x, y in points:
        cv2.circle(out, (int(x), int(y)), radius, (0, 0, 255), thickness)
    return out


def run(color, gray, outdir, window_size=5, k=0.04, threshold_ratio=0.01, tag="03",
        nms_size=7):
    print("\n=== 3. Harris ===")
    response, mid = harris_response(gray, window_size=window_size, k=k)
    points, thresh = local_max_nms(response, size=nms_size, threshold_ratio=threshold_ratio)
    print(f"  window {window_size}x{window_size} (sigma={mid['win_sigma']:.2f}), "
          f"T={thresh:.3e}, corners={len(points)}")

    resp_cv = cv2.cornerHarris(np.float32(gray), blockSize=window_size, ksize=3, k=k)
    cv_count = int((resp_cv > threshold_ratio * resp_cv.max()).sum())
    print(f"  cv2.cornerHarris above threshold: {cv_count} px (no NMS)")

    marked = draw_corners(color, points, radius=4, thickness=2)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9.6))
    imshow(axes[0, 0], color, "① 原图")
    imshow(axes[0, 1], to_uint8(mid["ix"] ** 2 + mid["iy"] ** 2),
           "② 梯度能量 Ix²+Iy²")
    imshow(axes[1, 0], to_uint8(np.maximum(response, 0)),
           "③ Harris 响应 R（取正值显示）")
    imshow(axes[1, 1], marked, f"④ 角点检测结果（{len(points)} 个，红圈）")
    fig.tight_layout()
    save_figure(fig, f"{outdir}/{tag}_harris_result.png")
    cv2.imwrite(f"{outdir}/{tag}_harris_corners.png", marked)

    sizes = [3, 5, 7, 9, 13, 17]
    results = []
    for s in sizes:
        r, m = harris_response(gray, window_size=s, k=k)
        pts, _ = local_max_nms(r, size=nms_size, threshold_ratio=threshold_ratio)
        results.append((s, m["win_sigma"], len(pts), r))
        print(f"  window {s:>2} sigma={m['win_sigma']:.2f} -> {len(pts):>4} corners")

    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.6))
    for idx, (s, sg, cnt, r) in enumerate(results):
        ax = axes[idx // 3, idx % 3]
        pts, _ = local_max_nms(r, size=nms_size, threshold_ratio=threshold_ratio)
        ax.imshow(cv2.cvtColor(draw_corners(color, pts, radius=4, thickness=2),
                               cv2.COLOR_BGR2RGB))
        ax.set_title(f"窗口 {s}×{s} (σ={sg:.2f})：{cnt} 个角点", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"窗口大小对角点检测的影响（NMS={nms_size}）", fontsize=13)
    fig.tight_layout()
    save_figure(fig, f"{outdir}/{tag}_harris_window_compare.png")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    labels = [f"{s}×{s}" for s, _, _, _ in results]
    counts = [c for _, _, c, _ in results]
    bars = ax.bar(labels, counts, color="#378ADD", width=0.6)
    for bar, c in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, c + 1, str(c),
                ha="center", fontsize=10, color="#22314a")
    ax.set_xlabel("积分窗口大小")
    ax.set_ylabel("检出角点数")
    ax.set_title("角点数随窗口大小的变化", fontsize=11)
    ax.set_ylim(0, max(counts) * 1.15)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    save_figure(fig, f"{outdir}/{tag}_harris_window_curve.png")

    return {"points": points, "response": response, "sweep": results}
