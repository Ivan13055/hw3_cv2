# homework3

RoboCup 视觉培训 homework3：Sobel、Canny、Harris、直方图均衡四个算法的手写实现。
卷积是自己用 numpy 写的（`src/utils.py` 里的 `convolve2d`），OpenCV 只用来读图、转灰度，
以及和手写结果做对照。

环境：Ubuntu 22.04，Python 3.10，numpy、opencv-python、matplotlib。

## 运行

```bash
cd hw3_edge_corner
python3 main.py
```

结果图都在 `output/` 里。也可以换图：`python3 main.py --image images/xxx.jpg`。
`images/chessboard.png` 和 `images/lena_lowcontrast.png` 如果不存在会自动生成。

## 文件说明

- `main.py`：入口，依次跑四个算法
- `src/utils.py`：手动卷积、高斯核、画图小工具
- `src/sobel_edge.py`：作业 1
- `src/canny_edge.py`：作业 2
- `src/harris_corner.py`：作业 3
- `src/histogram.py`：作业 4
- `output/`：所有结果图

## 1. Sobel

用两个 3×3 的 Sobel 核分别卷积得到 Gx、Gy，再算幅值 `sqrt(Gx²+Gy²)` 和方向
`atan2(Gy, Gx)`。结果在 `01_sobel.png`，包括原图、Gx、Gy、幅值、方向和幅值直方图。

和 `cv2.Sobel` 对了一下，Gx、Gy 的最大差值都是 0。

## 2. Canny

按课件的四步写：

1. 高斯滤波，σ=1.4，核大小 9
2. Sobel 求梯度幅值和方向
3. 非极大值抑制：角度分到 0/45/90/135 四个方向，沿梯度方向只留局部最大
4. 双阈值（高 0.15×峰值，低 0.05×峰值）+ 8 邻域连通，弱边缘连到强边缘才保留

`02_canny_steps.png` 是每一步的中间结果（滤波、梯度、NMS、阈值、最终边缘）。
`02_canny_sigma_compare.png` 是 σ 取 0.6、1.0、1.4、2.2 的对比，σ 越大细节边缘越少。
`02_canny_vs_opencv.png` 是和自己跑的 `cv2.Canny` 对比。

和 `cv2.Canny` 比的时候发现两边梯度幅值的算法不一样（OpenCV 用 L1），阈值不能直接照搬，
所以对 cv2 的阈值试了一组，取最接近的 (20, 60)，IoU 大概 0.72。

## 3. Harris

按课件步骤：小方差高斯平滑 → 求 Ix、Iy → 算 Ix²、Iy²、Ix·Iy → 用窗口对应的高斯核
积分得到 Sxx、Syy、Sxy → 每个像素构造矩阵 M → `R = det(M) - 0.04·trace(M)²` →
阈值筛选 → 7×7 局部极大值抑制。

`03_chess_harris_result.png` 和 `03_lena_harris_result.png` 是结果，红圈是角点。

窗口大小的影响：把积分窗口从 3×3 换到 17×17，其他参数不变，角点数如下

| 窗口 | 3×3 | 5×5 | 7×7 | 9×9 | 13×13 | 17×17 |
|---|---|---|---|---|---|---|
| 棋盘格 | 68 | 74 | 71 | 68 | 68 | 68 |
| lena | 75 | 61 | 61 | 61 | 48 | 38 |

- 窗口越大，角点越少。窗口大相当于在更大的邻域里做平均，响应 R 被平滑，
  一些弱的角点就掉到阈值下面了，相邻的峰也会并到一起。lena 上从 75 降到 38 很明显。
- 窗口太小（3×3）反而角点最多，因为积分范围小，噪声和强边缘上的小波动也能形成局部最大，
  位置不太稳。
- 棋盘格这种角点结构很典型，R 的峰值很高，窗口从 3 加到 17 数量基本不变（68 到 74），
  只是定位稍微粗一点。
- 另外 NMS 的窗口不能太小，用 3×3 的时候一个角点周围会留下 2～4 个重复点（棋盘格 109 个），
  改成 7×7 之后就收敛到 74 个了。

## 4. 直方图均衡化

统计直方图，算累积分布 cdf，按 `round((cdf - cdf_min) / (N - cdf_min) * 255)` 建映射表，
再用 `lut[gray]` 查表得到结果。

`04_hist_eq.png` 是 lena 原图的结果，`04_lowcontrast_hist_eq.png` 是对一张人为压低对比度的图
（灰度 ×0.28 + 92）做均衡的结果。均衡后灰度标准差从 47.9 升到 73.6，
低对比度那张从 13.4 升到 73.6。和 `cv2.equalizeHist` 的结果完全一样（平均差 0）。

直方图会变成一根一根的竖条，因为原来的灰度被合并了，这是正常现象。
