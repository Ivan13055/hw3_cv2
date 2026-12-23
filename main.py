import argparse
import os
import sys

import cv2
import numpy as np

from src import canny_edge, harris_corner, histogram, sobel_edge
from src.utils import load_color, setup_matplotlib

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "output")
IMAGES = os.path.join(ROOT, "images")


def make_chessboard(path, cols=9, rows=6, cell=46, canvas=560, seed=7):
    rng = np.random.default_rng(seed)
    board = np.zeros((rows * cell, cols * cell), dtype=np.uint8)
    for r in range(rows):
        for c in range(cols):
            v = 232 if (r + c) % 2 == 0 else 28
            board[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = v

    bg = np.full((canvas, canvas), 90, dtype=np.uint8)
    h, w = board.shape
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [0.16 * canvas, 0.24 * canvas],
        [0.86 * canvas, 0.13 * canvas],
        [0.92 * canvas, 0.78 * canvas],
        [0.10 * canvas, 0.90 * canvas],
    ]) + rng.normal(0, 6, (4, 2)).astype(np.float32)
    matrix = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(board, matrix, (canvas, canvas),
                                 flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=90)
    mask = cv2.warpPerspective(np.full_like(board, 255), matrix, (canvas, canvas),
                               flags=cv2.INTER_NEAREST)
    img = np.where(mask > 0, warped, bg).astype(np.uint8)
    img = cv2.GaussianBlur(img, (3, 3), 0.8)
    noise = rng.normal(0, 4.0, img.shape)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(path, img)
    print(f"generated {path}")
    return path


def ensure_images(primary):
    os.makedirs(IMAGES, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    chess = os.path.join(IMAGES, "chessboard.png")
    if not os.path.exists(chess):
        make_chessboard(chess)
    low = os.path.join(IMAGES, "lena_lowcontrast.png")
    if not os.path.exists(low):
        g = cv2.imread(primary, cv2.IMREAD_GRAYSCALE)
        if g is None:
            raise FileNotFoundError(primary)
        low_c = np.clip(g.astype(np.float32) * 0.28 + 92, 0, 255).astype(np.uint8)
        cv2.imwrite(low, low_c)
        print(f"generated {low}")
    return chess, low


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=os.path.join(IMAGES, "lena.jpg"))
    parser.add_argument("--sigma", type=float, default=1.4)
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()

    setup_matplotlib()
    primary = os.path.abspath(args.image)
    if not os.path.exists(primary):
        sys.exit(f"image not found: {primary}")
    chess, low = ensure_images(primary)

    color, gray = load_color(primary)
    print(f"image: {primary}  {gray.shape[1]}x{gray.shape[0]}")

    sobel_edge.run(color, gray, OUT)
    canny_edge.run(color, gray, OUT, sigma=args.sigma)

    c_color, c_gray = load_color(chess)
    harris_corner.run(c_color, c_gray, OUT, window_size=args.window, k=0.04,
                      threshold_ratio=0.01, tag="03_chess")
    harris_corner.run(color, gray, OUT, window_size=args.window, k=0.04,
                      threshold_ratio=0.10, tag="03_lena")

    histogram.run(color, gray, OUT, tag="04")
    l_color, l_gray = load_color(low)
    histogram.run(l_color, l_gray, OUT, tag="04_lowcontrast")

    print("\ndone, results in output/")


if __name__ == "__main__":
    main()
