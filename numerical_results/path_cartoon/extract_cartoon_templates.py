"""Extract closed contours from Graph_abstract_XDEM.pdf as cartoon path templates."""

from __future__ import annotations

from pathlib import Path

import cv2
import fitz
import numpy as np

ROOT = Path(__file__).resolve().parent
PDF_PATH = ROOT / "Graph_abstract_XDEM.pdf"
OUT_PATH = ROOT / "cartoon_path_templates.npz"


def render_pdf(pdf_path, zoom=2.0):
    document = fitz.open(pdf_path)
    page = document[0]
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom))
    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
        pixmap.height, pixmap.width, pixmap.n
    )
    if pixmap.n == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2GRAY)
    elif pixmap.n == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image


def extract_templates(image, max_templates=240):
    height, width = image.shape
    crop = image[
        int(0.08 * height) : int(0.92 * height),
        int(0.04 * width) : int(0.96 * width),
    ]
    _, binary = cv2.threshold(crop, 200, 255, cv2.THRESH_BINARY_INV)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    crop_area = float(crop.shape[0] * crop.shape[1])
    templates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if area < 8000 or area > 0.15 * crop_area or perimeter < 1e-6:
            continue
        approx = cv2.approxPolyDP(contour, 0.008 * perimeter, True).reshape(-1, 2)
        if len(approx) < 8:
            continue
        points = approx.astype(np.float64)
        points -= points.mean(axis=0)
        scale = np.max(np.linalg.norm(points, axis=1))
        if scale < 1e-8:
            continue
        points /= scale
        # Force counter-clockwise orientation.
        shoe = np.sum(points[:-1, 0] * points[1:, 1] - points[1:, 0] * points[:-1, 1])
        if shoe < 0.0:
            points = points[::-1].copy()
        templates.append((area, points))
    templates.sort(key=lambda item: -item[0])
    return [points for _, points in templates[:max_templates]]


def main():
    image = render_pdf(PDF_PATH)
    templates = extract_templates(image)
    payload = {"t{:04d}".format(index): points for index, points in enumerate(templates)}
    np.savez_compressed(OUT_PATH, **payload)
    print("Saved {} templates to {}".format(len(templates), OUT_PATH))


if __name__ == "__main__":
    main()
