"""Convert the generated 6x4 silhouette sheet into closed load-path templates.

Also writes a 3x6 panel comparison: cartoon silhouette (left) vs actual load
path (right). Layout is 3 rows x 3 character pairs = 9 characters.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "cartoon_silhouette_sheet_v2.png"
OUTPUT_PATH = ROOT / "cartoon_generated_templates_v2.npz"
PREVIEW_PATH = ROOT / "cartoon_path_preview" / "generated_templates_v2.png"
COMPARE_PATH = (
    ROOT / "cartoon_path_preview" / "generated_templates_v2_silhouette_vs_path.png"
)

TEMPLATE_NAMES = (
    "mascot_cape",
    "mascot_princess",
    "mascot_explorer",
    "mascot_pirate",
    "mascot_wizard",
    "mascot_balloon",
    "apple",
    "banana",
    "pear",
    "strawberry",
    "pineapple",
    "cherry",
    "cat",
    "dog",
    "rabbit",
    "elephant",
    "bird",
    "fish",
    "duck",
    "bear",
    "mouse",
    "butterfly",
    "turtle",
    "dinosaur",
)

# 3x6 panels = 3 rows x 3 pairs (silhouette | load path).
COMPARE_ROWS = 3
COMPARE_PAIRS_PER_ROW = 3
COMPARE_NAMES = TEMPLATE_NAMES[: COMPARE_ROWS * COMPARE_PAIRS_PER_ROW]
LABEL_FONTSIZE = 14


def _display_name(name, augmented=False):
    """Short plot label: drop mascot_ prefix, Title Case each word."""
    label = name
    if label.startswith("mascot_"):
        label = label[len("mascot_") :]
    words = [part for part in label.replace("_", " ").split() if part]
    label = " ".join(word[:1].upper() + word[1:] for word in words)
    if augmented:
        label = "{} Aug".format(label)
    return label


def _normalize(points):
    points = np.asarray(points, dtype=np.float64)
    points -= points.mean(axis=0)
    scale = np.max(np.linalg.norm(points, axis=1))
    if scale < 1e-8:
        raise ValueError("Degenerate silhouette.")
    points /= scale
    signed_area = np.sum(
        points[:, 0] * np.roll(points[:, 1], -1)
        - np.roll(points[:, 0], -1) * points[:, 1]
    )
    if signed_area < 0.0:
        points = points[::-1].copy()
    return points


def extract_sheet(path=IMAGE_PATH):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    height, width = image.shape
    templates = {}
    for index, name in enumerate(TEMPLATE_NAMES):
        row, column = divmod(index, 6)
        x0, x1 = round(column * width / 6), round((column + 1) * width / 6)
        y0, y1 = round(row * height / 4), round((row + 1) * height / 4)
        pad_x, pad_y = round(0.025 * (x1 - x0)), round(0.025 * (y1 - y0))
        cell = image[y0 + pad_y : y1 - pad_y, x0 + pad_x : x1 - pad_x]
        mask = np.where(cell < 128, 255, 0).astype(np.uint8)
        mask = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((5, 5), dtype=np.uint8)
        )
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
        )
        if not contours:
            raise RuntimeError("No silhouette found for {!r}.".format(name))
        contour = max(contours, key=cv2.contourArea)
        perimeter = cv2.arcLength(contour, True)
        contour = cv2.approxPolyDP(contour, 0.0025 * perimeter, True)
        points = contour[:, 0, :].astype(np.float64)
        points[:, 1] *= -1.0
        templates[name] = _normalize(points)
    return templates


def _load_or_extract_templates():
    if OUTPUT_PATH.is_file():
        with np.load(OUTPUT_PATH) as handle:
            return {
                key: np.asarray(handle[key], dtype=np.float64)
                for key in handle.files
            }
    templates = extract_sheet()
    np.savez_compressed(OUTPUT_PATH, **templates)
    return templates


def _augmented_silhouette(character, seed):
    """One random dataset-style transform of a cartoon family."""
    from cartoon_paths import cartoon_control_points

    values, _ = cartoon_control_points(
        np.random.default_rng(seed),
        character=character,
        return_to_zero=True,
        keep_upright=False,
    )
    # Drop the compulsory origin bookends; keep the augmented outline.
    return np.asarray(values[1:-2], dtype=np.float64)


def _actual_load_path(character, steps=80, seed=2026, keep_upright=True):
    from cartoon_paths import cartoon_control_points
    from geometry import interpolate_control_points

    values, _ = cartoon_control_points(
        np.random.default_rng(seed),
        character=character,
        return_to_zero=True,
        keep_upright=keep_upright,
    )
    return interpolate_control_points(values, steps)


def _draw_silhouette(axis, points):
    closed = np.vstack((points, points[0]))
    axis.fill(closed[:, 0], closed[:, 1], color="#17365d")
    axis.plot(closed[:, 0], closed[:, 1], color="#081f35", lw=0.8)
    axis.set_aspect("equal")
    axis.set_xlim(-1.15, 1.15)
    axis.set_ylim(-1.15, 1.15)
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(False)


def _draw_load_path(axis, schedule):
    axis.plot(schedule[:, 0], schedule[:, 1], color="#1f4e79", lw=1.6)
    axis.plot(schedule[:, 0], schedule[:, 1], "o", color="#1f4e79", ms=2.0)
    axis.scatter(schedule[0, 0], schedule[0, 1], c="#2ca02c", s=18, zorder=3)
    axis.scatter(schedule[-1, 0], schedule[-1, 1], c="#d62728", s=18, zorder=3)
    axis.axhline(0.0, color="0.85", lw=0.5)
    axis.axvline(0.0, color="0.85", lw=0.5)
    axis.set_aspect("equal")
    limit = 1.15 * max(1.0, float(np.max(np.abs(schedule))))
    axis.set_xlim(-limit, limit)
    axis.set_ylim(-limit, limit)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(True, color="0.9", lw=0.4)


def save_filled_preview(templates, path=PREVIEW_PATH):
    """4x6 grid: rows 1-3 originals; last row = augmentations of row 3."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    base_names = list(TEMPLATE_NAMES[:18])  # three full rows
    row3_names = list(TEMPLATE_NAMES[12:18])

    fig, axes = plt.subplots(4, 6, figsize=(13.5, 9.0))
    for index, name in enumerate(base_names):
        row, column = divmod(index, 6)
        ax = axes[row, column]
        _draw_silhouette(ax, templates[name])
        ax.set_title(_display_name(name), fontsize=LABEL_FONTSIZE)
        ax.axis("off")

    for column, name in enumerate(row3_names):
        ax = axes[3, column]
        points = _augmented_silhouette(name, seed=3030 + 17 * column)
        _draw_silhouette(ax, points)
        ax.set_title(_display_name(name, augmented=True), fontsize=LABEL_FONTSIZE)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def save_silhouette_vs_path_preview(templates, path=COMPARE_PATH, names=COMPARE_NAMES):
    """3x6 panels: rows 1-2 originals; last row = augmentations of row 2 pairs."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import gridspec

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = COMPARE_ROWS
    pairs = COMPARE_PAIRS_PER_ROW
    # First two rows: 6 original families. Last row reuses row-2 families with aug.
    original_names = list(names[: pairs * 2])
    row2_names = list(names[pairs : pairs * 2])

    fig = plt.figure(figsize=(12.5, 9.0))
    outer = gridspec.GridSpec(
        rows,
        pairs * 2,
        figure=fig,
        wspace=0.18,
        hspace=0.38,
        left=0.04,
        right=0.98,
        top=0.94,
        bottom=0.05,
        width_ratios=[1.0, 1.15] * pairs,
    )

    # Rows 0-1: original silhouette | upright load path
    for index, name in enumerate(original_names):
        row, pair = divmod(index, pairs)
        ax_left = fig.add_subplot(outer[row, pair * 2])
        ax_right = fig.add_subplot(outer[row, pair * 2 + 1])
        _draw_silhouette(ax_left, templates[name])
        _draw_load_path(
            ax_right,
            _actual_load_path(name, steps=80, seed=2026 + index, keep_upright=True),
        )
        ax_left.set_title(
            _display_name(name),
            fontsize=LABEL_FONTSIZE,
            pad=8,
            x=1.05,
            ha="center",
        )

    # Last row: augmented variants of the previous row's characters
    for pair, name in enumerate(row2_names):
        ax_left = fig.add_subplot(outer[2, pair * 2])
        ax_right = fig.add_subplot(outer[2, pair * 2 + 1])
        aug_seed = 4040 + 23 * pair
        _draw_silhouette(ax_left, _augmented_silhouette(name, seed=aug_seed))
        _draw_load_path(
            ax_right,
            _actual_load_path(
                name, steps=80, seed=aug_seed, keep_upright=False
            ),
        )
        ax_left.set_title(
            _display_name(name, augmented=True),
            fontsize=LABEL_FONTSIZE,
            pad=8,
            x=1.05,
            ha="center",
        )

    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    templates = extract_sheet()
    np.savez_compressed(OUTPUT_PATH, **templates)
    save_filled_preview(templates, PREVIEW_PATH)
    save_silhouette_vs_path_preview(templates, COMPARE_PATH, COMPARE_NAMES)
    print("Saved {} templates to {}".format(len(templates), OUTPUT_PATH))
    print("Saved preview to {}".format(PREVIEW_PATH))
    print("Saved 3x6 silhouette-vs-path figure to {}".format(COMPARE_PATH))


if __name__ == "__main__":
    main()
