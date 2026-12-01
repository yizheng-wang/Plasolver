"""Mascot, fruit, and animal silhouette paths for biaxial plasticity schedules.

Closed outlines are traced as cycling paths in (ux, uy) / (Fx, Fy) space.
Shapes are hand-tuned polylines (not polar blobs) so the silhouettes stay
recognizable after mild random transforms.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np

_TEMPLATE_FILE = Path(__file__).resolve().parent / "cartoon_path_templates.npz"
_GENERATED_TEMPLATE_FILE = (
    Path(__file__).resolve().parent / "cartoon_generated_templates_v2.npz"
)

CHARACTER_NAMES = (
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
    "cherry",
    "pineapple",
    "lemon",
    "grapes",
    "watermelon",
    "cat",
    "dog",
    "rabbit",
    "fish",
    "bird",
    "duck",
    "butterfly",
    "elephant",
    "bear",
    "mouse",
    "turtle",
    "dinosaur",
    "pdf_contour",
)


def _resample_closed(points, n):
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 3:
        raise ValueError("Need at least 3 points for a closed cartoon path.")
    if not np.allclose(points[0], points[-1]):
        points = np.vstack((points, points[0]))
    segment = np.linalg.norm(np.diff(points, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(segment)))
    if cumulative[-1] <= 0.0:
        raise ValueError("Degenerate cartoon contour.")
    cumulative /= cumulative[-1]
    samples = np.linspace(0.0, 1.0, int(n), endpoint=False)
    return np.column_stack(
        [
            np.interp(samples, cumulative, points[:, 0]),
            np.interp(samples, cumulative, points[:, 1]),
        ]
    )


def _cubic(p0, p1, p2, p3, n=16):
    t = np.linspace(0.0, 1.0, int(n), endpoint=False)[:, None]
    p0, p1, p2, p3 = map(lambda p: np.asarray(p, dtype=np.float64), (p0, p1, p2, p3))
    return (
        (1 - t) ** 3 * p0
        + 3 * (1 - t) ** 2 * t * p1
        + 3 * (1 - t) * t**2 * p2
        + t**3 * p3
    )


def _polyline(*parts):
    chunks = []
    for part in parts:
        part = np.asarray(part, dtype=np.float64)
        if part.ndim == 1:
            part = part.reshape(1, 2)
        if chunks and np.allclose(chunks[-1][-1], part[0]):
            part = part[1:]
        if len(part):
            chunks.append(part)
    return np.vstack(chunks)


def _ellipse_arc(cx, cy, rx, ry, a0, a1, n=24):
    angles = np.linspace(a0, a1, int(n), endpoint=False)
    return np.column_stack((cx + rx * np.cos(angles), cy + ry * np.sin(angles)))


def _disk_union(centers, radii, n=128):
    angles = np.linspace(0.0, 2.0 * np.pi, int(n), endpoint=False)
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    points = np.zeros((len(angles), 2), dtype=np.float64)
    fallback = float(np.max(radii))
    for index, direction in enumerate(directions):
        best = -np.inf
        for center, radius in zip(centers, radii):
            center = np.asarray(center, dtype=np.float64)
            projected = float(center @ direction)
            perp2 = float(center @ center) - projected * projected
            if perp2 >= radius * radius:
                continue
            candidate = projected + np.sqrt(max(radius * radius - perp2, 0.0))
            if candidate > best:
                best = candidate
        points[index] = (best if np.isfinite(best) and best > 0 else fallback) * direction
    return points


# ---------------------------------------------------------------------------
# Fruits
# ---------------------------------------------------------------------------


def _shape_apple(rng, n=96):
    # Classic cartoon apple: round body, top cleft, small leaf.
    body = _polyline(
        _cubic((0.55, 0.15), (0.95, 0.35), (0.85, 0.95), (0.20, 1.05), 18),
        _cubic((0.20, 1.05), (0.05, 0.78), (-0.05, 0.78), (-0.20, 1.05), 10),
        _cubic((-0.20, 1.05), (-0.85, 0.95), (-0.95, 0.35), (-0.55, 0.15), 18),
        _cubic((-0.55, 0.15), (-0.80, -0.35), (-0.55, -0.95), (0.00, -1.05), 18),
        _cubic((0.00, -1.05), (0.55, -0.95), (0.80, -0.35), (0.55, 0.15), 18),
    )
    leaf = _polyline(
        _cubic((0.05, 0.92), (0.25, 1.05), (0.55, 1.15), (0.72, 0.95), 10),
        _cubic((0.72, 0.95), (0.55, 0.85), (0.28, 0.82), (0.08, 0.88), 8),
    )
    # Insert leaf near the top cleft by concatenating body + leaf bump.
    points = _polyline(
        _cubic((0.55, 0.15), (0.95, 0.35), (0.85, 0.95), (0.18, 1.02), 16),
        leaf,
        _cubic((0.05, 0.92), (-0.02, 0.72), (-0.08, 0.72), (-0.18, 1.02), 8),
        _cubic((-0.18, 1.02), (-0.85, 0.95), (-0.95, 0.35), (-0.55, 0.15), 16),
        _cubic((-0.55, 0.15), (-0.82, -0.35), (-0.55, -0.95), (0.00, -1.05), 16),
        _cubic((0.00, -1.05), (0.55, -0.95), (0.82, -0.35), (0.55, 0.15), 16),
    )
    squash = float(rng.uniform(0.92, 1.08))
    points = points * np.array([squash, 1.0 / squash])
    return _resample_closed(points, n)


def _shape_banana(rng, n=96):
    # Crescent banana, tips taper, open to the left.
    outer = _cubic((-0.15, -0.95), (0.95, -0.75), (1.05, 0.55), (0.05, 0.95), 28)
    tip_top = _cubic((0.05, 0.95), (-0.15, 1.02), (-0.35, 0.95), (-0.28, 0.78), 8)
    inner = _cubic((-0.28, 0.78), (0.45, 0.45), (0.35, -0.45), (-0.20, -0.72), 28)
    tip_bot = _cubic((-0.20, -0.72), (-0.35, -0.85), (-0.28, -0.98), (-0.15, -0.95), 8)
    points = _polyline(outer, tip_top, inner, tip_bot)
    bend = float(rng.uniform(0.90, 1.10))
    points = points * np.array([1.0, bend])
    return _resample_closed(points, n)


def _shape_pear(rng, n=90):
    points = _polyline(
        _cubic((0.20, 1.00), (0.42, 0.85), (0.48, 0.55), (0.42, 0.25), 14),
        _cubic((0.42, 0.25), (0.85, 0.05), (0.95, -0.55), (0.35, -0.95), 18),
        _cubic((0.35, -0.95), (0.00, -1.08), (-0.35, -0.95), (-0.35, -0.95), 8),
        _cubic((-0.35, -0.95), (-0.95, -0.55), (-0.85, 0.05), (-0.42, 0.25), 18),
        _cubic((-0.42, 0.25), (-0.48, 0.55), (-0.42, 0.85), (-0.20, 1.00), 14),
        _cubic((-0.20, 1.00), (-0.05, 1.08), (0.05, 1.08), (0.20, 1.00), 6),
    )
    return _resample_closed(points * float(rng.uniform(0.95, 1.05)), n)


def _shape_strawberry(rng, n=96):
    # Heart-ish berry body + leafy crown.
    body = _polyline(
        _cubic((0.00, -1.05), (0.55, -0.75), (0.85, -0.15), (0.70, 0.45), 20),
        _cubic((0.70, 0.45), (0.55, 0.75), (0.28, 0.85), (0.00, 0.70), 12),
        _cubic((0.00, 0.70), (-0.28, 0.85), (-0.55, 0.75), (-0.70, 0.45), 12),
        _cubic((-0.70, 0.45), (-0.85, -0.15), (-0.55, -0.75), (0.00, -1.05), 20),
    )
    # Crown: zig-zag leaves along the top.
    crown = np.array(
        [
            [-0.62, 0.55],
            [-0.55, 0.92],
            [-0.32, 0.68],
            [-0.18, 1.05],
            [0.00, 0.72],
            [0.18, 1.05],
            [0.32, 0.68],
            [0.55, 0.92],
            [0.62, 0.55],
        ],
        dtype=np.float64,
    )
    points = _polyline(
        _cubic((0.00, -1.05), (0.55, -0.75), (0.85, -0.15), (0.62, 0.55), 18),
        crown,
        _cubic((-0.62, 0.55), (-0.85, -0.15), (-0.55, -0.75), (0.00, -1.05), 18),
    )
    return _resample_closed(points, n)


def _shape_cherry(rng, n=90):
    # Single cherry with a curved stem and small leaf.
    berry = _ellipse_arc(0.10, -0.25, 0.55, 0.55, -0.35 * np.pi, 1.45 * np.pi, 36)
    stem = _polyline(
        _cubic((0.10, 0.28), (0.05, 0.55), (-0.05, 0.85), (-0.05, 1.05), 12),
        _cubic((-0.05, 1.05), (0.15, 1.12), (0.45, 1.05), (0.65, 0.85), 10),
        _cubic((0.65, 0.85), (0.45, 0.78), (0.20, 0.82), (0.02, 0.95), 8),
        _cubic((0.02, 0.95), (0.00, 0.70), (0.05, 0.45), (0.18, 0.28), 10),
    )
    # Walk berry almost full circle then add stem loop.
    points = _polyline(
        _ellipse_arc(0.05, -0.22, 0.58, 0.58, -0.55 * np.pi, 0.55 * np.pi, 28),
        stem,
        _ellipse_arc(0.05, -0.22, 0.58, 0.58, 0.55 * np.pi, 1.45 * np.pi, 28),
    )
    return _resample_closed(points, n)


def _shape_lemon(rng, n=80):
    # Lemon: elongated ellipse with pointed ends.
    points = _polyline(
        _cubic((1.05, 0.00), (0.85, 0.55), (0.25, 0.72), (0.00, 0.72), 14),
        _cubic((0.00, 0.72), (-0.25, 0.72), (-0.85, 0.55), (-1.05, 0.00), 14),
        _cubic((-1.05, 0.00), (-0.85, -0.55), (-0.25, -0.72), (0.00, -0.72), 14),
        _cubic((0.00, -0.72), (0.25, -0.72), (0.85, -0.55), (1.05, 0.00), 14),
    )
    fat = float(rng.uniform(0.85, 1.05))
    points = points * np.array([1.0, fat])
    return _resample_closed(points, n)


def _shape_grapes(rng, n=110):
    # Bunch of overlapping circles + short stem.
    centers = [
        (0.00, -0.55),
        (-0.32, -0.25),
        (0.32, -0.25),
        (-0.18, 0.10),
        (0.18, 0.10),
        (0.00, 0.38),
        (-0.48, 0.05),
        (0.48, 0.05),
    ]
    radii = [0.38, 0.34, 0.34, 0.32, 0.32, 0.30, 0.28, 0.28]
    jitter = rng.normal(0.0, 0.03, size=(len(centers), 2))
    centers = [(c[0] + j[0], c[1] + j[1]) for c, j in zip(centers, jitter)]
    cluster = _disk_union(centers, radii, n=140)
    # Attach a small stem on top.
    top = cluster[np.argmax(cluster[:, 1])]
    stem = _polyline(
        [top],
        _cubic(top, (top[0] - 0.05, top[1] + 0.25), (-0.05, 0.95), (0.05, 1.10), 8),
        _cubic((0.05, 1.10), (0.25, 1.05), (0.35, 0.90), (0.22, 0.82), 6),
        _cubic((0.22, 0.82), (0.10, 0.88), (0.02, 0.85), (top[0] + 0.05, top[1] + 0.05), 6),
    )
    # Merge: replace a short top arc with stem.
    start = int(np.argmax(cluster[:, 1]))
    rolled = np.roll(cluster, -start, axis=0)
    points = _polyline(rolled[: max(len(rolled) - 8, 20)], stem)
    return _resample_closed(points, n)


def _shape_watermelon(rng, n=90):
    # Classic wedge slice: rind arc + two straight cuts to the tip.
    tip_y = float(rng.uniform(-0.95, -0.85))
    points = _polyline(
        np.array([[0.00, tip_y], [0.95, 0.55]], dtype=np.float64),
        _cubic((0.95, 0.55), (0.55, 0.95), (-0.55, 0.95), (-0.95, 0.55), 24),
        np.array([[-0.95, 0.55], [0.00, tip_y]], dtype=np.float64),
    )
    return _resample_closed(points, n)


# ---------------------------------------------------------------------------
# Animals
# ---------------------------------------------------------------------------


def _shape_cat(rng, n=100):
    # Front-facing cat head: round face + two tall triangular ears.
    points = _polyline(
        _cubic((0.70, 0.10), (0.78, 0.45), (0.55, 0.75), (0.28, 0.82), 14),
        # right ear
        np.array([[0.28, 0.82], [0.22, 1.20], [0.00, 0.82]], dtype=np.float64),
        # left ear
        np.array([[0.00, 0.82], [-0.22, 1.20], [-0.28, 0.82]], dtype=np.float64),
        _cubic((-0.28, 0.82), (-0.55, 0.75), (-0.78, 0.45), (-0.70, 0.10), 14),
        _cubic((-0.70, 0.10), (-0.75, -0.30), (-0.45, -0.75), (0.00, -0.85), 16),
        _cubic((0.00, -0.85), (0.45, -0.75), (0.75, -0.30), (0.70, 0.10), 16),
    )
    return _resample_closed(points, n)


def _shape_dog(rng, n=100):
    # Clear side-view dog: long snout, floppy ear, raised tail, four-ish legs.
    points = _polyline(
        # snout top
        np.array([[1.15, 0.00], [1.15, 0.18], [0.70, 0.22]], dtype=np.float64),
        # stop / forehead
        _cubic((0.70, 0.22), (0.55, 0.40), (0.35, 0.48), (0.15, 0.48), 10),
        # floppy ear hanging down
        _cubic((0.15, 0.48), (0.35, 0.20), (0.30, -0.25), (0.05, -0.30), 12),
        _cubic((0.05, -0.30), (-0.05, -0.05), (-0.05, 0.25), (-0.15, 0.45), 10),
        # neck / back
        _cubic((-0.15, 0.45), (-0.40, 0.55), (-0.80, 0.45), (-1.00, 0.15), 12),
        # raised tail
        _cubic((-1.00, 0.15), (-1.05, 0.55), (-0.85, 0.85), (-0.65, 0.65), 10),
        _cubic((-0.65, 0.65), (-0.75, 0.40), (-0.85, 0.10), (-0.80, -0.15), 8),
        # hind leg
        _cubic((-0.80, -0.15), (-0.85, -0.50), (-0.75, -0.90), (-0.50, -0.95), 10),
        np.array([[-0.50, -0.95], [-0.45, -0.70], [-0.25, -0.65]], dtype=np.float64),
        # belly between legs
        _cubic((-0.25, -0.65), (-0.05, -0.70), (0.25, -0.70), (0.45, -0.65), 8),
        # front leg
        np.array([[0.45, -0.65], [0.50, -0.95], [0.70, -0.95], [0.70, -0.60]], dtype=np.float64),
        # chest / throat to snout bottom
        _cubic((0.70, -0.60), (0.85, -0.35), (1.00, -0.15), (1.15, 0.00), 10),
    )
    return _resample_closed(points, n)


def _shape_rabbit(rng, n=100):
    # Side rabbit with long upright ears.
    points = _polyline(
        # nose / face
        _cubic((0.85, 0.05), (0.90, 0.25), (0.70, 0.40), (0.45, 0.42), 10),
        # ear 1
        _cubic((0.45, 0.42), (0.40, 0.85), (0.25, 1.20), (0.05, 1.25), 12),
        _cubic((0.05, 1.25), (-0.05, 1.05), (0.05, 0.70), (0.15, 0.45), 10),
        # ear 2
        _cubic((0.15, 0.45), (0.05, 0.85), (-0.15, 1.18), (-0.35, 1.15), 12),
        _cubic((-0.35, 1.15), (-0.30, 0.90), (-0.15, 0.55), (-0.05, 0.35), 10),
        # back
        _cubic((-0.05, 0.35), (-0.45, 0.30), (-0.85, 0.05), (-0.95, -0.35), 12),
        # fluff tail
        _cubic((-0.95, -0.35), (-1.12, -0.25), (-1.12, -0.55), (-0.90, -0.60), 8),
        # hind / belly
        _cubic((-0.90, -0.60), (-0.70, -0.95), (-0.20, -0.98), (0.25, -0.85), 12),
        # front feet to chest
        _cubic((0.25, -0.85), (0.45, -0.95), (0.65, -0.75), (0.70, -0.45), 10),
        _cubic((0.70, -0.45), (0.78, -0.20), (0.82, -0.05), (0.85, 0.05), 8),
    )
    return _resample_closed(points, n)


def _shape_fish(rng, n=90):
    points = _polyline(
        # nose
        _cubic((1.05, 0.00), (0.85, 0.35), (0.35, 0.55), (0.00, 0.55), 14),
        # back to tail top
        _cubic((0.00, 0.55), (-0.45, 0.50), (-0.75, 0.25), (-0.85, 0.05), 12),
        # upper tail fin
        np.array([[-0.85, 0.05], [-1.15, 0.45], [-1.05, 0.05]], dtype=np.float64),
        # lower tail fin
        np.array([[-1.05, 0.05], [-1.15, -0.45], [-0.85, -0.05]], dtype=np.float64),
        # belly
        _cubic((-0.85, -0.05), (-0.75, -0.25), (-0.45, -0.50), (0.00, -0.55), 12),
        _cubic((0.00, -0.55), (0.35, -0.55), (0.85, -0.35), (1.05, 0.00), 14),
    )
    return _resample_closed(points, n)


def _shape_bird(rng, n=90):
    # Side songbird: pointed beak, round head, wing scallop, forked-ish tail.
    points = _polyline(
        np.array([[0.85, 0.20], [1.20, 0.08], [0.85, 0.00]], dtype=np.float64),
        _cubic((0.85, 0.00), (0.70, -0.25), (0.40, -0.20), (0.35, 0.05), 10),
        _cubic((0.35, 0.05), (0.20, -0.35), (-0.20, -0.50), (-0.55, -0.25), 12),
        # tail feathers
        np.array([[-0.55, -0.25], [-1.05, -0.45], [-0.95, -0.05], [-1.10, 0.25], [-0.55, 0.10]], dtype=np.float64),
        _cubic((-0.55, 0.10), (-0.25, 0.45), (0.20, 0.55), (0.50, 0.40), 12),
        _cubic((0.50, 0.40), (0.70, 0.50), (0.85, 0.40), (0.85, 0.20), 8),
    )
    return _resample_closed(points, n)


def _shape_duck(rng, n=95):
    # Rubber-duck / side duck: flat bill, round head, plump body.
    points = _polyline(
        # flat bill
        np.array([[0.75, 0.25], [1.25, 0.22], [1.25, 0.05], [0.75, 0.02]], dtype=np.float64),
        # throat / breast
        _cubic((0.75, 0.02), (0.60, -0.15), (0.55, -0.55), (0.20, -0.80), 12),
        _cubic((0.20, -0.80), (-0.25, -0.95), (-0.75, -0.70), (-0.95, -0.25), 14),
        # tail stub
        _cubic((-0.95, -0.25), (-1.10, -0.05), (-1.00, 0.20), (-0.75, 0.25), 8),
        # back
        _cubic((-0.75, 0.25), (-0.35, 0.50), (0.05, 0.45), (0.30, 0.25), 12),
        # round head
        _cubic((0.30, 0.25), (0.30, 0.65), (0.60, 0.85), (0.85, 0.55), 12),
        _cubic((0.85, 0.55), (0.90, 0.40), (0.85, 0.30), (0.75, 0.25), 6),
    )
    return _resample_closed(points, n)


def _shape_butterfly(rng, n=110):
    # Four-wing butterfly silhouette, body implied by waist pinch.
    points = _polyline(
        # right lower wing
        _cubic((0.05, -0.10), (0.45, -0.25), (0.85, -0.55), (0.70, -0.90), 14),
        _cubic((0.70, -0.90), (0.35, -0.75), (0.15, -0.45), (0.05, -0.15), 12),
        # right upper wing
        _cubic((0.05, -0.15), (0.35, 0.05), (0.95, 0.25), (0.85, 0.75), 14),
        _cubic((0.85, 0.75), (0.45, 0.85), (0.15, 0.45), (0.05, 0.15), 12),
        # left upper wing
        _cubic((0.05, 0.15), (-0.15, 0.45), (-0.45, 0.85), (-0.85, 0.75), 12),
        _cubic((-0.85, 0.75), (-0.95, 0.25), (-0.35, 0.05), (-0.05, -0.15), 14),
        # left lower wing
        _cubic((-0.05, -0.15), (-0.15, -0.45), (-0.35, -0.75), (-0.70, -0.90), 12),
        _cubic((-0.70, -0.90), (-0.85, -0.55), (-0.45, -0.25), (-0.05, -0.10), 14),
        # close at body bottom
        np.array([[-0.05, -0.10], [0.05, -0.10]], dtype=np.float64),
    )
    spread = float(rng.uniform(0.92, 1.08))
    return _resample_closed(points * np.array([spread, 1.0]), n)


def _shape_elephant(rng, n=110):
    # Side elephant: trunk, head, ear, body, legs.
    points = _polyline(
        # trunk tip up along trunk
        _cubic((0.95, -0.75), (1.10, -0.45), (1.00, -0.10), (0.80, 0.05), 12),
        _cubic((0.80, 0.05), (0.65, 0.15), (0.55, 0.25), (0.50, 0.40), 8),
        # forehead
        _cubic((0.50, 0.40), (0.55, 0.70), (0.35, 0.95), (0.05, 0.95), 10),
        # ear
        _cubic((0.05, 0.95), (-0.15, 1.15), (-0.55, 1.00), (-0.60, 0.60), 12),
        _cubic((-0.60, 0.60), (-0.45, 0.45), (-0.25, 0.45), (-0.15, 0.55), 8),
        # back
        _cubic((-0.15, 0.55), (-0.45, 0.60), (-0.85, 0.45), (-1.00, 0.10), 12),
        # hind leg
        _cubic((-1.00, 0.10), (-1.05, -0.25), (-1.00, -0.70), (-0.85, -0.95), 12),
        _cubic((-0.85, -0.95), (-0.70, -0.85), (-0.70, -0.55), (-0.65, -0.35), 8),
        # belly
        _cubic((-0.65, -0.35), (-0.35, -0.45), (0.05, -0.45), (0.30, -0.35), 10),
        # front leg
        _cubic((0.30, -0.35), (0.35, -0.65), (0.30, -0.95), (0.50, -0.98), 10),
        _cubic((0.50, -0.98), (0.65, -0.90), (0.60, -0.55), (0.70, -0.25), 8),
        # chest to trunk base
        _cubic((0.70, -0.25), (0.85, -0.35), (0.90, -0.55), (0.95, -0.75), 8),
    )
    return _resample_closed(points, n)


def _shape_bear(rng, n=90):
    # Round bear head + ears + soft body.
    points = _disk_union(
        [(0.0, -0.15), (0.0, 0.45), (-0.42, 0.85), (0.42, 0.85)],
        [0.70, 0.52, 0.22, 0.22],
        n=120,
    )
    # Slight snout push on +x.
    angles = np.arctan2(points[:, 1], points[:, 0])
    radii = np.linalg.norm(points, axis=1)
    delta = (angles - 0.0 + np.pi) % (2.0 * np.pi) - np.pi
    mask = np.abs(delta) < 0.45
    taper = 1.0 - np.abs(delta[mask]) / 0.45
    radii[mask] = np.maximum(radii[mask], radii[mask] + 0.12 * taper)
    points = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    return _resample_closed(points, n)


def _shape_mouse(rng, n=90):
    # Small body + two big round ears + pointy snout + thin tail.
    head = _disk_union(
        [(0.15, 0.05), (-0.25, 0.55), (0.35, 0.55)],
        [0.48, 0.36, 0.36],
        n=100,
    )
    # Stretch snout.
    angles = np.arctan2(head[:, 1], head[:, 0])
    radii = np.linalg.norm(head, axis=1)
    delta = (angles - 0.0 + np.pi) % (2.0 * np.pi) - np.pi
    mask = np.abs(delta) < 0.55
    taper = 1.0 - np.abs(delta[mask]) / 0.55
    radii[mask] = np.maximum(radii[mask], 0.48 + 0.45 * np.power(taper, 1.3))
    head = np.column_stack((radii * np.cos(angles), radii * np.sin(angles)))
    # Add a curly tail on the rear.
    rear = head[np.argmin(head[:, 0])]
    tail = _polyline(
        _cubic(rear, (rear[0] - 0.35, rear[1] - 0.15), (-1.05, -0.35), (-1.15, 0.05), 10),
        _cubic((-1.15, 0.05), (-1.05, 0.25), (-0.85, 0.15), (rear[0] - 0.05, rear[1] + 0.05), 8),
    )
    start = int(np.argmin(head[:, 0]))
    rolled = np.roll(head, -start, axis=0)
    points = _polyline(rolled[: max(len(rolled) - 6, 30)], tail)
    return _resample_closed(points, n)


@lru_cache(maxsize=1)
def _load_pdf_templates():
    if not _TEMPLATE_FILE.is_file():
        return tuple()
    with np.load(_TEMPLATE_FILE) as handle:
        return tuple(np.asarray(handle[key], dtype=np.float64) for key in handle.files)


def _shape_pdf_contour(rng, n=80):
    templates = _load_pdf_templates()
    if not templates:
        return _shape_apple(rng, n=n)
    points = templates[int(rng.integers(0, len(templates)))]
    return _resample_closed(points, n)


@lru_cache(maxsize=1)
def _load_generated_templates():
    if not _GENERATED_TEMPLATE_FILE.is_file():
        return {}
    with np.load(_GENERATED_TEMPLATE_FILE) as handle:
        return {
            key: np.asarray(handle[key], dtype=np.float64)
            for key in handle.files
        }


def _generated_shape_builder(name, fallback):
    def build(rng, n=96):
        points = _load_generated_templates().get(name)
        if points is None:
            return fallback(rng, n=n)
        return _resample_closed(points, n)

    return build


_SHAPE_BUILDERS = {
    "apple": _shape_apple,
    "banana": _shape_banana,
    "pear": _shape_pear,
    "strawberry": _shape_strawberry,
    "cherry": _shape_cherry,
    "lemon": _shape_lemon,
    "grapes": _shape_grapes,
    "watermelon": _shape_watermelon,
    "cat": _shape_cat,
    "dog": _shape_dog,
    "rabbit": _shape_rabbit,
    "fish": _shape_fish,
    "bird": _shape_bird,
    "duck": _shape_duck,
    "butterfly": _shape_butterfly,
    "elephant": _shape_elephant,
    "bear": _shape_bear,
    "mouse": _shape_mouse,
    "pdf_contour": _shape_pdf_contour,
}

# Prefer the crisp, AI-assisted full silhouettes when available. The hand-built
# versions remain portable fallbacks and still supply lemon/grapes/watermelon.
for _name, _fallback in {
    "apple": _shape_apple,
    "banana": _shape_banana,
    "pear": _shape_pear,
    "strawberry": _shape_strawberry,
    "cherry": _shape_cherry,
    "cat": _shape_cat,
    "dog": _shape_dog,
    "rabbit": _shape_rabbit,
    "fish": _shape_fish,
    "bird": _shape_bird,
    "duck": _shape_duck,
    "butterfly": _shape_butterfly,
    "elephant": _shape_elephant,
    "bear": _shape_bear,
    "mouse": _shape_mouse,
}.items():
    _SHAPE_BUILDERS[_name] = _generated_shape_builder(_name, _fallback)

for _name, _fallback in {
    "mascot_cape": _shape_bear,
    "mascot_princess": _shape_bear,
    "mascot_explorer": _shape_bear,
    "mascot_pirate": _shape_bear,
    "mascot_wizard": _shape_bear,
    "mascot_balloon": _shape_bear,
    "pineapple": _shape_strawberry,
    "turtle": _shape_duck,
    "dinosaur": _shape_elephant,
}.items():
    _SHAPE_BUILDERS[_name] = _generated_shape_builder(_name, _fallback)


def _normalize_contour(points):
    points = np.asarray(points, dtype=np.float64)
    points = points - points.mean(axis=0)
    scale = np.max(np.linalg.norm(points, axis=1))
    if scale < 1e-8:
        raise ValueError("Degenerate cartoon contour after centering.")
    return points / scale


def _transform_contour(points, rng, keep_upright=False):
    points = _normalize_contour(points)
    if not keep_upright:
        if bool(rng.random() < 0.35):
            points = points * np.array([[-1.0, 1.0]])
        # Keep silhouettes upright. A small tilt adds variety without turning
        # a rabbit, person, or pineapple into an abstract polygon.
        angle = float(rng.uniform(-0.20, 0.20))
        if bool(rng.random() < 0.08):
            angle = float(rng.uniform(-0.45, 0.45))
        cosine, sine = np.cos(angle), np.sin(angle)
        rotation = np.array([[cosine, -sine], [sine, cosine]], dtype=np.float64)
        points = points @ rotation.T
    axes = rng.uniform(0.92, 1.08, size=2)
    points = points * axes
    # Very light morph only — heavy noise made shapes unreadable.
    radii = np.linalg.norm(points, axis=1)
    angles = np.arctan2(points[:, 1], points[:, 0])
    morph = 1.0 + float(rng.uniform(0.01, 0.04)) * np.cos(
        float(rng.integers(2, 4)) * angles + float(rng.uniform(0.0, 2.0 * np.pi))
    )
    points = points * morph[:, None]
    target = float(rng.uniform(0.70, 1.0))
    return _normalize_contour(points) * target


def _roll_to_start(points, rng):
    # Enter the outline at its closest indentation so the compulsory
    # zero-to-outline loading segment is short and does not slash across the
    # most recognizable part of the silhouette.
    radius = np.linalg.norm(points, axis=1)
    candidates = np.argsort(radius)[: max(1, len(points) // 12)]
    start = int(rng.choice(candidates))
    return np.roll(points, -start, axis=0)


def cartoon_control_points(
    rng,
    character=None,
    n_contour=96,
    return_to_zero=True,
    keep_upright=False,
):
    """Build control points for one fruit/animal load path."""
    if character is None:
        weights = np.ones(len(CHARACTER_NAMES), dtype=np.float64)
        # PDF contours are noisy because the source is a crowded line-art
        # collage; keep them as rare texture rather than the main population.
        weights[CHARACTER_NAMES.index("pdf_contour")] = 0.05
        weights /= weights.sum()
        character = str(rng.choice(CHARACTER_NAMES, p=weights))
    if character not in _SHAPE_BUILDERS:
        raise ValueError(
            "Unknown cartoon character: {!r}. Choose from {}.".format(
                character, CHARACTER_NAMES
            )
        )

    contour = _SHAPE_BUILDERS[character](rng, n=n_contour)
    contour = _transform_contour(contour, rng, keep_upright=keep_upright)
    contour = _roll_to_start(contour, rng)
    closed = np.vstack((contour, contour[0]))
    points = np.vstack((np.zeros(2), closed))
    if return_to_zero:
        points = np.vstack((points, np.zeros(2)))
    return points, character


def make_cartoon_load_points(rng, return_to_zero=True):
    points, _character = cartoon_control_points(rng, return_to_zero=return_to_zero)
    return points
