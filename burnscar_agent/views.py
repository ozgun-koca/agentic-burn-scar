"""The pictures sent to the VLM. Each takes `fc`, the false-colour composite of the tile (uint8, H x W x 3)."""
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
GRID = 16            # the single-pass baseline answers on a 16 x 16 grid


def outline_view(fc, region, size=768):
    """Whole tile with one region outlined in yellow."""
    fc = cv2.resize(fc, (size, size), interpolation=cv2.INTER_LINEAR)
    reg = cv2.resize(region.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(fc, contours, -1, (255, 255, 0), 2)
    return fc


def select_view(fc, cands, size=512):
    """2 x 2 panel: the scene, then candidates A, B and C outlined on it."""
    def label(p, text):
        cv2.rectangle(p, (0, 0), (size - 1, 26), (0, 0, 0), -1)
        cv2.putText(p, text, (8, 19), FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        return p
    panels = [label(cv2.resize(fc, (size, size)), "Scene")]
    panels += [label(outline_view(fc, cands[n], size), f"Candidate {n}") for n in ("A", "B", "C")]
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])


def zoom_view(fc, n_map, region, bbox, size=512):
    """Tool 3 (zoom): magnified crop around a region. Left: false colour with outline. Right: NBR (dark = low)."""
    x, y, w, h = bbox
    side = int(max(w, h, 48) * 1.6)
    cx, cy = x + w // 2, y + h // 2
    x0 = int(np.clip(cx - side // 2, 0, max(fc.shape[1] - side, 0)))
    y0 = int(np.clip(cy - side // 2, 0, max(fc.shape[0] - side, 0)))
    sl = (slice(y0, y0 + side), slice(x0, x0 + side))
    crop = cv2.resize(fc[sl], (size, size), interpolation=cv2.INTER_NEAREST)
    reg = cv2.resize(region[sl].astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours(reg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, contours, -1, (255, 255, 0), 2)
    gray = cv2.resize(((n_map[sl] + 1) / 2 * 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return np.hstack([crop, cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)])


def grid_view(fc, grid=GRID, size=896, margin=36):
    """The tile with a labelled grid (rows A..P, columns 1..16) for the single-pass baseline."""
    fc = cv2.resize(fc, (size, size), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size + margin, size + margin, 3), 255, np.uint8)
    canvas[margin:, margin:] = fc
    step = size / grid
    for k in range(1, grid):
        p = margin + int(round(k * step))
        cv2.line(canvas, (p, margin), (p, size + margin - 1), (255, 255, 255), 1)
        cv2.line(canvas, (margin, p), (size + margin - 1, p), (255, 255, 255), 1)
    for k in range(grid):
        c = margin + int((k + 0.5) * step)
        cv2.putText(canvas, str(k + 1), (c - 9, margin - 11), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(canvas, chr(65 + k), (11, c + 6), FONT, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def cells_to_mask(cells, grid=GRID, shape=(512, 512)):
    """Turns grid cell names such as "C7" into a pixel mask."""
    m = np.zeros(shape, bool)
    sy, sx = shape[0] / grid, shape[1] / grid
    for cell in cells or []:
        s = str(cell).strip().upper()
        try:
            r, c = ord(s[0]) - 65, int(s[1:]) - 1
        except (ValueError, IndexError):
            continue
        if 0 <= r < grid and 0 <= c < grid:
            m[int(r * sy):int((r + 1) * sy), int(c * sx):int((c + 1) * sx)] = True
    return m
