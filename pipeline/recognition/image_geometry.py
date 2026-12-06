"""Image rectification, OCR enhancement, and region geometry."""

import cv2
import numpy as np


def clip_box(box, width, height):
    if len(box) != 4 or not all(np.isfinite(float(v)) for v in box):
        raise ValueError("bbox must contain four finite coordinates")
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = sorted((max(0, min(width, x1)), max(0, min(width, x2))))
    y1, y2 = sorted((max(0, min(height, y1)), max(0, min(height, y2))))
    result = [int(np.floor(x1)), int(np.floor(y1)), int(np.ceil(x2)), int(np.ceil(y2))]
    if result[2] - result[0] < 2 or result[3] - result[1] < 2:
        raise ValueError("bbox is empty or too small")
    return result


def area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])


def intersection(a, b):
    return area([max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])])


def order_quad(q):
    q = np.asarray(q, dtype=np.float32).reshape(4, 2)
    # Angular ordering avoids the duplicated-corner failure of sum/difference sorting.
    center = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - center[1], q[:, 0] - center[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    return q


def detect_document(rgb):
    """Conservative bright-page/screen quadrilateral detector; weak evidence -> full image."""
    h, w = rgb.shape[:2]
    scale = min(1, 900 / max(h, w))
    small = cv2.resize(rgb, None, fx=scale, fy=scale)
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    gy, gx = np.gradient(gray.astype(float))
    gradient = np.hypot(gx, gy)
    candidates = []
    for threshold in range(100, 206, 10):
        mask = np.uint8(gray > threshold) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            fraction = cv2.contourArea(contour) / gray.size
            if fraction < 0.18:
                continue
            hull = cv2.convexHull(contour)
            quad = cv2.approxPolyDP(hull, 0.025 * cv2.arcLength(hull, True), True)
            if len(quad) != 4:
                continue
            quad = order_quad(quad)
            edge_scores = []
            for a, b in zip(quad, np.roll(quad, -1, axis=0)):
                xy = a + (b - a) * np.linspace(0.08, 0.92, 100)[:, None]
                normal = np.array([-(b - a)[1], (b - a)[0]], float)
                normal /= max(np.linalg.norm(normal), 1)
                values = []
                for offset in range(-4, 5):
                    points = np.rint(xy + normal * offset).astype(int)
                    valid = ((points[:, 0] > 2) & (points[:, 0] < gray.shape[1] - 3)
                             & (points[:, 1] > 2) & (points[:, 1] < gray.shape[0] - 3))
                    points = points[valid]
                    if len(points):
                        values.append(float(gradient[points[:, 1], points[:, 0]].mean()))
                edge_scores.append(max(values, default=0))
            score = float(np.mean(edge_scores) * np.sqrt(fraction))
            candidates.append((score, quad / scale))
    score, quad = max(candidates, key=lambda v: v[0]) if candidates else (0, None)
    if score < 6:
        return rgb.copy(), np.eye(3), {"method": "original", "edge_score": score,
                                      "needs_review": True, "reason": "Weak document boundary; original retained."}
    tl, tr, br, bl = quad
    out_w = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    out_h = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    target = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    matrix = cv2.getPerspectiveTransform(quad.astype(np.float32), target)
    output = cv2.warpPerspective(rgb, matrix, (out_w, out_h), flags=cv2.INTER_CUBIC,
                                 borderMode=cv2.BORDER_REPLICATE)
    touches_edge = bool(np.any(quad[:, 0] < 3) or np.any(quad[:, 0] > w - 4)
                        or np.any(quad[:, 1] < 3) or np.any(quad[:, 1] > h - 4))
    return output, matrix, {"method": "perspective", "quad_original": quad.tolist(),
                            "edge_score": score, "needs_review": touches_edge,
                            "reason": "Document touches photo boundary." if touches_edge else ""}


def enhance_for_ocr(rgb):
    # Normalize slow illumination/color variation; never use this derivative as the sole archive.
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    sigma = max(12, min(gray.shape) / 24)
    background = cv2.GaussianBlur(gray, (0, 0), sigma)
    normalized = cv2.divide(gray, background, scale=210)
    return cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8)).apply(normalized)
