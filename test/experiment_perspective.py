"""Manual perspective experiment; run from the project root."""


def main():
    import cv2
    import numpy as np
    from pathlib import Path

    image = cv2.imread("data/my_eval/real_whiteboard.png")
    h, w = image.shape[:2]

    # Original four corners
    src = np.float32([
        [0, 0],
        [w - 1, 0],
        [w - 1, h - 1],
        [0, h - 1]
    ])

    # Simulated perspective distortion
    dst = np.float32([
        [0.18 * w, 0.08 * h],
        [0.88 * w, 0.02 * h],
        [0.98 * w, 0.95 * h],
        [0.08 * w, 0.88 * h]
    ])

    H = cv2.getPerspectiveTransform(src, dst)

    warped = cv2.warpPerspective(
        image, H, (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(180, 180, 180)
    )

    output = Path("data/my_eval/whiteboard_tilted_synthetic.png")
    cv2.imwrite(str(output), warped)

    print(f"Saved: {output}")

    # Hough-based boundary detection for the real math whiteboard
    img = cv2.imread("data/my_eval/math_whiteboard_perspective.jpg")
    h, w = img.shape[:2]

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 160)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=80, minLineLength=200, maxLineGap=40
    )

    horizontal, vertical = [], []

    for x1, y1, x2, y2 in lines[:, 0]:
        dx, dy = x2 - x1, y2 - y1
        length = np.hypot(dx, dy)

        if abs(dy) < 0.3 * abs(dx):
            horizontal.append(((x1, y1, x2, y2), length, (y1 + y2) / 2))
        elif abs(dx) < 0.3 * abs(dy):
            vertical.append(((x1, y1, x2, y2), length, (x1 + x2) / 2))

    groups = {
        "top": [v for v in horizontal if v[2] < 0.25 * h],
        "bottom": [
        v for v in horizontal
        if 0.78 * h < v[2] < 0.95 * h],
        "left": [v for v in vertical if v[2] < 0.15 * w],
        "right": [v for v in vertical if v[2] > 0.85 * w],
    }

    selected = {}
    vis = img.copy()
    for name, candidates in groups.items():
        if candidates:
            if name == "top":
                best = min(candidates, key=lambda v: v[2])
            elif name == "bottom":
                def boundary_score(candidate):
                    (x1, y1, x2, y2), length, _ = candidate

                    dx, dy = x2 - x1, y2 - y1
                    norm = np.hypot(dx, dy)

                    nx, ny = -dy / norm, dx / norm
                    offset = 12

                    differences = []

                    for t in np.linspace(0.1, 0.9, 20):
                        x = x1 + t * dx
                        y = y1 + t * dy

                        xa = int(x + offset * nx)
                        ya = int(y + offset * ny)
                        xb = int(x - offset * nx)
                        yb = int(y - offset * ny)

                        if (0 <= xa < w and 0 <= xb < w
                                and 0 <= ya < h and 0 <= yb < h):

                            a = gray[ya, xa]
                            b = gray[yb, xb]
                            differences.append(abs(int(a) - int(b)))

                    return np.mean(differences) if differences else 0

                best = max(candidates, key=boundary_score)\

                if name == "bottom":
                    print("\nBottom candidates (sorted by contrast):")

                    ranked = sorted(
                        candidates,
                        key=boundary_score,
                        reverse=True
                    )

                    for line, length, center_y in ranked:
                        score = boundary_score((line, length, center_y))

                        print(
                            f"line={tuple(map(int, line))}, "
                            f"length={length:.1f}, "
                            f"center_y={center_y:.1f}, "
                            f"contrast={score:.2f}"
                        )
            elif name == "left":
                best = min(candidates, key=lambda v: v[2])
            else:
                best = max(candidates, key=lambda v: v[2])

            selected[name] = best[0]
            print(name, selected[name])
        else:
            print(name, "NOT FOUND")

            vis = img.copy()

    colors = {
        "top": (0, 0, 255),
        "bottom": (0, 255, 0),
        "left": (255, 0, 0),
        "right": (0, 255, 255)
    }

    for name, line in selected.items():
        x1, y1, x2, y2 = map(int, line)
        cv2.line(vis, (x1, y1), (x2, y2), colors[name], 4)
        cv2.putText(
            vis, name, (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, colors[name], 2
        )

    cv2.imwrite("data/my_eval/selected_boundaries.jpg", vis)

    def intersection(line1, line2):
        x1, y1, x2, y2 = map(float, line1)
        x3, y3, x4, y4 = map(float, line2)

        A = np.array([
            [y2 - y1, x1 - x2],
            [y4 - y3, x3 - x4]
        ])
        b = np.array([
            (y2 - y1) * x1 + (x1 - x2) * y1,
            (y4 - y3) * x3 + (x3 - x4) * y3
        ])

        return np.linalg.solve(A, b)


    corners = np.float32([
        intersection(selected["top"], selected["left"]),
        intersection(selected["top"], selected["right"]),
        intersection(selected["bottom"], selected["right"]),
        intersection(selected["bottom"], selected["left"])
    ])

    print("Detected corners:\n", corners)

    vis_corners = img.copy()

    for x, y in corners:
        cv2.circle(vis_corners, (int(x), int(y)), 10, (0, 0, 255), -1)

    cv2.imwrite("data/my_eval/detected_corners.jpg", vis_corners)

    line = selected["bottom"]
    x1, y1, x2, y2 = map(float, line)

    slope = (y2 - y1) / (x2 - x1)

    print("Bottom slope:", slope)
    print("Predicted bottom at x=0:", y1 - slope * x1)
    print("Predicted bottom at x=1190:", y1 + slope * (1190 - x1))

    bottom_vis = img.copy()

    for i, (line, length, center_y) in enumerate(
        sorted(groups["bottom"], key=boundary_score, reverse=True)
    ):
        x1, y1, x2, y2 = map(int, line)

        cv2.line(
            bottom_vis,
            (x1, y1), (x2, y2),
            (0, 255, 0), 2
        )

        cv2.putText(
            bottom_vis,
            str(i),
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    cv2.imwrite("data/my_eval/bottom_candidates.jpg", bottom_vis)

    ranked = sorted(groups["bottom"], key=boundary_score, reverse=True)

    points = []
    for i in [0, 1]:
        line = ranked[i][0]
        x1, y1, x2, y2 = map(float, line)
        points.extend([[x1, y1], [x2, y2]])

    points = np.array(points, dtype=np.float32)

    vx, vy, x0, y0 = cv2.fitLine(
        points, cv2.DIST_L2, 0, 0.01, 0.01
    ).flatten()

    print("Fitted bottom slope:", vy / vx)

    fit_vis = img.copy()

    def fitted_y(x):
        return int(y0 + (vy / vx) * (x - x0))

    cv2.line(
        fit_vis,
        (0, fitted_y(0)),
        (w - 1, fitted_y(w - 1)),
        (0, 0, 255),
        3
    )

    cv2.imwrite("data/my_eval/fitted_bottom.jpg", fit_vis)

    # Replace the original bottom line with the fitted line
    fitted_bottom = (
        0, fitted_y(0),
        w - 1, fitted_y(w - 1)
    )

    new_corners = np.float32([
        intersection(selected["top"], selected["left"]),
        intersection(selected["top"], selected["right"]),
        intersection(fitted_bottom, selected["right"]),
        intersection(fitted_bottom, selected["left"])
    ])

    print("Updated corners:\n", new_corners)

    # Calculate output dimensions
    tl, tr, br, bl = new_corners

    out_w = int(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl)))
    out_h = int(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr)))

    dst = np.float32([
        [0, 0],
        [out_w - 1, 0],
        [out_w - 1, out_h - 1],
        [0, out_h - 1]
    ])

    H = cv2.getPerspectiveTransform(new_corners, dst)

    corrected = cv2.warpPerspective(img, H, (out_w, out_h))

    cv2.imwrite(
        "data/my_eval/math_whiteboard_hough_corrected.jpg",
        corrected
    )


if __name__ == "__main__":
    main()
