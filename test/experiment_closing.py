"""Manual closing experiment; run from the project root."""


def main():
    import cv2

    image = cv2.imread("data/my_eval/tilted_whiteboard.jpg")

    # Match the default resolution used by prepare()
    h, w = image.shape[:2]
    scale = min(1, 2048 / max(h, w))
    image = cv2.resize(
        image,
        (round(w * scale), round(h * scale))
    )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 0),
        55, 160
    )

    for size in [3, 5, 7, 9]:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (size, size)
        )

        closed = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, kernel
        )

        cv2.imwrite(
            f"data/my_eval/edges_closing_{size}.png",
            closed
        )

        print(f"Saved closing result for {size}x{size}")

        # Experiment: Compare quadrilateral detection across kernel sizes
    area = image.shape[0] * image.shape[1]

    for size in [3, 5, 7, 9]:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT, (size, size)
        )
        closed = cv2.morphologyEx(
            edges, cv2.MORPH_CLOSE, kernel
        )

        contours, _ = cv2.findContours(
            closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )

        detected = False

        for contour in sorted(
            contours, key=cv2.contourArea, reverse=True
        )[:8]:
            ratio = cv2.contourArea(contour) / area

            if not 0.45 < ratio < 0.96:
                continue

            polygon = cv2.approxPolyDP(
                contour, 0.02 * cv2.arcLength(contour, True), True
            )

            if len(polygon) == 4 and cv2.isContourConvex(polygon):
                detected = True
                print(
                    f"{size}x{size}: DETECTED, "
                    f"area ratio = {ratio:.3f}"
                )
                break

        if not detected:
            print(f"{size}x{size}: NOT DETECTED")


if __name__ == "__main__":
    main()
