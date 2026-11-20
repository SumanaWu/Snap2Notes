"""Manual hough experiment; run from the project root."""


def main():
    import cv2
    import numpy as np

    image = cv2.imread("data/my_eval/tilted_whiteboard.jpg")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 160)

    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180,
        threshold=60,
        minLineLength=100,
        maxLineGap=40
    )

    output = image.copy()

    if lines is not None:
        for x1, y1, x2, y2 in lines[:, 0]:
            cv2.line(output, (x1, y1), (x2, y2), (0, 0, 255), 2)

    cv2.imwrite("data/my_eval/hough_lines.png", output)
    print("Saved hough_lines.png")


if __name__ == "__main__":
    main()
