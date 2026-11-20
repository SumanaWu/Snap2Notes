"""Manual preprocessing experiment; run from the project root."""


def main():
    import cv2
    from pathlib import Path

    image_path = Path("data/my_eval/real_whiteboard.png")
    image = cv2.imread(str(image_path))

    if image is None:
        raise FileNotFoundError(image_path)

    # Apply CLAHE to the luminance channel
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l)

    enhanced = cv2.cvtColor(
        cv2.merge((enhanced_l, a, b)),
        cv2.COLOR_LAB2BGR
    )

    output_path = Path("data/my_eval/real_whiteboard_clahe.png")
    cv2.imwrite(str(output_path), enhanced)

    print(f"Saved enhanced image to {output_path}")

    # Experiment 2: Background illumination correction
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Estimate the slowly varying whiteboard background
    background = cv2.GaussianBlur(gray, (0, 0), sigmaX=35)

    # Normalize illumination while preserving dark handwriting
    corrected = cv2.divide(gray, background, scale=255)

    output_path = Path("data/my_eval/real_whiteboard_corrected.png")
    cv2.imwrite(str(output_path), corrected)

    print(f"Saved illumination-corrected image to {output_path}")

    # Experiment 3: Unsharp masking
    blurred = cv2.GaussianBlur(image, (0, 0), sigmaX=1.5)

    sharpened = cv2.addWeighted(
        image, 1.5,
        blurred, -0.5,
        0
    )

    output_path = Path("data/my_eval/real_whiteboard_sharpened.png")
    cv2.imwrite(str(output_path), sharpened)

    print(f"Saved sharpened image to {output_path}")


if __name__ == "__main__":
    main()
