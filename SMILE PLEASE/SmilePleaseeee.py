import cv2

CAM_INDEX = 0
CAM_BACKEND = cv2.CAP_DSHOW


def pencil_sketch(bgr, blur_kernel=21):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    k = max(3, blur_kernel | 1)
    blurred = cv2.GaussianBlur(255 - gray, (k, k), 0)
    sketch = cv2.divide(gray, 255 - blurred, scale=256)
    return cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)


def main():
    cap = cv2.VideoCapture(CAM_INDEX, CAM_BACKEND)

    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {CAM_INDEX}.")

    while True:
        ok, frame = cap.read()

        if not ok:
            break

        frame = cv2.flip(frame, 1)
        frame = pencil_sketch(frame)
        cv2.imshow("Director's Frame", frame)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()