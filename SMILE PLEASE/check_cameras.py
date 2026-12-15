
import cv2

for index in range(5):

    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print(f"Index {index}: not available")
        cap.release()
        continue

    ok, frame = cap.read()

    if not ok:
        print(f"Index {index}: opened but gave no picture")
        cap.release()
        continue

    print(f"Index {index}: working")

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        cv2.putText(
            frame,
            f"Camera Index: {index}",
            (12, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )

        cv2.imshow("Camera Check", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            cap.release()
            cv2.destroyAllWindows()
            raise SystemExit

        if key != 255:
            break

    cap.release()
    cv2.destroyAllWindows()
