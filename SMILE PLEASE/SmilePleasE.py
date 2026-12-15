
import os
import time
import argparse
import cv2
import mediapipe as mp
import numpy as np

from pathlib import Path
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision


# =====================================
# PROJECT SETTINGS
# =====================================

CAM_INDEX = 0
CAM_BACKEND = cv2.CAP_DSHOW

BASE_DIR = Path(__file__).resolve().parent

HAND_MODEL = BASE_DIR / "hand_landmarker.task"
FACE_MODEL = BASE_DIR / "face_landmarker.task"

SNAPSHOT_DIR = BASE_DIR / "snapshots"

SMOOTHING = 0.5
REQUIRE_L_GESTURE = True

MIN_BOX_PX = 24
BLUR_KERNEL = 21

# STEP 8: FACE SETTINGS

SMILE_THRESHOLD = 0.30
TEETH_THRESHOLD = 0.10
MAX_FACES = 2

# STEP 9: AUTOMATIC SHUTTER SETTINGS

SMILE_HOLD_FRAMES = 2
SMILE_COOLDOWN_S = 3.0
FACE_EVERY_N = 2


# =====================================
# HAND LANDMARK NUMBERS
# =====================================

WRIST = 0

THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8

MIDDLE_PIP = 10
MIDDLE_TIP = 12

RING_PIP = 14
RING_TIP = 16

PINKY_MCP = 17


# =====================================
# DISTANCE CALCULATION
# =====================================

def dist(a, b):

    return np.hypot(
        a.x - b.x,
        a.y - b.y
    )


# =====================================
# FINGER EXTENSION
# =====================================

def finger_extended(lm, tip, pip):

    return (
        dist(lm[tip], lm[WRIST])
        >
        dist(lm[pip], lm[WRIST])
    )


def thumb_extended(lm):

    return (
        dist(lm[THUMB_TIP], lm[PINKY_MCP])
        >
        dist(lm[THUMB_IP], lm[PINKY_MCP])
    )


# =====================================
# L-SHAPE RECOGNITION
# =====================================

def is_l_shape(lm):

    return (
        finger_extended(lm, INDEX_TIP, INDEX_PIP)
        and thumb_extended(lm)
        and not finger_extended(
            lm, MIDDLE_TIP, MIDDLE_PIP
        )
        and not finger_extended(
            lm, RING_TIP, RING_PIP
        )
    )


# =====================================
# STEP 2: PENCIL SKETCH
# =====================================

def pencil_sketch(bgr, blur_kernel=BLUR_KERNEL):

    gray = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2GRAY
    )

    k = max(3, blur_kernel | 1)

    blurred = cv2.GaussianBlur(
        255 - gray,
        (k, k),
        0
    )

    sketch = cv2.divide(
        gray,
        255 - blurred,
        scale=256
    )

    return cv2.cvtColor(
        sketch,
        cv2.COLOR_GRAY2BGR
    )


# =====================================
# STEP 5: RECTANGLE GENERATION
# =====================================

def frame_from_hands(hand_list):

    if len(hand_list) != 2:
        return None

    if REQUIRE_L_GESTURE and not all(
        is_l_shape(lm) for lm in hand_list
    ):
        return None

    xs = [
        lm[INDEX_MCP].x
        for lm in hand_list
    ]

    ys = [
        lm[INDEX_MCP].y
        for lm in hand_list
    ]

    return np.array([
        min(xs),
        min(ys),
        max(xs),
        max(ys)
    ])


# =====================================
# STEP 6: DRAW FRAME MARKINGS
# =====================================

def draw_frame_marks(
    img,
    x1,
    y1,
    x2,
    y2,
    color=(255, 255, 255)
):

    cv2.rectangle(
        img,
        (x1, y1),
        (x2, y2),
        color,
        1
    )

    arm = max(
        12,
        min(x2 - x1, y2 - y1) // 8
    )

    for cx, sx in ((x1, 1), (x2, -1)):

        for cy, sy in ((y1, 1), (y2, -1)):

            cv2.line(
                img,
                (cx, cy),
                (cx + sx * arm, cy),
                color,
                3
            )

            cv2.line(
                img,
                (cx, cy),
                (cx, cy + sy * arm),
                color,
                3
            )


# =====================================
# STEP 7: SAVE SNAPSHOT
# =====================================

def save_snapshot(roi, tag):

    path = SNAPSHOT_DIR / (
        f"{tag}_{time.time():.0f}.png"
    )

    success = cv2.imwrite(
        str(path),
        roi
    )

    if success:
        print("Saved:", path)

    else:
        print("Snapshot could not be saved.")


# =====================================
# STEP 8: READ FACE EXPRESSIONS
# =====================================

def read_faces(result):

    faces = []

    if not result.face_blendshapes:
        return faces

    for blendshapes in result.face_blendshapes:

        s = {
            c.category_name: c.score
            for c in blendshapes
        }

        smile = (
            s.get("mouthSmileLeft", 0.0)
            +
            s.get("mouthSmileRight", 0.0)
        ) / 2

        lip_retraction = (
            s.get("mouthUpperUpLeft", 0.0)
            +
            s.get("mouthUpperUpRight", 0.0)
            +
            s.get("mouthLowerDownLeft", 0.0)
            +
            s.get("mouthLowerDownRight", 0.0)
        ) / 4

        teeth = max(
            s.get("jawOpen", 0.0),
            lip_retraction
        )

        faces.append((smile, teeth))

    return faces


# =====================================
# GRIN DETECTION
# =====================================

def is_grinning(face):

    smile, teeth = face

    return (
        smile >= SMILE_THRESHOLD
        and teeth >= TEETH_THRESHOLD
    )


# =====================================
# STEP 10: TEXT DISPLAY SETTINGS
# =====================================

FONT = cv2.FONT_HERSHEY_SIMPLEX


def outlined_text(
    img,
    text,
    org,
    scale=0.6,
    color=(255, 255, 255)
):

    x, y = org

    for dx, dy in (
        (-1, -1), (1, -1),
        (-1, 1), (1, 1),
        (-1, 0), (1, 0),
        (0, -1), (0, 1)
    ):

        cv2.putText(
            img,
            text,
            (x + dx, y + dy),
            FONT,
            scale,
            (0, 0, 0),
            1,
            cv2.LINE_AA
        )

    cv2.putText(
        img,
        text,
        (x, y),
        FONT,
        scale,
        color,
        1,
        cv2.LINE_AA
    )


# =====================================
# STEP 10: DEBUG PANEL
# =====================================

def draw_panel_text(
    img,
    lines,
    org,
    scale=0.55,
    alpha=0.55
):

    if not lines:
        return

    pad = 8

    sizes = [
        cv2.getTextSize(
            text,
            FONT,
            scale,
            1
        )[0]
        for text in lines
    ]

    text_h = max(
        s[1] for s in sizes
    )

    step = text_h + 12

    x0, y0 = org

    x1 = min(
        img.shape[1],
        x0 + max(s[0] for s in sizes) + 2 * pad
    )

    y1 = min(
        img.shape[0],
        y0 + step * len(lines) + 2 * pad - 6
    )

    roi = img[
        max(0, y0):y1,
        max(0, x0):x1
    ]

    if roi.size:

        roi[:] = cv2.addWeighted(
            roi,
            1.0 - alpha,
            np.zeros_like(roi),
            alpha,
            0
        )

    for i, text in enumerate(lines):

        cv2.putText(
            img,
            text,
            (
                x0 + pad,
                y0 + pad + text_h + i * step
            ),
            FONT,
            scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )


# =====================================
# MAIN PROGRAM
# =====================================

def main(args):

    global CAM_INDEX

    # OPTIONAL CAMERA OVERRIDE

    if args.camera is not None:
        CAM_INDEX = args.camera

    # CREATE SNAPSHOT DIRECTORY

    os.makedirs(
        SNAPSHOT_DIR,
        exist_ok=True
    )

    # CHECK MODEL FILES

    if not HAND_MODEL.is_file():

        raise SystemExit(
            f"Hand model missing: {HAND_MODEL}"
        )

    if not FACE_MODEL.is_file():

        raise SystemExit(
            f"Face model missing: {FACE_MODEL}"
        )

    # =====================================
    # HAND MODEL OPTIONS
    # =====================================

    hand_options = vision.HandLandmarkerOptions(

        base_options=mp_tasks.BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_hands=2,

        min_hand_detection_confidence=0.5,

        min_tracking_confidence=0.5
    )

    # =====================================
    # FACE MODEL OPTIONS
    # =====================================

    face_options = vision.FaceLandmarkerOptions(

        base_options=mp_tasks.BaseOptions(
            model_asset_path=str(FACE_MODEL)
        ),

        running_mode=vision.RunningMode.VIDEO,

        num_faces=MAX_FACES,

        output_face_blendshapes=True
    )

    # =====================================
    # OPEN CAMERA
    # =====================================

    cap = cv2.VideoCapture(
        CAM_INDEX,
        CAM_BACKEND
    )

    if not cap.isOpened():

        raise SystemExit(
            f"Could not open camera {CAM_INDEX}."
        )

    t0 = time.perf_counter()

    # =====================================
    # STEP 5 VARIABLES
    # =====================================

    smoothed = None

    # =====================================
    # STEP 9 VARIABLES
    # =====================================

    faces = []

    grin_streak = 0

    last_auto_snap = 0.0

    flash_until = 0.0

    frame_idx = 0

    # =====================================
    # STEP 10 VARIABLES
    # =====================================

    show_debug = args.debug

    peak_smile = 0.0
    peak_teeth = 0.0

    # =====================================
    # OPEN BOTH AI MODELS
    # =====================================

    with vision.HandLandmarker.create_from_options(
        hand_options
    ) as hands, \
        vision.FaceLandmarker.create_from_options(
            face_options
        ) as face_detector:

        while True:

            ok, frame = cap.read()

            if not ok:
                break

            # MIRROR CAMERA

            frame = cv2.flip(
                frame,
                1
            )

            h, w = frame.shape[:2]

            # CURRENT TIME

            now = time.perf_counter()

            timestamp_ms = int(
                (now - t0) * 1000
            )

            # CONVERT BGR TO RGB

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb
            )

            # =====================================
            # STEP 3: HAND DETECTION
            # =====================================

            result = hands.detect_for_video(
                mp_image,
                timestamp_ms
            )

            hand_count = len(
                result.hand_landmarks
            )

            # =====================================
            # STEP 5: RECTANGLE GENERATION
            # =====================================

            target = frame_from_hands(
                result.hand_landmarks
            )

            if target is None:

                smoothed = None

            elif smoothed is None:

                smoothed = target

            else:

                smoothed += SMOOTHING * (
                    target - smoothed
                )

            # =====================================
            # STEP 6: SKETCH INSIDE RECTANGLE
            # =====================================

            last_roi = None

            if smoothed is not None:

                x1, y1, x2, y2 = smoothed

                px1 = int(
                    np.clip(x1, 0, 1) * w
                )

                px2 = int(
                    np.clip(x2, 0, 1) * w
                )

                py1 = int(
                    np.clip(y1, 0, 1) * h
                )

                py2 = int(
                    np.clip(y2, 0, 1) * h
                )

                if (
                    px2 - px1 >= MIN_BOX_PX
                    and py2 - py1 >= MIN_BOX_PX
                ):

                    roi = pencil_sketch(
                        frame[py1:py2, px1:px2]
                    )

                    frame[py1:py2, px1:px2] = roi

                    last_roi = roi.copy()

                    draw_frame_marks(
                        frame,
                        px1,
                        py1,
                        px2,
                        py2
                    )

            # =====================================
            # DRAW HAND LANDMARKS
            # =====================================

            for hand in result.hand_landmarks:

                recognized = is_l_shape(hand)

                colour = (
                    (0, 255, 0)
                    if recognized
                    else (0, 0, 255)
                )

                for point in hand:

                    x = int(point.x * w)
                    y = int(point.y * h)

                    cv2.circle(
                        frame,
                        (x, y),
                        5,
                        colour,
                        -1
                    )

            # =====================================
            # STEP 10: DEBUG FACE CONDITION
            # =====================================

            want_face = (
                last_roi is not None
                or show_debug
            )

            if (
                want_face
                and frame_idx % FACE_EVERY_N == 0
            ):

                faces = read_faces(
                    face_detector.detect_for_video(
                        mp_image,
                        timestamp_ms
                    )
                )

                # RECORD PEAK SCORES

                for smile, teeth in faces:

                    peak_smile = max(
                        peak_smile,
                        smile
                    )

                    peak_teeth = max(
                        peak_teeth,
                        teeth
                    )

                # =====================================
                # STEP 9: AUTOMATIC SHUTTER
                # =====================================

                grinning = any(
                    is_grinning(f)
                    for f in faces
                )

                grin_streak = (
                    grin_streak + 1
                    if grinning
                    else 0
                )

                if (
                    last_roi is not None
                    and grin_streak >= SMILE_HOLD_FRAMES
                    and now - last_auto_snap >= SMILE_COOLDOWN_S
                ):

                    save_snapshot(
                        last_roi,
                        "smile"
                    )

                    last_auto_snap = now

                    flash_until = now + 0.35

                    grin_streak = 0

            elif not want_face:

                faces = []

                grin_streak = 0

            # =====================================
            # WHITE FLASH EFFECT
            # =====================================

            if now < flash_until:

                cv2.rectangle(
                    frame,
                    (0, 0),
                    (w - 1, h - 1),
                    (255, 255, 255),
                    8
                )

            # =====================================
            # STEP 10: INSTRUCTION PANEL
            # =====================================

            hint = (
                "s = snapshot   d = debug   q = quit"
                if last_roi is not None
                else "Both hands, L shape, thumbs and index fingers out"
            )

            draw_panel_text(
                frame,
                [hint],
                (12, h - 46),
                scale=0.6
            )

            # =====================================
            # LIVE DEBUG PANEL
            # =====================================

            if show_debug:

                lines = [

                    f"thresholds   smile {SMILE_THRESHOLD:.2f}     teeth {TEETH_THRESHOLD:.2f}",

                    f"peak         smile {peak_smile:.2f}    teeth {peak_teeth:.2f}",

                ]

                if not faces:

                    lines.append(
                        "no face detected"
                    )

                for i, (smile, teeth) in enumerate(faces):

                    mark = (
                        "GRIN"
                        if is_grinning((smile, teeth))
                        else "--"
                    )

                    lines.append(
                        f"face {i}       smile {smile:.2f}     teeth {teeth:.2f}   {mark}"
                    )

                draw_panel_text(
                    frame,
                    lines,
                    (12, 12)
                )

            # =====================================
            # DISPLAY HAND COUNT
            # =====================================

            outlined_text(
                frame,
                f"Hands Detected: {hand_count}",
                (12, h - 75),
                scale=0.55
            )

            # =====================================
            # DISPLAY CAMERA
            # =====================================

            cv2.imshow(
                "Director's Frame",
                frame
            )

            frame_idx += 1

            # =====================================
            # KEYBOARD CONTROLS
            # =====================================

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

            # MANUAL SNAPSHOT

            if key == ord("s"):

                if last_roi is not None:

                    save_snapshot(
                        last_roi,
                        "frame"
                    )

                else:

                    print(
                        "Create the rectangle first."
                    )

            # TOGGLE DEBUG MODE

            if key == ord("d"):

                show_debug = not show_debug

            # RESET PEAK SCORES

            if key == ord("r"):

                peak_smile = 0.0
                peak_teeth = 0.0

                print(
                    "Peak scores reset."
                )

    # =====================================
    # RELEASE CAMERA
    # =====================================

    cap.release()

    cv2.destroyAllWindows()


# =====================================
# COMMAND LINE ARGUMENTS
# =====================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--debug",
        action="store_true"
    )

    parser.add_argument(
        "--camera",
        type=int,
        default=None
    )

    main(
        parser.parse_args()
    )
