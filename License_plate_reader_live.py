import os
import csv
import sys
import time
import datetime

import cv2
import numpy as np
from ultralytics import YOLO
import easyocr


# ==============================================================
# EDIT HERE — CAMERA SOURCE (OBS Virtual Camera)
# ==============================================================
# 1. Get your phone's camera into OBS as a Source first (DroidCam,
#    an NDI app, or a "Media Source" pointed at your phone's stream
#    — see the notes at the end of this reply for phone-side setup).
# 2. In OBS Studio, click "Start Virtual Camera" (Controls panel,
#    bottom-right). This makes OBS's output appear as an ordinary
#    webcam device that any app — including this script — can open.
# 3. Not sure which index number is the OBS Virtual Camera? Run:
#        python license_plate_reader_live.py --list-cameras
#    This saves one snapshot photo per detected camera into
#    camera_snapshots/, so you can just open the images and see
#    which one is your phone feed, then set CAMERA_INDEX below.
CAMERA_INDEX      = 1        # <-- change based on --list-cameras results
USE_DSHOW_BACKEND = True     # Windows: keep True. Mac/Linux: set to False.
REQUESTED_WIDTH   = 1280     # set both to None to skip requesting a resolution
REQUESTED_HEIGHT  = 720

# ==============================================================
# EDIT HERE — YOUR YOLOV8 MODEL
# Right-click your .pt file in VS Code → "Copy Path" → paste
# ==============================================================
MODEL_PATH = r"c:\Users\kekan\OneDrive\Documentos\testing LPR\best.pt"

# ==============================================================
# EDIT HERE — OUTPUT SETTINGS
# A timestamp is appended automatically so repeated live sessions
# never overwrite each other's results.
# ==============================================================
CSV_OUTPUT_BASENAME       = "license_plate_live_results"
RECORD_ANNOTATED_VIDEO    = False   # True = also save the live feed (with boxes) to .mp4
                                      # NOTE: for long sessions this file can get large.
ANNOTATED_VIDEO_BASENAME  = "live_session_annotated"

# ==============================================================
# EDIT HERE — DETECTION SETTINGS
# ==============================================================
CONFIDENCE_THRESHOLD    = 0.5
IOU_THRESHOLD            = 0.45
SHOW_PREVIEW             = False  # needs full `opencv-python`, not headless — see note below
MAX_CONSECUTIVE_FAILURES = 30     # give up after this many failed frame reads in a row

# ==============================================================
# EDIT HERE — OCR SETTINGS
# ==============================================================
OCR_LANGUAGES = ['en']
USE_GPU       = False

# ==============================================================
# EDIT HERE — BOLD PLATE READOUT STYLE
# (same styling as your video script, carried over here)
# ==============================================================
PLATE_FONT             = cv2.FONT_HERSHEY_DUPLEX
PLATE_FONT_SCALE       = 1.6
PLATE_TEXT_THICKNESS   = 3
PLATE_TEXT_COLOR       = (0, 255, 255)
PLATE_BG_COLOR         = (0, 0, 0)
PLATE_BG_COLOR_NO_READ = (0, 0, 150)
PLATE_BORDER_COLOR     = (255, 255, 255)
PLATE_BORDER_THICKNESS = 2
BOX_THICKNESS           = 3


def preprocess_plate(crop: np.ndarray) -> np.ndarray:
    """Clean up the cropped plate image before passing to OCR."""
    gray    = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def list_available_cameras(max_index: int = 10, snapshot_dir: str = "camera_snapshots"):
    """
    Probe camera indices 0..max_index-1. For each one that opens,
    grab a single frame and save it as a snapshot photo so you can
    visually identify which index is your OBS Virtual Camera.
    """
    os.makedirs(snapshot_dir, exist_ok=True)
    found = []

    print(f"[INFO] Probing camera indices 0-{max_index - 1} ...")
    for i in range(max_index):
        backend = cv2.CAP_DSHOW if USE_DSHOW_BACKEND else cv2.CAP_ANY
        cap = cv2.VideoCapture(i, backend)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                path = os.path.join(snapshot_dir, f"camera_{i}.jpg")
                cv2.imwrite(path, frame)
                found.append(i)
                print(f"  [FOUND] index {i}  ->  {path}")
            cap.release()

    print()
    if found:
        print(f"[INFO] Open the images in '{snapshot_dir}/' to see which index is your phone,")
        print(f"       then set CAMERA_INDEX at the top of this script to that number.")
    else:
        print("[WARN] No cameras found. Make sure OBS's Virtual Camera is started")
        print("       (Controls panel, bottom-right -> 'Start Virtual Camera').")

    return found


def draw_bold_plate_label(annotated_frame, x1, y1, x2, y2, ocr_cleaned, W, H):
    """Draw the big solid-background plate readout under (or above) the box."""
    if ocr_cleaned:
        plate_label = ocr_cleaned
        plate_bg    = PLATE_BG_COLOR
    else:
        plate_label = "NO READ"
        plate_bg    = PLATE_BG_COLOR_NO_READ

    (ptw, pth), baseline = cv2.getTextSize(
        plate_label, PLATE_FONT, PLATE_FONT_SCALE, PLATE_TEXT_THICKNESS
    )
    pad_box = 14
    box_w = ptw + pad_box * 2
    box_h = pth + baseline + pad_box * 2

    if y2 + box_h + 10 <= H:
        plabel_y1 = y2 + 10
    else:
        plabel_y1 = max(0, y1 - box_h - 10)
    plabel_y2 = plabel_y1 + box_h

    plabel_x1 = max(0, min(x1, W - box_w))
    plabel_x2 = plabel_x1 + box_w

    cv2.rectangle(annotated_frame, (plabel_x1, plabel_y1), (plabel_x2, plabel_y2), plate_bg, -1)
    cv2.rectangle(annotated_frame, (plabel_x1, plabel_y1), (plabel_x2, plabel_y2),
                  PLATE_BORDER_COLOR, PLATE_BORDER_THICKNESS)

    text_org = (plabel_x1 + pad_box, plabel_y1 + pad_box + pth)
    cv2.putText(annotated_frame, plate_label, text_org,
                PLATE_FONT, PLATE_FONT_SCALE, PLATE_TEXT_COLOR, PLATE_TEXT_THICKNESS, cv2.LINE_AA)


def run_live_license_plate_reader():

    print(f"[INFO] Loading YOLO model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    print(f"[INFO] Initialising EasyOCR (languages: {OCR_LANGUAGES}, GPU: {USE_GPU}) ...")
    reader = easyocr.Reader(OCR_LANGUAGES, gpu=USE_GPU)

    print(f"[INFO] Opening camera index {CAMERA_INDEX} ...")
    backend = cv2.CAP_DSHOW if USE_DSHOW_BACKEND else cv2.CAP_ANY
    cap = cv2.VideoCapture(CAMERA_INDEX, backend)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera index {CAMERA_INDEX}. "
            f"Run with --list-cameras to find the right index, and make sure "
            f"OBS's Virtual Camera is started."
        )

    if REQUESTED_WIDTH and REQUESTED_HEIGHT:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQUESTED_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQUESTED_HEIGHT)

    # Try to always read the newest frame rather than falling behind
    # through a backlog of stale ones (actual support varies by backend).
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Camera opened but could not read a frame from it.")

    H, W, _ = frame.shape
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 1:
        fps = 30.0  # live cameras often report 0 here — fall back to a sane default

    session_tag     = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_output_path = f"{CSV_OUTPUT_BASENAME}_{session_tag}.csv"

    csv_fields = [
        "frame_number", "timestamp",
        "class_id", "class_name", "confidence",
        "x1", "y1", "x2", "y2", "bbox_width", "bbox_height",
        "ocr_raw_text", "ocr_cleaned_text", "ocr_confidence",
    ]
    csv_file   = open(csv_output_path, mode='w', newline='', encoding='utf-8')
    csv_writer = csv.DictWriter(csv_file, fieldnames=csv_fields)
    csv_writer.writeheader()

    writer         = None
    video_out_path = None
    if RECORD_ANNOTATED_VIDEO:
        video_out_path = f"{ANNOTATED_VIDEO_BASENAME}_{session_tag}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'avc1')
        writer = cv2.VideoWriter(video_out_path, fourcc, fps, (W, H))
        if not writer.isOpened():
            print("[WARN] avc1 codec unavailable, falling back to XVID (.avi)")
            video_out_path = video_out_path.replace('.mp4', '.avi')
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            writer = cv2.VideoWriter(video_out_path, fourcc, fps, (W, H))

    print(f"[INFO] Saving detections to: {csv_output_path}")
    if writer is not None:
        print(f"[INFO] Recording annotated feed to: {video_out_path}")
    print("[INFO] Running live. Press Ctrl+C to stop"
          + (", or Q in the preview window." if SHOW_PREVIEW else "."))
    print("[INFO] Note: on CPU, expect the processed frame rate to be well below")
    print("       the camera's native fps — YOLO + OCR per frame takes real time.\n")

    frame_idx         = 0
    total_detected     = 0
    consecutive_fails  = 0
    start_time          = time.time()

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                consecutive_fails += 1
                if consecutive_fails > MAX_CONSECUTIVE_FAILURES:
                    print("[ERROR] Lost the camera feed (too many failed reads). Stopping.")
                    break
                time.sleep(0.1)
                continue
            consecutive_fails = 0

            timestamp_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

            results = model(frame, conf=CONFIDENCE_THRESHOLD, iou=IOU_THRESHOLD, verbose=False)[0]
            annotated_frame = frame.copy()

            for box in results.boxes.data.tolist():
                x1, y1, x2, y2, score, class_id = box
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                class_id   = int(class_id)
                class_name = results.names.get(class_id, str(class_id))
                bbox_w, bbox_h = x2 - x1, y2 - y1

                pad = 4
                cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
                cx2, cy2 = min(W, x2 + pad), min(H, y2 + pad)
                plate_crop      = frame[cy1:cy2, cx1:cx2]
                plate_processed = preprocess_plate(plate_crop)
                ocr_results      = reader.readtext(plate_processed)

                raw_parts, ocr_confidences = [], []
                for (_, text, conf) in ocr_results:
                    raw_parts.append(text)
                    ocr_confidences.append(conf)

                ocr_raw       = ' '.join(raw_parts).strip()
                ocr_cleaned   = ''.join(ch for ch in ocr_raw if ch.isalnum()).upper()
                ocr_mean_conf = round(float(np.mean(ocr_confidences)), 4) if ocr_confidences else 0.0

                csv_writer.writerow({
                    "frame_number": frame_idx, "timestamp": timestamp_str,
                    "class_id": class_id, "class_name": class_name,
                    "confidence": round(score, 4),
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "bbox_width": bbox_w, "bbox_height": bbox_h,
                    "ocr_raw_text": ocr_raw, "ocr_cleaned_text": ocr_cleaned,
                    "ocr_confidence": ocr_mean_conf,
                })
                csv_file.flush()  # write to disk immediately — a live session can be
                                    # stopped with Ctrl+C at any moment

                total_detected += 1

                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), BOX_THICKNESS)
                label = f"{class_name} {score:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(annotated_frame, (x1, y1 - th - 10), (x1 + tw + 4, y1), (0, 255, 0), -1)
                cv2.putText(annotated_frame, label, (x1 + 2, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

                draw_bold_plate_label(annotated_frame, x1, y1, x2, y2, ocr_cleaned, W, H)

            if writer is not None:
                writer.write(annotated_frame)

            if SHOW_PREVIEW:
                try:
                    cv2.imshow("Live License Plate Reader - press Q to quit", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n[INFO] Q pressed - stopping.")
                        break
                except cv2.error:
                    pass  # headless opencv build — no GUI available, skip silently

            frame_idx += 1
            if frame_idx % 50 == 0:
                elapsed  = time.time() - start_time
                live_fps = frame_idx / elapsed if elapsed > 0 else 0
                print(f"  Frames processed: {frame_idx} | Detections: {total_detected} | "
                      f"Elapsed: {elapsed:.1f}s | Processing rate: {live_fps:.2f} fps")

    except KeyboardInterrupt:
        print("\n[INFO] Ctrl+C pressed - stopping.")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        csv_file.close()
        cv2.destroyAllWindows()

        elapsed_total = time.time() - start_time
        print(f"\n{'=' * 55}")
        print(f"  Session ended.")
        print(f"  Frames processed  : {frame_idx}")
        print(f"  Total detections  : {total_detected}")
        print(f"  Duration          : {elapsed_total:.1f}s")
        print(f"  CSV saved to      : {os.path.abspath(csv_output_path)}")
        if video_out_path:
            print(f"  Video saved to    : {os.path.abspath(video_out_path)}")
        print(f"{'=' * 55}\n")


if __name__ == "__main__":
    if "--list-cameras" in sys.argv:
        list_available_cameras()
    else:
        run_live_license_plate_reader()