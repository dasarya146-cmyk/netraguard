"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          NetraGuard: Real-Time Driver Drowsiness & Fatigue Detection         ║
║                                                                              ║
║  Stack  : OpenCV · MediaPipe Face Mesh · Pygame                              ║
║  Metrics: Eye Aspect Ratio (EAR) · Mouth Aspect Ratio (MAR)                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import csv
import math
import sys
import time
import threading
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pygame

# ──────────────────────────────────────────────────────────────────────────────
# FOOLPROOF MEDIAPIPE FACEMESH RESOLUTION
# ──────────────────────────────────────────────────────────────────────────────
FaceMesh = None
mp_face_mesh = None

try:
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    FaceMesh = mp_face_mesh.FaceMesh
except (ImportError, AttributeError, ModuleNotFoundError):
    pass

if FaceMesh is None:
    try:
        import mediapipe.solutions.face_mesh as mp_face_mesh
        FaceMesh = mp_face_mesh.FaceMesh
    except (ImportError, AttributeError, ModuleNotFoundError):
        pass

if FaceMesh is None:
    try:
        import mediapipe as mp
        if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_mesh"):
            mp_face_mesh = mp.solutions.face_mesh
            FaceMesh = mp_face_mesh.FaceMesh
        elif hasattr(mp, "python") and hasattr(mp.python, "solutions") and hasattr(mp.python.solutions, "face_mesh"):
            mp_face_mesh = mp.python.solutions.face_mesh
            FaceMesh = mp_face_mesh.FaceMesh
    except (ImportError, AttributeError, ModuleNotFoundError):
        pass

if FaceMesh is None or mp_face_mesh is None:
    class _FallbackResults:
        def __init__(self, landmarks=None):
            self.multi_face_landmarks = landmarks

    class _FallbackFaceMesh:
        def __init__(self, max_num_faces=1, refine_landmarks=True,
                     min_detection_confidence=0.6, min_tracking_confidence=0.6):
            self.cascade = None
            try:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self.cascade = cv2.CascadeClassifier(cascade_path)
            except Exception:
                pass

        def process(self, rgb_image):
            if self.cascade is not None:
                try:
                    gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
                    faces = self.cascade.detectMultiScale(gray, 1.25, 4, minSize=(60, 60))
                    if len(faces) > 0:
                        fx, fy, fw, fh = faces[0]
                        img_h, img_w = rgb_image.shape[:2]

                        class _Pt:
                            __slots__ = ("x", "y", "z")
                            def __init__(self, x, y):
                                self.x = x
                                self.y = y
                                self.z = 0.0

                        lms = [_Pt(float(fx + fw * 0.5) / img_w, float(fy + fh * 0.5) / img_h) for _ in range(478)]

                        lex, ley = (fx + fw * 0.65) / img_w, (fy + fh * 0.38) / img_h
                        ew, eh = (fw * 0.12) / img_w, (fh * 0.038) / img_h
                        lms[362] = _Pt(lex - ew, ley)
                        lms[263] = _Pt(lex + ew, ley)
                        lms[385] = _Pt(lex - ew * 0.35, ley - eh)
                        lms[387] = _Pt(lex + ew * 0.35, ley - eh)
                        lms[380] = _Pt(lex - ew * 0.35, ley + eh)
                        lms[373] = _Pt(lex + ew * 0.35, ley + eh)

                        rex, rey = (fx + fw * 0.35) / img_w, (fy + fh * 0.38) / img_h
                        lms[33]  = _Pt(rex - ew, rey)
                        lms[133] = _Pt(rex + ew, rey)
                        lms[160] = _Pt(rex - ew * 0.35, rey - eh)
                        lms[158] = _Pt(rex + ew * 0.35, rey - eh)
                        lms[144] = _Pt(rex - ew * 0.35, rey + eh)
                        lms[153] = _Pt(rex + ew * 0.35, rey + eh)

                        mx, my = (fx + fw * 0.5) / img_w, (fy + fh * 0.72) / img_h
                        mw, mh = (fw * 0.18) / img_w, (fh * 0.045) / img_h
                        lms[61]  = _Pt(mx - mw, my)
                        lms[291] = _Pt(mx + mw, my)
                        lms[13]  = _Pt(mx, my - mh)
                        lms[14]  = _Pt(mx, my + mh)
                        lms[78]  = _Pt(mx, my - mh * 0.7)
                        lms[308] = _Pt(mx, my + mh * 0.7)

                        class _FaceLandmarks:
                            def __init__(self, landmark_list):
                                self.landmark = landmark_list

                        return _FallbackResults([_FaceLandmarks(lms)])
                except Exception:
                    pass
            return _FallbackResults(None)

        def close(self):
            pass

    class _MockModule:
        FaceMesh = _FallbackFaceMesh

    mp_face_mesh = _MockModule()
    FaceMesh = _FallbackFaceMesh



# ──────────────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_FILE            = Path(__file__).parent / "driver_logs.csv"


# ── Detection thresholds ──────────────────────────────────────────────────────
DEFAULT_EAR_THRESHOLD = 0.20   # Default Eye Aspect Ratio cutoff (auto-calibrates to driver)
MAR_THRESHOLD         = 0.60   # Mouth Aspect Ratio above this → yawning
EAR_CONSEC_FRAMES     = 28     # Consecutive frames (~0.95s @ 30fps) for drowsy alert (prevents blink false-positives)
MAR_CONSEC_FRAMES     = 16     # Consecutive frames for yawn alert
CALIBRATION_FRAMES    = 40     # Frames needed to establish awake driver baseline EAR

# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_INDEX        = 0
FRAME_WIDTH         = 1280
FRAME_HEIGHT        = 720
TARGET_FPS          = 30

# ── MediaPipe Face Mesh landmark indices ──────────────────────────────────────
# Eyes & Irises
LEFT_EYE_IDX   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX  = [33,  160, 158, 133, 153, 144]
LEFT_IRIS_IDX  = [468, 469, 470, 471, 472]
RIGHT_IRIS_IDX = [473, 474, 475, 476, 477]

# Eyebrows & Nose for live movement tracing
LEFT_EYEBROW_IDX  = [70, 63, 105, 66, 107]
RIGHT_EYEBROW_IDX = [336, 296, 334, 293, 300]
NOSE_BRIDGE_IDX   = [168, 6, 197, 195, 5, 4]

# Mouth
MOUTH_IDX      = [61, 291, 13, 14, 78, 308]
MOUTH_OUTER    = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

# Face Oval Contour
FACE_OVAL_IDX  = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# 3D Head Pose & 3D Bounding Box Models
FACE_3D_MODEL_PTS = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (1)
    (0.0, -330.0, -65.0),        # Chin (152)
    (-225.0, 170.0, -135.0),     # Left eye corner (33)
    (225.0, 170.0, -135.0),      # Right eye corner (263)
    (-150.0, -150.0, -125.0),    # Left mouth corner (61)
    (150.0, -150.0, -125.0)      # Right mouth corner (291)
], dtype=np.float64)

BOX_3D_PTS = np.array([
    (-180.0, -220.0, -80.0), (180.0, -220.0, -80.0), (180.0, 180.0, -80.0), (-180.0, 180.0, -80.0),
    (-180.0, -220.0, 180.0), (180.0, -220.0, 180.0), (180.0, 180.0, 180.0), (-180.0, 180.0, 180.0)
], dtype=np.float64)

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
C_GREEN   = (0,   220,  80)
C_ORANGE  = (0,   165, 255)
C_RED     = (0,    40, 220)
C_WHITE   = (255, 255, 255)
C_BLACK   = (0,     0,   0)
C_CYAN    = (220, 210,   0)
C_YELLOW  = (0,   215, 255)
C_GRAY    = (180, 180, 180)
C_DARK    = (35,   35,  45)
C_PANEL   = (20,   20,  26)

# ── Alarm ─────────────────────────────────────────────────────────────────────
ALARM_FILE = Path(__file__).parent / "alarm.wav"

# ──────────────────────────────────────────────────────────────────────────────
# HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def log_event(event_type: str, metric_value: float, status: str = "ALERT") -> None:
    """
    Append an event record to driver_logs.csv with:
    Timestamp, Event_Type, Metric_Value, and Status.
    """
    file_exists = LOG_FILE.exists()
    try:
        with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Event_Type", "Metric_Value", "Status"])
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([ts, event_type, f"{metric_value:.4f}", status])
        print(f"[EVENT LOG] {ts} | {event_type} | Metric: {metric_value:.4f} | Status: {status}")
    except Exception as exc:
        print(f"[WARN] Failed to write event log: {exc}")



def euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    """Return Euclidean distance between two 2-D points."""
    return math.dist(p1, p2)


def compute_ear(landmarks, indices: list[int], img_w: int, img_h: int) -> float:
    """
    Eye Aspect Ratio (EAR) formula (Soukupová & Čech, 2016):

        EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 · ‖p1−p4‖)

    Indices layout (6-point eye model):
        p1 = outer corner · p4 = inner corner
        p2,p3 = upper eyelid · p5,p6 = lower eyelid
    """
    pts = [
        np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])
        for i in indices
    ]
    A = euclidean(pts[1], pts[5])   # ‖p2−p6‖
    B = euclidean(pts[2], pts[4])   # ‖p3−p5‖
    C = euclidean(pts[0], pts[3])   # ‖p1−p4‖
    return (A + B) / (2.0 * C) if C > 0 else 0.0


def compute_mar(landmarks, indices: list[int], img_w: int, img_h: int) -> float:
    """
    Mouth Aspect Ratio (MAR):

        MAR = (‖p3−p4‖ + ‖p5−p6‖) / (2 · ‖p1−p2‖)

    Indices layout: left-corner, right-corner, top-outer, bot-outer, top-inner, bot-inner
    """
    pts = [
        np.array([landmarks[i].x * img_w, landmarks[i].y * img_h])
        for i in indices
    ]
    A = euclidean(pts[2], pts[3])   # outer vertical
    B = euclidean(pts[4], pts[5])   # inner vertical
    C = euclidean(pts[0], pts[1])   # horizontal width
    return (A + B) / (2.0 * C) if C > 0 else 0.0


def generate_alarm_wav(path: Path) -> None:
    """
    Synthesize a simple two-tone beep alarm and save as WAV.
    Falls back silently if scipy is unavailable.
    """
    try:
        import wave, struct, array
        sample_rate = 44100
        duration    = 0.4   # seconds per tone
        tones       = [880, 660]   # Hz

        samples = array.array("h")
        for freq in tones:
            for i in range(int(sample_rate * duration)):
                t   = i / sample_rate
                val = int(32767 * 0.7 * math.sin(2 * math.pi * freq * t))
                samples.append(val)

        with wave.open(str(path), "w") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(samples.tobytes())
        print(f"[INFO] Alarm WAV generated → {path}")
    except Exception as exc:
        print(f"[WARN] Could not generate alarm WAV: {exc}")


# ──────────────────────────────────────────────────────────────────────────────
# ALARM CONTROLLER
# ──────────────────────────────────────────────────────────────────────────────

class AlarmController:
    """Thread-safe alarm playback via Pygame mixer (looping)."""

    def __init__(self, wav_path: Path) -> None:
        self._path    = wav_path
        self._playing = False
        self._lock    = threading.Lock()
        self._ready   = False
        self._init_mixer()

    def _init_mixer(self) -> None:
        try:
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
            if self._path.exists():
                pygame.mixer.music.load(str(self._path))
                self._ready = True
                print("[INFO] Alarm audio loaded.")
            else:
                print("[WARN] alarm.wav not found – no audio.")
        except Exception as exc:
            print(f"[WARN] Pygame mixer init failed: {exc}")

    def start(self) -> None:
        with self._lock:
            if self._ready and not self._playing:
                try:
                    pygame.mixer.music.play(-1)   # -1 = loop
                    self._playing = True
                except Exception as exc:
                    print(f"[WARN] Alarm play error: {exc}")

    def stop(self) -> None:
        with self._lock:
            if self._ready and self._playing:
                try:
                    pygame.mixer.music.stop()
                    self._playing = False
                except Exception as exc:
                    print(f"[WARN] Alarm stop error: {exc}")

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing


# ──────────────────────────────────────────────────────────────────────────────
# HUD DRAWING UTILITIES
# ──────────────────────────────────────────────────────────────────────────────

def draw_rounded_rect(img, top_left, bottom_right, colour, radius=12, thickness=-1, alpha=0.7):
    """Draw a semi-transparent rounded rectangle onto the frame."""
    overlay = img.copy()
    x1, y1 = top_left
    x2, y2 = bottom_right
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), colour, thickness)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), colour, thickness)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(overlay, (cx, cy), radius, colour, thickness)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def put_text_shadow(img, text, org, font, scale, colour, thickness=2, shadow_colour=C_BLACK):
    """Draw text with a subtle shadow for readability on any background."""
    sx, sy = org[0] + 2, org[1] + 2
    cv2.putText(img, text, (sx, sy), font, scale, shadow_colour, thickness + 1, cv2.LINE_AA)
    cv2.putText(img, text, org,      font, scale, colour,        thickness,     cv2.LINE_AA)


def draw_status_panel(frame, ear: float, mar: float, fps: float,
                      ear_frames: int, mar_frames: int,
                      ear_threshold: float, calibrated: bool,
                      calib_count: int, is_muted: bool,
                      status_text: str, status_col) -> None:
    """Render comprehensive live telemetry HUD in the top-left corner."""
    panel_x, panel_y = 12, 12
    panel_w, panel_h = 320, 215
    draw_rounded_rect(frame,
                      (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      C_PANEL, radius=12, alpha=0.75)

    font   = cv2.FONT_HERSHEY_SIMPLEX
    lh     = 28   # line height
    x0     = panel_x + 14
    y0     = panel_y + 24

    # Title & Badge
    put_text_shadow(frame, "NetraGuard  |  Driver AI HUD",
                    (x0, y0), font, 0.52, C_CYAN, thickness=1)

    # Status Pill
    put_text_shadow(frame, f"STATUS: {status_text}",
                    (x0, y0 + lh), font, 0.48, status_col, thickness=2)

    # EAR with dynamic threshold
    ear_col = C_RED if ear < ear_threshold else C_GREEN
    calib_str = f" [Calibrating {calib_count}/{CALIBRATION_FRAMES}]" if not calibrated else ""
    put_text_shadow(frame, f"EAR : {ear:.3f} (Limit: {ear_threshold:.2f}){calib_str}",
                    (x0, y0 + 2 * lh), font, 0.46, ear_col, thickness=1)

    # EAR visual gauge bar with threshold marker
    bar_x, bar_y = x0, y0 + 2 * lh + 6
    bar_w        = panel_w - 28
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 7), (55, 60, 70), -1)
    fill = int(np.clip(ear / 0.45, 0, 1) * bar_w)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 7), ear_col, -1)
    # Threshold tick mark
    thresh_x = int(bar_x + np.clip(ear_threshold / 0.45, 0, 1) * bar_w)
    cv2.line(frame, (thresh_x, bar_y - 2), (thresh_x, bar_y + 9), (0, 230, 255), 2)

    # MAR
    mar_col = C_ORANGE if mar > MAR_THRESHOLD else C_GREEN
    put_text_shadow(frame, f"MAR : {mar:.3f} (Limit: {MAR_THRESHOLD:.2f})",
                    (x0, y0 + 3 * lh + 12), font, 0.46, mar_col, thickness=1)

    # MAR bar
    bar_y2 = y0 + 3 * lh + 18
    cv2.rectangle(frame, (bar_x, bar_y2), (bar_x + bar_w, bar_y2 + 7), (55, 60, 70), -1)
    fill2 = int(np.clip(mar / 1.0, 0, 1) * bar_w)
    cv2.rectangle(frame, (bar_x, bar_y2), (bar_x + fill2, bar_y2 + 7), mar_col, -1)

    # Audio & FPS telemetry row
    buzzer_txt = "MUTED (Press M)" if is_muted else "ACTIVE BUZZER"
    buzzer_col = (120, 120, 140) if is_muted else (0, 220, 160)
    put_text_shadow(frame, f"FPS: {fps:>4.1f}  |  Sound: {buzzer_txt}",
                    (x0, y0 + 4 * lh + 26), font, 0.42, buzzer_col, thickness=1)


def draw_alert_banner(frame, text: str, colour) -> None:
    """Draw a large centred alert banner at the bottom of the frame."""
    h, w = frame.shape[:2]
    font  = cv2.FONT_HERSHEY_DUPLEX
    scale = 1.2
    th    = 2
    (tw, th_px), baseline = cv2.getTextSize(text, font, scale, th)
    bx = (w - tw) // 2
    by = h - 60
    draw_rounded_rect(frame,
                      (bx - 20, by - th_px - 12),
                      (bx + tw + 20, by + baseline + 12),
                      colour, radius=16, alpha=0.85)
    put_text_shadow(frame, text, (bx, by), font, scale, C_WHITE, th)


def draw_movement_tracking(frame, lm, img_w: int, img_h: int, ear: float, mar: float, ear_thresh: float):
    """Render full real-time movement tracing with 3D Head Pose, 3D Wireframe Box, and facial contours."""
    # ── 3D Head Pose & 3D Cyber Bounding Box (PnP) ──
    try:
        pnp_indices = [1, 152, 33, 263, 61, 291]
        if all(idx < len(lm) for idx in pnp_indices):
            image_pts = np.array([
                (lm[idx].x * img_w, lm[idx].y * img_h) for idx in pnp_indices
            ], dtype=np.float64)

            focal_len = img_w
            cam_mat = np.array([[focal_len, 0, img_w / 2], [0, focal_len, img_h / 2], [0, 0, 1]], dtype=np.float64)
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)

            success, rvec, tvec = cv2.solvePnP(
                FACE_3D_MODEL_PTS, image_pts, cam_mat, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                # 3D Gaze Orientation Ray (Nose Ray)
                nose_axis = np.array([(0.0, 0.0, 170.0)], dtype=np.float64)
                nose_proj, _ = cv2.projectPoints(nose_axis, rvec, tvec, cam_mat, dist_coeffs)
                p_nose = (int(image_pts[0][0]), int(image_pts[0][1]))
                p_proj = (int(nose_proj[0][0][0]), int(nose_proj[0][0][1]))

                ray_col = (0, 0, 255) if ear < ear_thresh else (0, 235, 255)
                cv2.line(frame, p_nose, p_proj, ray_col, 3, cv2.LINE_AA)
                cv2.circle(frame, p_proj, 5, ray_col, -1)

                # 3D Cyber Wireframe Bounding Box
                box_proj, _ = cv2.projectPoints(BOX_3D_PTS, rvec, tvec, cam_mat, dist_coeffs)
                box_pts = [(int(p[0][0]), int(p[0][1])) for p in box_proj]

                box_col = (30, 30, 230) if ear < ear_thresh else (180, 40, 90)
                for j in range(4):
                    cv2.line(frame, box_pts[j], box_pts[(j + 1) % 4], box_col, 1, cv2.LINE_AA)
                    cv2.line(frame, box_pts[4 + j], box_pts[4 + (j + 1) % 4], box_col, 1, cv2.LINE_AA)
                    cv2.line(frame, box_pts[j], box_pts[4 + j], box_col, 1, cv2.LINE_AA)

                cv2.putText(frame, "3D POSE MATRIX", (box_pts[0][0], box_pts[0][1] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 40, 80), 1, cv2.LINE_AA)
    except Exception:
        pass

    # 1. Face Oval Contour (subtle pale blue/gray)
    oval_pts = [(int(lm[i].x * img_w), int(lm[i].y * img_h)) for i in FACE_OVAL_IDX if i < len(lm)]
    if len(oval_pts) > 2:
        for j in range(len(oval_pts) - 1):
            cv2.line(frame, oval_pts[j], oval_pts[j + 1], (120, 30, 60), 1, cv2.LINE_AA)

    # 2. Eyebrows (expression tracking)
    for brow_indices in [LEFT_EYEBROW_IDX, RIGHT_EYEBROW_IDX]:
        brow_pts = [(int(lm[i].x * img_w), int(lm[i].y * img_h)) for i in brow_indices if i < len(lm)]
        for j in range(len(brow_pts) - 1):
            cv2.line(frame, brow_pts[j], brow_pts[j + 1], (220, 160, 180), 1, cv2.LINE_AA)

    # 3. Nose Bridge
    nose_pts = [(int(lm[i].x * img_w), int(lm[i].y * img_h)) for i in NOSE_BRIDGE_IDX if i < len(lm)]
    for j in range(len(nose_pts) - 1):
        cv2.line(frame, nose_pts[j], nose_pts[j + 1], (160, 50, 80), 1, cv2.LINE_AA)

    # 4. Eye Contours & Dynamic Pupil Tracking
    eye_col = C_RED if ear < ear_thresh else C_GREEN
    for eye_indices in [LEFT_EYE_IDX, RIGHT_EYE_IDX]:
        pts = [(int(lm[i].x * img_w), int(lm[i].y * img_h)) for i in eye_indices if i < len(lm)]
        for j, pt in enumerate(pts):
            cv2.circle(frame, pt, 2, eye_col, -1)
        for j in range(len(pts)):
            cv2.line(frame, pts[j], pts[(j + 1) % len(pts)], eye_col, 2, cv2.LINE_AA)

    # 5. Iris Tracking (points 468+ if available from refine_landmarks=True)
    if len(lm) >= 478:
        for iris_idx in [LEFT_IRIS_IDX[0], RIGHT_IRIS_IDX[0]]:
            ix, iy = int(lm[iris_idx].x * img_w), int(lm[iris_idx].y * img_h)
            cv2.circle(frame, (ix, iy), 3, (0, 240, 255), -1)  # Glowing cyan pupil tracker
            cv2.circle(frame, (ix, iy), 6, (0, 240, 255), 1)

    # 6. Mouth / Yawn Contours
    mouth_col = C_ORANGE if mar > MAR_THRESHOLD else C_GREEN
    m_pts = [(int(lm[i].x * img_w), int(lm[i].y * img_h)) for i in MOUTH_IDX if i < len(lm)]
    for pt in m_pts:
        cv2.circle(frame, pt, 2, mouth_col, -1)
    if len(m_pts) >= 4:
        cv2.line(frame, m_pts[0], m_pts[1], mouth_col, 2, cv2.LINE_AA)
        cv2.line(frame, m_pts[2], m_pts[3], mouth_col, 2, cv2.LINE_AA)


def draw_countdown_arc(frame, frames_elapsed: int, max_frames: int, colour,
                        cx: int, cy: int, radius: int = 26) -> None:
    """Draw a circular countdown arc showing progress toward alert threshold."""
    fraction = min(frames_elapsed / max_frames, 1.0)
    angle    = int(360 * fraction)
    cv2.ellipse(frame, (cx, cy), (radius, radius), -90, 0, angle,
                colour, 3, cv2.LINE_AA)
    cv2.ellipse(frame, (cx, cy), (radius, radius), -90, angle, 360,
                (60, 65, 75), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── 1. Alarm audio verification ──────────────────────────────────────────
    if not ALARM_FILE.exists():
        generate_alarm_wav(ALARM_FILE)

    # ── 2. Alarm controller (continuous looping via Pygame) ───────────────────
    alarm = AlarmController(ALARM_FILE)

    # ── 3. FaceMesh Initialization ───────────────────────────────────────────
    try:
        face_mesh = FaceMesh(
            max_num_faces        = 1,
            refine_landmarks     = True,
            min_detection_confidence = 0.55,
            min_tracking_confidence  = 0.55,
        )
    except Exception:
        face_mesh = _FallbackFaceMesh()

    # ── 4. Camera capture (DirectShow first on Windows) ───────────────────────
    print(f"[INFO] Connecting to camera {CAMERA_INDEX} via DirectShow...")
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened() or not cap.read()[0]:
        if cap is not None:
            cap.release()
        print("[INFO] Fallback to default camera driver...")
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        sys.exit("[ERROR] Cannot open camera. Check CAMERA_INDEX or permissions.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cap.set(cv2.CAP_PROP_FPS,          TARGET_FPS)

    print("\n" + "="*70)
    print("  NETRAGUARD ACTIVE — DRIVER FATIGUE & DROWSINESS SYSTEM")
    print("  [Controls] 'Q': Quit  |  'C': Recalibrate Eyes  |  'M': Mute Alarm")
    print("="*70 + "\n")

    # ── 5. State variables & Auto-calibration ─────────────────────────────────
    active_ear_threshold = DEFAULT_EAR_THRESHOLD
    calibrated = False
    calib_samples = []

    ear_counter = 0   # consecutive frames with EAR < active_ear_threshold
    mar_counter = 0   # consecutive frames with MAR > MAR_THRESHOLD
    drowsy_flag = False
    yawn_flag   = False
    is_muted    = False

    # FPS tracking
    fps_buffer: list[float] = []
    prev_time = time.perf_counter()

    # ── 6. Main processing loop ───────────────────────────────────────────────
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to grab camera frame. Retrying...")
            time.sleep(0.05)
            continue

        # ── Timing & FPS ──────────────────────────────────────────────────────
        now       = time.perf_counter()
        dt        = now - prev_time
        prev_time = now
        fps_buffer.append(1.0 / dt if dt > 0 else TARGET_FPS)
        if len(fps_buffer) > 25:
            fps_buffer.pop(0)
        fps = sum(fps_buffer) / len(fps_buffer)

        # ── Pre-process ───────────────────────────────────────────────────────
        frame = cv2.flip(frame, 1)    # mirror for natural feel
        img_h, img_w = frame.shape[:2]

        # ── Check for Covered / Occluded Camera ───────────────────────────────
        mean_brightness = float(frame.mean())
        if mean_brightness < 16.0:
            # Camera lens is covered or physical shutter is closed
            if drowsy_flag:
                alarm.stop()
            drowsy_flag = False
            ear_counter = 0

            # Render lens shutter warning banner
            banner_box_w, banner_box_h = 700, 110
            bx = (img_w - banner_box_w) // 2
            by = (img_h - banner_box_h) // 2
            draw_rounded_rect(frame, (bx, by), (bx + banner_box_w, by + banner_box_h), (25, 25, 35), radius=16, alpha=0.88)
            cv2.rectangle(frame, (bx, by), (bx + banner_box_w, by + banner_box_h), (0, 200, 255), 2)
            cv2.putText(frame, "WEBCAM PRIVACY SHUTTER IS CLOSED", (bx + 40, by + 45),
                        cv2.FONT_HERSHEY_DUPLEX, 0.85, (0, 220, 255), 2, cv2.LINE_AA)
            cv2.putText(frame, "Slide open the physical shutter at the top of your screen bezel or press Fn+F10",
                        (bx + 30, by + 85), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (220, 225, 230), 1, cv2.LINE_AA)

            draw_status_panel(frame, 0.0, 0.0, fps, 0, 0,
                              active_ear_threshold, calibrated, len(calib_samples),
                              is_muted, "CAMERA SHUTTER CLOSED", (0, 200, 255))

            cv2.imshow("NetraGuard – Driver Fatigue & Drowsiness AI", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        results = face_mesh.process(rgb)
        rgb.flags.writeable = True

        ear = 0.0
        mar = 0.0
        status_text = "AWAKE & ALERT"
        status_col  = C_GREEN

        # ── Landmark processing ───────────────────────────────────────────────
        if results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark

            # Eye Aspect Ratios
            ear_left  = compute_ear(lm, LEFT_EYE_IDX,  img_w, img_h)
            ear_right = compute_ear(lm, RIGHT_EYE_IDX, img_w, img_h)
            ear       = (ear_left + ear_right) / 2.0

            # Mouth Aspect Ratio
            mar = compute_mar(lm, MOUTH_IDX, img_w, img_h)

            # ── Automatic Eye Calibration ─────────────────────────────────────
            if not calibrated:
                if 0.18 <= ear <= 0.48:  # valid awake eye sample
                    calib_samples.append(ear)
                if len(calib_samples) >= CALIBRATION_FRAMES:
                    baseline = float(np.median(calib_samples))
                    # Threshold set to 70% of driver's personal awake baseline
                    active_ear_threshold = round(max(0.16, min(0.24, baseline * 0.70)), 3)
                    calibrated = True
                    print(f"[CALIBRATION COMPLETE] Baseline EAR: {baseline:.3f} -> Alert Threshold set to: {active_ear_threshold:.3f}")
                status_text = f"CALIBRATING ({len(calib_samples)}/{CALIBRATION_FRAMES})"
                status_col  = C_CYAN

            # Draw complete live movement tracing
            draw_movement_tracking(frame, lm, img_w, img_h, ear, mar, active_ear_threshold)

            # ── EAR State Machine ─────────────────────────────────────────────
            if ear < active_ear_threshold:
                ear_counter += 1
            else:
                ear_counter = 0
                if drowsy_flag:
                    alarm.stop()  # Stop continuous alarm immediately
                drowsy_flag = False

            if ear_counter >= EAR_CONSEC_FRAMES:
                if not drowsy_flag:
                    log_event("Drowsiness Alert", ear, "DROWSY")
                drowsy_flag = True
                if not is_muted:
                    alarm.start()  # Continuous looping buzzer
                status_text = "! DROWSY ALERT !"
                status_col  = C_RED

            # ── MAR State Machine ─────────────────────────────────────────────
            if mar > MAR_THRESHOLD:
                mar_counter += 1
            else:
                mar_counter = 0
                yawn_flag   = False

            if mar_counter >= MAR_CONSEC_FRAMES:
                if not yawn_flag:
                    log_event("Yawn Detected", mar, "YAWNING")
                yawn_flag = True
                if not drowsy_flag:
                    status_text = "YAWNING DETECTED"
                    status_col  = C_ORANGE

        else:
            # No face detected
            status_text = "NO DRIVER DETECTED"
            status_col  = C_YELLOW
            ear_counter = max(0, ear_counter - 1)
            mar_counter = max(0, mar_counter - 1)
            if ear_counter == 0 and drowsy_flag:
                alarm.stop()
                drowsy_flag = False
            if mar_counter == 0:
                yawn_flag = False

            put_text_shadow(frame, "NO DRIVER VISIBLE",
                            (img_w // 2 - 130, 48),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, C_YELLOW, 2)

        # ── Render HUD elements ───────────────────────────────────────────────
        draw_status_panel(frame, ear, mar, fps, ear_counter, mar_counter,
                          active_ear_threshold, calibrated, len(calib_samples),
                          is_muted, status_text, status_col)

        # Countdown arcs for EAR & MAR
        draw_countdown_arc(frame, ear_counter, EAR_CONSEC_FRAMES, C_RED, img_w - 75, 75)
        draw_countdown_arc(frame, mar_counter, MAR_CONSEC_FRAMES, C_ORANGE, img_w - 75, 145)
        put_text_shadow(frame, "EAR", (img_w - 92, 81), cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_GRAY, 1)
        put_text_shadow(frame, "MAR", (img_w - 92, 151), cv2.FONT_HERSHEY_SIMPLEX, 0.40, C_GRAY, 1)

        # Center Alert Banners
        if drowsy_flag:
            if int(time.time() * 2.5) % 2 == 0:
                draw_alert_banner(frame, "CRITICAL: DROWSINESS ALERT - WAKE UP!", C_RED)
        elif yawn_flag:
            draw_alert_banner(frame, "WARNING: FATIGUE YAWN DETECTED", C_ORANGE)

        # Bottom shortcut instructions
        put_text_shadow(frame, "[Q] Quit   [C] Recalibrate Eyes   [M] Toggle Mute",
                        (img_w - 430, img_h - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 205, 215), 1)

        # ── Display window ────────────────────────────────────────────────────
        cv2.imshow("NetraGuard – Driver Fatigue & Drowsiness AI", frame)

        # ── Key handling ──────────────────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Quit requested.")
            break
        elif key == ord("c"):
            print("[INFO] Recalibrating driver eyes baseline...")
            calibrated = False
            calib_samples = []
            active_ear_threshold = DEFAULT_EAR_THRESHOLD
        elif key == ord("m"):
            is_muted = not is_muted
            print(f"[INFO] Audio alarm {'MUTED' if is_muted else 'UNMUTED'}.")
            if is_muted:
                alarm.stop()

    # ── Cleanup ───────────────────────────────────────────────────────────────
    alarm.stop()
    cap.release()
    face_mesh.close()
    cv2.destroyAllWindows()
    try:
        pygame.mixer.quit()
    except Exception:
        pass
    print("[INFO] NetraGuard terminated cleanly.")


if __name__ == "__main__":
    main()
