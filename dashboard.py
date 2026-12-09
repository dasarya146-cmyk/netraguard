"""
╔══════════════════════════════════════════════════════════════════════════════╗
║        NetraGuard AI - Driver Fatigue & Safety Telematics System             ║
║                                                                              ║
║  Optimized 30 FPS Streamlit telemetry dashboard:                             ║
║  • 3D Head Pose Estimation (PnP) & Cyber Wireframe Bounding Cube             ║
║  • High-FPS inline Base64 video engine (zero WebSocket lag / buffer=1)       ║
║  • Chart bottleneck fixed: updates every 4 frames (silky smooth video)       ║
║  • Real-time EAR signal line chart (rolling 50-frame deque, no flatlining)   ║
║  • Drowsiness & yawn detection with automated buzzer alert                   ║
║  • Simulated GPS fleet telematics & SOS emergency dispatch escalation        ║
║  • Executive dark crimson / slate in-cabin automotive HUD UI                 ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import base64
import csv
import math
import random
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
try:
    import pygame
except ImportError:
    pygame = None
import streamlit as st
import streamlit.components.v1 as components

try:
    import av
    from streamlit_webrtc import RTCConfiguration, webrtc_streamer
    HAS_WEBRTC = True
except ImportError:
    av = None
    webrtc_streamer = None
    RTCConfiguration = None
    HAS_WEBRTC = False

# ──────────────────────────────────────────────────────────────────────────────
# STABLE MEDIAPIPE IMPORTS (NO ATTRIBUTE ERRORS)
# ──────────────────────────────────────────────────────────────────────────────
import mediapipe as mp
mp_face_mesh = None
mp_drawing = None
try:
    import mediapipe.python.solutions.face_mesh as mp_face_mesh
    import mediapipe.python.solutions.drawing_utils as mp_drawing
except Exception:
    try:
        from mediapipe.solutions import face_mesh as mp_face_mesh
        from mediapipe.solutions import drawing_utils as mp_drawing
    except Exception:
        pass

if mp_face_mesh is None:
    class _FallbackResults:
        def __init__(self, landmarks=None):
            self.multi_face_landmarks = landmarks

    class _FallbackFaceMesh:
        def __init__(self, max_num_faces=1, refine_landmarks=True,
                     min_detection_confidence=0.6, min_tracking_confidence=0.6):
            self.cascade = None
            self.eye_cascade = None
            try:
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                self.cascade = cv2.CascadeClassifier(cascade_path)
                eye_path = cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
                self.eye_cascade = cv2.CascadeClassifier(eye_path)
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
                        lms[1]   = _Pt((fx + fw * 0.5) / img_w, (fy + fh * 0.52) / img_h)
                        lms[152] = _Pt((fx + fw * 0.5) / img_w, (fy + fh * 0.92) / img_h)

                        # Detect eye openness using Haar eye cascade on upper face ROI
                        eyes_open = True
                        if self.eye_cascade is not None and not self.eye_cascade.empty():
                            roi_y1 = fy + int(fh * 0.18)
                            roi_y2 = fy + int(fh * 0.55)
                            eye_roi = gray[roi_y1:roi_y2, fx:fx + fw]
                            if eye_roi.size > 0:
                                min_sz = (max(14, fw // 10), max(14, fh // 12))
                                eyes = self.eye_cascade.detectMultiScale(
                                    eye_roi, scaleFactor=1.1, minNeighbors=3, minSize=min_sz
                                )
                                eyes_open = (len(eyes) > 0)

                        lex, ley = (fx + fw * 0.65) / img_w, (fy + fh * 0.38) / img_h
                        ew = (fw * 0.12) / img_w
                        eh = (fh * 0.038 if eyes_open else fh * 0.010) / img_h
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

    class _MockFaceMeshModule:
        FaceMesh = _FallbackFaceMesh

    mp_face_mesh = _MockFaceMeshModule()


# ──────────────────────────────────────────────────────────────────────────────
# STREAMLIT PAGE CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="NetraGuard AI | In-Cabin Safety Telematics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ──────────────────────────────────────────────────────────────────────────────
# CONSTANTS & PRE-ALLOCATED LANDMARK INDICES
# ──────────────────────────────────────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
LOG_FILE   = BASE_DIR / "driver_logs.csv"
ALARM_FILE = BASE_DIR / "alarm.wav"

# Pre-allocated 468/478 Landmark Indices
LEFT_EYE_IDX   = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX  = [33, 160, 158, 133, 153, 144]
INNER_LIPS_IDX = [13, 14, 78, 308]
FACE_OVAL_IDX  = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
                  397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
                  172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# 3D Head Pose Model Points (generic 3D human face model in mm)
FACE_3D_MODEL_PTS = np.array([
    (0.0, 0.0, 0.0),             # Nose tip (1)
    (0.0, -330.0, -65.0),        # Chin (152)
    (-225.0, 170.0, -135.0),     # Left eye corner (33)
    (225.0, 170.0, -135.0),      # Right eye corner (263)
    (-150.0, -150.0, -125.0),    # Left mouth corner (61)
    (150.0, -150.0, -125.0)      # Right mouth corner (291)
], dtype=np.float64)

# 3D Cyber Wireframe Bounding Box (8 vertices surrounding head in 3D space)
BOX_3D_PTS = np.array([
    (-180.0, -220.0, -80.0),
    (180.0, -220.0, -80.0),
    (180.0, 180.0, -80.0),
    (-180.0, 180.0, -80.0),
    (-180.0, -220.0, 180.0),
    (180.0, -220.0, 180.0),
    (180.0, 180.0, 180.0),
    (-180.0, 180.0, 180.0)
], dtype=np.float64)


# ──────────────────────────────────────────────────────────────────────────────
# EXECUTIVE IN-CABIN HUD STYLING (DARK CRIMSON / SLATE)
# ──────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@500;700;900&family=Rajdhani:wght@600;700&family=Inter:wght@400;500;600;700&display=swap');

    /* Fix Streamlit Header Overlap - Ensure top content is 100% visible */
    header[data-testid="stHeader"] {
        background: rgba(10, 2, 5, 0.85) !important;
        backdrop-filter: blur(8px) !important;
        height: 2.8rem !important;
    }

    /* Generous Container Spacing */
    .block-container {
        padding-top: 3.8rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        max-width: 96% !important;
    }

    /* Global Obsidian / Crimson Backdrop */
    .stApp {
        background: radial-gradient(circle at 50% 10%, #1a050d 0%, #080205 100%) !important;
        color: #f1f5f9;
        font-family: 'Inter', sans-serif;
    }

    /* Header Bar */
    .hud-header {
        background: linear-gradient(135deg, rgba(38, 8, 16, 0.95) 0%, rgba(18, 4, 8, 0.98) 100%);
        border: 1px solid rgba(255, 30, 80, 0.45);
        border-radius: 14px;
        padding: 16px 24px;
        margin-top: 6px;
        margin-bottom: 18px;
        box-shadow: 0 8px 30px rgba(255, 0, 60, 0.22);
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
    }
    .hud-title {
        font-family: 'Orbitron', sans-serif;
        font-size: 1.75rem;
        font-weight: 900;
        letter-spacing: 0.08em;
        background: linear-gradient(90deg, #ff1744 0%, #ff5252 50%, #ff1744 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .hud-subtitle {
        color: #94a3b8;
        font-size: 0.85rem;
        margin-top: 4px;
        font-family: 'Rajdhani', sans-serif;
        font-weight: 600;
        letter-spacing: 0.05em;
    }

    /* Badge Pills */
    .badge-pill {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 14px;
        border-radius: 20px;
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
    }
    .badge-green { background: rgba(0,230,118,0.12); border: 1px solid rgba(0,230,118,0.5); color: #00e676; }
    .badge-amber { background: rgba(255,145,0,0.12); border: 1px solid rgba(255,145,0,0.5); color: #ff9100; }
    .badge-red   { background: rgba(255,23,68,0.14); border: 1px solid rgba(255,23,68,0.5); color: #ff1744; }

    /* Top KPI Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(28, 7, 14, 0.90) !important;
        border: 1px solid rgba(255, 30, 80, 0.38) !important;
        border-radius: 12px !important;
        padding: 10px 14px !important;
        box-shadow: 0 4px 18px rgba(0, 0, 0, 0.45) !important;
        min-height: 76px !important;
    }
    div[data-testid="stMetric"] label {
        color: #94a3b8 !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-size: 0.78rem !important;
        font-weight: 700 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.05em !important;
        white-space: normal !important;
        overflow: visible !important;
    }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-family: 'Orbitron', sans-serif !important;
        font-size: clamp(0.85rem, 1.15vw, 1.2rem) !important;
        font-weight: 800 !important;
        color: #ff3366 !important;
        white-space: normal !important;
        overflow: visible !important;
        line-height: 1.2 !important;
    }

    /* Telemetry & Glassmorphic Cards */
    .hud-card {
        background: rgba(24, 6, 12, 0.85);
        border: 1px solid rgba(255, 30, 80, 0.30);
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 6px 20px rgba(0, 0, 0, 0.45);
        margin: 12px 0;
    }
    .hud-card-title {
        font-family: 'Rajdhani', sans-serif;
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: #94a3b8;
    }

    /* Alert Badges */
    .alert-banner {
        text-align: center;
        padding: 12px 20px;
        border-radius: 10px;
        font-family: 'Orbitron', sans-serif;
        font-size: 0.96rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        margin-bottom: 12px;
    }
    .alert-green { background: rgba(0,230,118,0.12); border: 2px solid #00e676; color: #00e676; }
    .alert-amber { background: rgba(255,145,0,0.12); border: 2px solid #ff9100; color: #ff9100; }
    .alert-red   {
        background: rgba(255,23,68,0.22);
        border: 2px solid #ff1744;
        color: #ff1744;
        animation: hud-alert-glow 0.9s infinite alternate;
    }
    @keyframes hud-alert-glow {
        from { box-shadow: 0 0 10px rgba(255,23,68,0.4); }
        to   { box-shadow: 0 0 28px rgba(255,23,68,0.85); }
    }

    /* SOS Emergency Dispatch Banner */
    .sos-banner {
        background: linear-gradient(135deg, rgba(200, 0, 30, 0.95), rgba(120, 0, 20, 0.98));
        border: 2px solid #ff1744;
        border-radius: 12px;
        padding: 16px 22px;
        margin-bottom: 18px;
        text-align: center;
        animation: hud-alert-glow 0.8s infinite alternate;
    }
    .sos-banner h4 {
        font-family: 'Orbitron', sans-serif;
        color: #ffffff;
        margin: 0 0 6px 0;
        font-size: 1.1rem;
    }
    .sos-banner p {
        color: #ffe4e6;
        font-size: 0.90rem;
        font-weight: 600;
        margin: 4px 0;
    }
    .sos-banner a {
        color: #ffd54f;
        text-decoration: underline;
    }

    /* Action Buttons */
    .stButton>button {
        width: 100% !important;
        background: linear-gradient(135deg, #e11d48 0%, #be123c 50%, #9f1239 100%) !important;
        color: white !important;
        font-family: 'Rajdhani', sans-serif !important;
        font-weight: 700 !important;
        font-size: 0.96rem !important;
        letter-spacing: 0.05em !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 10px !important;
        padding: 10px 18px !important;
        box-shadow: 0 4px 16px rgba(225, 29, 72, 0.4) !important;
        transition: all 0.2s ease !important;
    }
    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 24px rgba(225, 29, 72, 0.65) !important;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background: rgba(14, 3, 6, 0.96) !important;
        border-right: 1px solid rgba(255, 30, 80, 0.25) !important;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# PYGAME CONTINUOUS AUDIO CONTROLLER
# ──────────────────────────────────────────────────────────────────────────────
class ContinuousAlarmController:
    """Thread-safe continuous looping alarm playback via Pygame mixer."""
    def __init__(self, sound_path: Path):
        self.sound_path = sound_path
        self._playing = False
        self._ready = False
        try:
            if pygame is not None:
                pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
                if self.sound_path.exists():
                    pygame.mixer.music.load(str(self.sound_path))
                    self._ready = True
        except Exception:
            pass

    def start(self):
        if self._ready and not self._playing:
            try:
                pygame.mixer.music.play(-1)  # Loop continuously
                self._playing = True
            except Exception:
                pass

    def stop(self):
        if self._ready and self._playing:
            try:
                pygame.mixer.music.stop()
                self._playing = False
            except Exception:
                pass


# ──────────────────────────────────────────────────────────────────────────────
# MATHEMATICAL METRICS (EAR & MAR)
# ──────────────────────────────────────────────────────────────────────────────
def calculate_ear(landmarks, indices: list[int], img_w: int, img_h: int) -> float:
    """Eye Aspect Ratio (EAR) using 6-point model."""
    pts = [np.array([landmarks[i].x * img_w, landmarks[i].y * img_h]) for i in indices]
    p1, p2, p3, p4, p5, p6 = pts
    v1 = math.dist(p2, p6)
    v2 = math.dist(p3, p5)
    horiz = math.dist(p1, p4)
    return (v1 + v2) / (2.0 * horiz) if horiz > 0 else 0.0


def calculate_mar(landmarks, indices: list[int], img_w: int, img_h: int) -> float:
    """Mouth Aspect Ratio (MAR) using 4 inner lip points: [13, 14, 78, 308]."""
    pts = [np.array([landmarks[i].x * img_w, landmarks[i].y * img_h]) for i in indices]
    upper, lower, left, right = pts
    vert = math.dist(upper, lower)
    horiz = math.dist(left, right)
    return vert / horiz if horiz > 0 else 0.0


# ──────────────────────────────────────────────────────────────────────────────
# SIMULATED VEHICLE FLEET TELEMETRY & INCIDENT LOGGING
# ──────────────────────────────────────────────────────────────────────────────
def get_vehicle_telemetry() -> dict:
    """Generate simulated fleet telematics with coordinates and Maps link."""
    base_lat, base_lon = 20.2977, 85.8258
    lat = base_lat + random.uniform(-0.0006, 0.0006)
    lon = base_lon + random.uniform(-0.0006, 0.0006)
    speed = random.randint(64, 72)
    coords = f"{lat:.4f}° N, {lon:.4f}° E"
    maps_url = f"https://www.google.com/maps?q={lat:.4f},{lon:.4f}"
    return {"speed": speed, "coordinates": coords, "maps_url": maps_url}


def log_incident(event_type: str, metric_value: float, status: str, gps_coords: str):
    """Append safety incident row to driver_logs.csv."""
    file_exists = LOG_FILE.exists()
    try:
        with open(LOG_FILE, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["Timestamp", "Event_Type", "Metric_Value", "Status", "GPS_Coordinates"])
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            writer.writerow([ts, event_type, f"{metric_value:.4f}", status, gps_coords])
    except Exception as exc:
        print(f"[WARN] Failed to log incident: {exc}")


def load_recent_incidents(limit: int = 10) -> list:
    """Read recent incident rows from CSV."""
    if not LOG_FILE.exists():
        return []
    rows = []
    try:
        with open(LOG_FILE, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cleaned = {k.strip(): v.strip() for k, v in row.items() if k}
                rows.append(cleaned)
    except Exception:
        pass
    return rows[-limit:][::-1]


# ──────────────────────────────────────────────────────────────────────────────
# FOOLPROOF INLINE BASE64 FRAME ENCODER (BYPASSES ASGI MEDIA CRASHES)
# ──────────────────────────────────────────────────────────────────────────────
def frame_to_html(frame_bgr: np.ndarray) -> str:
    """Encode OpenCV frame directly into an HTML data URL for 100% glitch-free streaming."""
    _, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 72])
    b64 = base64.b64encode(buf).decode("utf-8")
    return (
        f'<img src="data:image/jpeg;base64,{b64}" '
        f'style="width:100%; border-radius:12px; border:2px solid rgba(255, 30, 80, 0.45); '
        f'box-shadow: 0 0 25px rgba(255, 20, 60, 0.25); display:block;">'
    )


# ──────────────────────────────────────────────────────────────────────────────
# VIRTUAL DRIVER SIMULATOR ENGINE (FOR INSTANT DEMO & FAILSAFE)
# ──────────────────────────────────────────────────────────────────────────────
class _SimPt:
    __slots__ = ("x", "y", "z")
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.z = 0.0

class _SimLandmarksWrapper:
    def __init__(self, landmarks):
        self.landmark = landmarks

class _SimResultsWrapper:
    def __init__(self, landmarks):
        self.multi_face_landmarks = [_SimLandmarksWrapper(landmarks)] if landmarks else None

def generate_simulated_driver_frame(scenario: str, frame_num: int, w: int = 640, h: int = 480):
    """Synthesize high-resolution driver animation with blinking eyes, head pose, and yawn."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (w, int(h * 0.68)), (22, 6, 12), -1)

    # Road perspective
    pts_road = np.array([[int(w * 0.20), h], [int(w * 0.46), int(h * 0.68)],
                         [int(w * 0.54), int(h * 0.68)], [int(w * 0.80), h]], np.int32)
    cv2.fillPoly(frame, [pts_road], (36, 14, 22))

    # Animated road dashes
    dash_shift = (frame_num * 8) % 60
    for y_pos in range(int(h * 0.68), h, 50):
        yp = y_pos + dash_shift
        if yp < h - 15:
            cv2.line(frame, (int(w * 0.5), yp), (int(w * 0.5), min(h, yp + 24)), (220, 50, 80), 2)

    # Dashboard & Steering Wheel
    cv2.rectangle(frame, (0, int(h * 0.82)), (w, h), (14, 4, 8), -1)
    cv2.line(frame, (0, int(h * 0.82)), (w, int(h * 0.82)), (120, 25, 45), 2)
    cv2.ellipse(frame, (int(w * 0.5), h + 45), (180, 150), 0, 180, 360, (65, 16, 28), 18)

    # Simulation cycle
    cycle_period = 280
    cycle_idx = frame_num % cycle_period

    if "Auto-Cycle" in scenario:
        if cycle_idx < 85:
            blink = (30 <= cycle_idx <= 33)
            eye_open = 0.08 if blink else (0.95 + 0.05 * math.sin(frame_num * 0.15))
            mouth_open = 0.05
            scenario_tag = "AWAKE (Natural Blinking)"
        elif cycle_idx < 170:
            drowsy_prog = min(1.0, (cycle_idx - 85) / 18.0)
            eye_open = max(0.02, 1.0 - drowsy_prog * 0.98)
            mouth_open = 0.05
            scenario_tag = "! DROWSY MICROSLEEP (Eyes Closed) !"
        elif cycle_idx < 210:
            eye_open = min(1.0, 0.15 + (cycle_idx - 170) / 25.0)
            mouth_open = 0.05
            scenario_tag = "DRIVER ALERT / RECOVERED"
        else:
            eye_open = 0.70
            yawn_shape = math.sin((cycle_idx - 210) / (cycle_period - 210) * math.pi)
            mouth_open = max(0.05, yawn_shape * 0.92)
            scenario_tag = "WARNING: YAWNING DETECTED"
    elif "Drowsy" in scenario:
        eye_open = 0.03
        mouth_open = 0.05
        scenario_tag = "SUSTAINED EYE CLOSURE"
    elif "Yawning" in scenario:
        eye_open = 0.68
        mouth_open = 0.88
        scenario_tag = "SUSTAINED YAWN"
    else:
        blink = (frame_num % 55) in [22, 23, 24]
        eye_open = 0.08 if blink else (0.95 + 0.05 * math.sin(frame_num * 0.1))
        mouth_open = 0.05
        scenario_tag = "AWAKE (Natural Blinking)"

    # Draw Driver Head
    fc_x = int(w * 0.5)
    fc_y = int(h * 0.44)
    fw, fh = 140, 185

    cv2.ellipse(frame, (fc_x, fc_y), (int(fw * 0.95), int(fh * 0.95)), 0, 0, 360, (75, 40, 52), -1)
    cv2.ellipse(frame, (fc_x, fc_y), (int(fw * 0.95), int(fh * 0.95)), 0, 0, 360, (180, 40, 70), 2)

    # Eyes
    eye_span = int(fw * 0.40)
    eye_w = int(fw * 0.22)
    eye_max_h = int(eye_w * 0.62)
    cur_eye_h = max(2, int(eye_max_h * eye_open))
    lex_c, ley_c = fc_x - eye_span, fc_y - int(fh * 0.10)
    rex_c, rey_c = fc_x + eye_span, fc_y - int(fh * 0.10)

    for ex_c in [lex_c, rex_c]:
        cv2.ellipse(frame, (ex_c, ley_c), (eye_w, max(3, cur_eye_h)), 0, 0, 360, (245, 235, 240), -1)
        if cur_eye_h > 4:
            cv2.circle(frame, (ex_c, ley_c), min(cur_eye_h - 1, 8), (55, 25, 30), -1)
            cv2.circle(frame, (ex_c + 2, ley_c - 2), min(3, max(1, cur_eye_h // 4)), (255, 255, 255), -1)
        cv2.ellipse(frame, (ex_c, ley_c), (eye_w, max(3, cur_eye_h)), 0, 0, 360, (120, 30, 50), 2)
        cv2.line(frame, (ex_c - eye_w, ley_c - eye_max_h - 6), (ex_c + eye_w, ley_c - eye_max_h - 10), (50, 15, 25), 3)

    # Mouth
    mw = int(fw * 0.35)
    mouth_max_h = int(fh * 0.32)
    cur_mh = max(3, int(mouth_max_h * mouth_open))
    my_c = fc_y + int(fh * 0.42)
    cv2.ellipse(frame, (fc_x, my_c), (mw, max(3, cur_mh)), 0, 0, 360, (85, 32, 65), -1)
    if cur_mh > 8:
        cv2.ellipse(frame, (fc_x, my_c), (int(mw * 0.8), int(cur_mh * 0.70)), 0, 0, 360, (30, 10, 20), -1)
    cv2.ellipse(frame, (fc_x, my_c), (mw, max(3, cur_mh)), 0, 0, 360, (145, 45, 80), 2)

    # Build 478 Landmark points
    lms = [_SimPt(float(fc_x) / w, float(fc_y) / h) for _ in range(478)]

    # 3D Head Pose Anchor Points (1: Nose, 152: Chin, 33: Left Eye, 263: Right Eye, 61: Left Mouth, 291: Right Mouth)
    lms[1]   = _SimPt(float(fc_x) / w, float(fc_y + fh * 0.10) / h)
    lms[152] = _SimPt(float(fc_x) / w, float(fc_y + fh * 0.46) / h)
    lms[33]  = _SimPt(float(lex_c - eye_w) / w, float(ley_c) / h)
    lms[263] = _SimPt(float(rex_c + eye_w) / w, float(ley_c) / h)
    lms[61]  = _SimPt(float(fc_x - mw) / w, float(my_c) / h)
    lms[291] = _SimPt(float(fc_x + mw) / w, float(my_c) / h)

    # Eye contours for EAR calculation
    lms[160] = _SimPt(float(lex_c - eye_w * 0.35) / w, float(ley_c - cur_eye_h) / h)
    lms[158] = _SimPt(float(lex_c + eye_w * 0.35) / w, float(ley_c - cur_eye_h) / h)
    lms[144] = _SimPt(float(lex_c - eye_w * 0.35) / w, float(ley_c + cur_eye_h) / h)
    lms[153] = _SimPt(float(lex_c + eye_w * 0.35) / w, float(ley_c + cur_eye_h) / h)

    lms[362] = _SimPt(float(rex_c - eye_w) / w, float(ley_c) / h)
    lms[385] = _SimPt(float(rex_c - eye_w * 0.35) / w, float(ley_c - cur_eye_h) / h)
    lms[387] = _SimPt(float(rex_c + eye_w * 0.35) / w, float(ley_c - cur_eye_h) / h)
    lms[380] = _SimPt(float(rex_c - eye_w * 0.35) / w, float(ley_c + cur_eye_h) / h)
    lms[373] = _SimPt(float(rex_c + eye_w * 0.35) / w, float(ley_c + cur_eye_h) / h)

    lms[78]  = _SimPt(float(fc_x - mw * 0.5) / w, float(my_c) / h)
    lms[308] = _SimPt(float(fc_x + mw * 0.5) / w, float(my_c) / h)
    lms[13]  = _SimPt(float(fc_x) / w, float(my_c - cur_mh) / h)
    lms[14]  = _SimPt(float(fc_x) / w, float(my_c + cur_mh) / h)

    cv2.rectangle(frame, (165, 16), (w - 16, 46), (28, 10, 18), -1)
    cv2.rectangle(frame, (165, 16), (w - 16, 46), (255, 30, 80), 1)
    cv2.putText(frame, f"VIRTUAL SIMULATOR: {scenario_tag}", (175, 36),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 60, 100), 1, cv2.LINE_AA)

    return frame, lms


# ──────────────────────────────────────────────────────────────────────────────
# 3D HEAD POSE PROJECTION & ON-FRAME VISUAL HUD ENGINE
# ──────────────────────────────────────────────────────────────────────────────
def draw_3d_head_pose_and_hud(frame, landmarks, ear: float, mar: float,
                              ear_thresh: float, mar_thresh: float,
                              is_drowsy: bool, is_yawning: bool):
    """Render 3D Head Pose Wireframe Cube, Gaze Vector (PnP), facial mesh, and metrics."""
    h, w = frame.shape[:2]

    # ── 1. 3D Head Pose Orientation Vector & Wireframe Cube (cv2.solvePnP) ────
    try:
        pnp_indices = [1, 152, 33, 263, 61, 291]
        if all(idx < len(landmarks) for idx in pnp_indices):
            image_pts = np.array([
                (landmarks[idx].x * w, landmarks[idx].y * h) for idx in pnp_indices
            ], dtype=np.float64)

            focal_len = w
            cam_mat = np.array([[focal_len, 0, w / 2.0],
                                [0, focal_len, h / 2.0],
                                [0, 0, 1.0]], dtype=np.float64)
            dist_coeffs = np.zeros((4, 1), dtype=np.float64)

            success, rvec, tvec = cv2.solvePnP(
                FACE_3D_MODEL_PTS, image_pts, cam_mat, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                # 3D Gaze / Orientation Nose Ray (points forward in 3D space)
                nose_axis = np.array([(0.0, 0.0, 160.0)], dtype=np.float64)
                nose_proj, _ = cv2.projectPoints(nose_axis, rvec, tvec, cam_mat, dist_coeffs)
                p_nose = (int(image_pts[0][0]), int(image_pts[0][1]))
                p_proj = (int(nose_proj[0][0][0]), int(nose_proj[0][0][1]))

                ray_col = (0, 0, 255) if is_drowsy else (255, 235, 0)  # Bright cyan / red
                cv2.line(frame, p_nose, p_proj, ray_col, 3, cv2.LINE_AA)
                cv2.circle(frame, p_proj, 5, ray_col, -1)

                # 3D Cyber Wireframe Bounding Box (8 vertices around head)
                box_proj, _ = cv2.projectPoints(BOX_3D_PTS, rvec, tvec, cam_mat, dist_coeffs)
                box_pts = [(int(p[0][0]), int(p[0][1])) for p in box_proj]

                box_col = (0, 0, 255) if is_drowsy else (220, 180, 0)  # Bright cyan
                # Draw front and back rectangles + connecting pillars
                for j in range(4):
                    cv2.line(frame, box_pts[j], box_pts[(j + 1) % 4], box_col, 2, cv2.LINE_AA)
                    cv2.line(frame, box_pts[4 + j], box_pts[4 + (j + 1) % 4], box_col, 2, cv2.LINE_AA)
                    cv2.line(frame, box_pts[j], box_pts[4 + j], box_col, 1, cv2.LINE_AA)

                # 3D Depth HUD Label
                cv2.putText(frame, "3D POSE MATRIX", (max(16, box_pts[0][0]), max(64, box_pts[0][1] - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, box_col, 1, cv2.LINE_AA)
    except Exception:
        pass

    # ── 2. Subtle Face Oval Mesh Contour ──────────────────────────────────────
    oval_pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in FACE_OVAL_IDX if i < len(landmarks)]
    for j in range(len(oval_pts) - 1):
        cv2.line(frame, oval_pts[j], oval_pts[j + 1], (110, 25, 50), 1, cv2.LINE_AA)

    # ── 3. Eye Landmark Tracking & Bounding Polygons ───────────────────────────
    eye_color = (0, 0, 255) if ear < ear_thresh else (0, 235, 120)
    for eye_idx in [LEFT_EYE_IDX, RIGHT_EYE_IDX]:
        pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in eye_idx if i < len(landmarks)]
        for pt in pts:
            cv2.circle(frame, pt, 2, eye_color, -1)
        for j in range(len(pts)):
            cv2.line(frame, pts[j], pts[(j + 1) % len(pts)], eye_color, 2, cv2.LINE_AA)

    # ── 4. Inner Mouth Tracking Contour ───────────────────────────────────────
    mouth_color = (0, 140, 255) if mar > mar_thresh else (0, 235, 120)
    m_pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in INNER_LIPS_IDX if i < len(landmarks)]
    for pt in m_pts:
        cv2.circle(frame, pt, 3, mouth_color, -1)
    if len(m_pts) >= 4:
        cv2.line(frame, m_pts[0], m_pts[1], mouth_color, 2, cv2.LINE_AA)  # 13 to 14
        cv2.line(frame, m_pts[2], m_pts[3], mouth_color, 2, cv2.LINE_AA)  # 78 to 308

    # ── 5. Floating Numerical HUD Badges ──────────────────────────────────────
    cv2.rectangle(frame, (16, 16), (150, 52), (22, 6, 12), -1)
    cv2.rectangle(frame, (16, 16), (150, 52), eye_color, 1)
    cv2.putText(frame, f"EAR: {ear:.3f}", (24, 40), cv2.FONT_HERSHEY_DUPLEX, 0.55, eye_color, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (16, 62), (150, 98), (22, 6, 12), -1)
    cv2.rectangle(frame, (16, 62), (150, 98), mouth_color, 1)
    cv2.putText(frame, f"MAR: {mar:.3f}", (24, 86), cv2.FONT_HERSHEY_DUPLEX, 0.55, mouth_color, 1, cv2.LINE_AA)

    # ── 6. In-Frame Alert Banners ─────────────────────────────────────────────
    font = cv2.FONT_HERSHEY_DUPLEX
    if is_drowsy:
        banner = "! DROWSY ALERT - ALARM ACTIVE !"
        (tw, th), _ = cv2.getTextSize(banner, font, 0.80, 2)
        bx = (w - tw) // 2
        by = h - 30
        cv2.rectangle(frame, (bx - 14, by - th - 8), (bx + tw + 14, by + 8), (0, 0, 220), -1)
        cv2.putText(frame, banner, (bx, by), font, 0.80, (255, 255, 255), 2, cv2.LINE_AA)
    elif is_yawning:
        banner = "! WARNING: YAWNING DETECTED !"
        (tw, th), _ = cv2.getTextSize(banner, font, 0.75, 2)
        bx = (w - tw) // 2
        by = h - 30
        cv2.rectangle(frame, (bx - 14, by - th - 8), (bx + tw + 14, by + 8), (0, 140, 255), -1)
        cv2.putText(frame, banner, (bx, by), font, 0.75, (255, 255, 255), 2, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────────────────────
# MAIN APPLICATION ROUTINE
# ──────────────────────────────────────────────────────────────────────────────
def main():
    # ── Session State Initialization ──────────────────────────────────────────
    if "ear_history" not in st.session_state or not isinstance(st.session_state.ear_history, deque):
        st.session_state.ear_history = deque([0.28] * 50, maxlen=50)
    if "thresh_history" not in st.session_state or not isinstance(st.session_state.thresh_history, deque):
        st.session_state.thresh_history = deque([0.20] * 50, maxlen=50)
    if "total_incidents" not in st.session_state:
        st.session_state.total_incidents = 0
    if "drowsy_event_count" not in st.session_state:
        st.session_state.drowsy_event_count = 0
    if "is_muted" not in st.session_state:
        st.session_state.is_muted = False
    if "last_valid_ear" not in st.session_state:
        st.session_state.last_valid_ear = 0.28

    # ── Top Bar Header (100% visible, generous top padding) ───────────────────
    st.markdown("""
    <div class="hud-header">
        <div>
            <div class="hud-title">🛡️ NETRAGUARD AI</div>
            <div class="hud-subtitle">IN-CABIN SAFETY TELEMATICS · 3D HEAD POSE & DRIVER FATIGUE MONITORING</div>
        </div>
        <div style="display: flex; gap: 10px; align-items: center; flex-wrap: wrap;">
            <span class="badge-pill badge-green">● 3D Head Pose Matrix</span>
            <span class="badge-pill badge-green">● 640x480 (30 FPS)</span>
            <span class="badge-pill badge-amber">● GPS Telematics: Active</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Top KPI Metric Cards (5 Columns) ──────────────────────────────────────
    kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
    kpi_status    = kpi_col1.empty()
    kpi_ear       = kpi_col2.empty()
    kpi_mar       = kpi_col3.empty()
    kpi_incidents = kpi_col4.empty()
    kpi_fps       = kpi_col5.empty()

    # Initial Static KPI State
    kpi_status.metric("Driver Status", "INITIALIZING")
    kpi_ear.metric("Current EAR", f"{st.session_state.ear_history[-1]:.3f}")
    kpi_mar.metric("Current MAR", "0.000")
    kpi_incidents.metric("Total Incidents", str(st.session_state.total_incidents))
    kpi_fps.metric("Camera FPS", "30.0")

    st.markdown("<div style='margin-bottom: 14px;'></div>", unsafe_allow_html=True)

    # ── Sidebar Controls ──────────────────────────────────────────────────────
    st.sidebar.markdown("### 🎛️ Telematics Controls")
    st.sidebar.caption("NetraGuard Real-Time Core")
    st.sidebar.markdown("---")

    feed_source = st.sidebar.selectbox(
        "📹 Video Feed Source",
        ["Browser Webcam (WebRTC)", "Hardware Webcam (Live 30 FPS)", "Virtual Driver Simulator (Demo)"],
        index=0
    )

    sim_scenario = "Auto-Cycle (Awake -> Drowsy -> Yawn)"
    cam_index = 0
    if "Simulator" in feed_source:
        sim_scenario = st.sidebar.selectbox(
            "Driver Scenario State",
            [
                "Auto-Cycle (Awake -> Drowsy -> Yawn)",
                "Awake (Natural Blinking)",
                "Drowsy (Eyes Closed -> Alert)",
                "Yawning (Mouth Open -> Alert)"
            ],
            index=0
        )
    elif "Hardware" in feed_source:
        cam_index = st.sidebar.number_input("Webcam Hardware Index", min_value=0, max_value=5, value=0, step=1)

    st.sidebar.markdown("### 🎯 Detection Thresholds")
    ear_threshold = st.sidebar.slider(
        "EAR Cutoff (Eye Closure)",
        min_value=0.14, max_value=0.30, value=0.20, step=0.01,
        help="Values below this threshold count toward drowsy closure."
    )
    ear_consec_frames = st.sidebar.slider(
        "Drowsy Alarm Delay (Frames)",
        min_value=10, max_value=50, value=20, step=1,
        help="20 consecutive frames at ~25-30 FPS = ~0.8 to 1.0 second."
    )
    mar_threshold = st.sidebar.slider(
        "MAR Threshold (Yawning)",
        min_value=0.45, max_value=0.85, value=0.60, step=0.01
    )
    mar_consec_frames = st.sidebar.slider(
        "Yawn Trigger Delay (Frames)",
        min_value=5, max_value=30, value=15, step=1
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🔊 System Audio")
    enable_audio = st.sidebar.checkbox("Enable Audio Buzzer (Desktop + Browser)", value=True)
    if st.sidebar.button("🔊 Test / Unlock Browser Audio"):
        components.html(
            """<script>
            (function() {
                try {
                    var host = window.parent || window;
                    var Ctx = host.AudioContext || host.webkitAudioContext || window.AudioContext || window.webkitAudioContext;
                    if (!Ctx) return;
                    var ctx = host._ngAudioCtx || new Ctx();
                    host._ngAudioCtx = ctx;
                    if (ctx.state === 'suspended') ctx.resume();
                    var osc = ctx.createOscillator();
                    var gain = ctx.createGain();
                    osc.type = 'sawtooth';
                    osc.frequency.setValueAtTime(880, ctx.currentTime);
                    gain.gain.setValueAtTime(0.15, ctx.currentTime);
                    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.25);
                    osc.connect(gain);
                    gain.connect(ctx.destination);
                    osc.start();
                    osc.stop(ctx.currentTime + 0.25);
                } catch (e) {}
            })();
            </script>""",
            height=0,
        )

    if st.sidebar.button("🔇 Toggle Buzzer Mute"):
        st.session_state.is_muted = not st.session_state.is_muted
        st.sidebar.info(f"Buzzer {'Muted' if st.session_state.is_muted else 'Unmuted'}")

    st.sidebar.markdown("---")
    st.sidebar.caption("NetraGuard AI Academic Telematics · 2026")

    # ── Prominent SOS Emergency Dispatch Placeholder ──────────────────────────
    sos_placeholder = st.empty()

    # ═══════════════════════════════════════════════════════════════════════════
    # MAIN GRID: 2 Balanced Columns
    # ═══════════════════════════════════════════════════════════════════════════
    col_video, col_analytics = st.columns([1, 1], gap="medium")

    # ── RIGHT COLUMN: Real-Time EAR Signal Chart + Telemetry + Incident Log ───
    with col_analytics:
        st.markdown("#### 📈 Real-Time EAR Signal (Rolling 50 Frames)")
        chart_placeholder = st.empty()

        # Render initial chart immediately so there is never a flat or broken container
        chart_init_df = pd.DataFrame({
            "EAR": list(st.session_state.ear_history),
            "Threshold": list(st.session_state.thresh_history)
        })
        chart_placeholder.line_chart(chart_init_df, height=230, color=["#ff1744", "#38bdf8"])

        # Simulated Fleet Telemetry Card
        telem = get_vehicle_telemetry()
        st.markdown(f"""
        <div class="hud-card">
            <div class="hud-card-title">📡 Simulated Fleet Telemetry</div>
            <div style="display: flex; gap: 24px; align-items: center; margin-top: 8px;">
                <div>
                    <span style="font-family: 'Orbitron', sans-serif; font-size: 1.45rem; font-weight: 800; color: #ff5252;">
                        {telem['speed']} km/h
                    </span>
                    <span style="font-size: 0.8rem; color: #94a3b8; margin-left: 4px;">VEHICLE SPEED</span>
                </div>
                <div>
                    <div style="font-family: 'Rajdhani', sans-serif; font-size: 0.95rem; font-weight: 700; color: #cbd5e1;">
                        📍 <a href="{telem['maps_url']}" target="_blank" style="color: #ffd54f; text-decoration: underline;">
                            {telem['coordinates']}
                        </a>
                    </div>
                    <div style="font-size: 0.75rem; color: #94a3b8;">LIVE EDGE GPS COORDINATES</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Incident Log Table
        st.markdown("#### 📋 Incident Log Table")
        log_placeholder = st.empty()
        recents = load_recent_incidents(limit=8)
        if recents:
            df_log = pd.DataFrame(recents)
            disp_cols = [c for c in ["Timestamp", "Event_Type", "Metric_Value", "Status", "GPS_Coordinates"] if c in df_log.columns]
            log_placeholder.dataframe(df_log[disp_cols], hide_index=True, height=210)
        else:
            log_placeholder.info("No incidents logged yet. Facial monitoring active.")

    # ── LEFT COLUMN: Live Camera Feed + Controls ──────────────────────────────
    with col_video:
        st.markdown("#### 📹 Live In-Cabin Camera Feed (3D Pose Matrix)")
        alert_badge_placeholder = st.empty()
        buzzer_placeholder = st.empty()
        alert_badge_placeholder.markdown('<div class="alert-banner alert-green">✅ DRIVER ATTENTIVE</div>', unsafe_allow_html=True)

        cam_placeholder = st.empty()

        # Initial crisp placeholder so container is never blank or collapsed
        cam_placeholder.markdown("""
        <div style="height: 360px; width: 100%; border-radius: 12px; background: rgba(22, 6, 12, 0.90); border: 2px dashed rgba(255, 30, 80, 0.45); display: flex; flex-direction: column; align-items: center; justify-content: center; color: #ff5252; font-family: 'Orbitron', sans-serif;">
            <div style="font-size: 2.2rem; margin-bottom: 8px;">📹</div>
            <div style="font-size: 1.0rem; letter-spacing: 0.08em;">STARTING IN-CABIN VIDEO STREAM...</div>
            <div style="font-size: 0.8rem; color: #94a3b8; font-family: 'Rajdhani', sans-serif; margin-top: 6px;">Camera engine warming up at 30 FPS</div>
        </div>
        """, unsafe_allow_html=True)

        # Start / Stop Toggle Control
        c_toggle, c_reset = st.columns([1, 1])
        with c_toggle:
            run_cam = st.toggle("🟢 Activate Live Camera Engine", value=True)
        with c_reset:
            if st.button("🔄 Reset Incident Counters"):
                st.session_state.total_incidents = 0
                st.session_state.drowsy_event_count = 0
                st.toast("Incidents reset to 0.")

    if not run_cam:
        cam_placeholder.info("⏸️ Camera engine paused. Toggle 'Activate Live Camera Engine' above to resume.")
        return

    # ──────────────────────────────────────────────────────────────────────────
    # BROWSER WEBCAM (WEBRTC) MODE — PROMPTS BROWSER CAMERA PERMISSION
    # ──────────────────────────────────────────────────────────────────────────
    if "Browser Webcam" in feed_source:
        if not HAS_WEBRTC:
            cam_placeholder.error("`streamlit-webrtc` is not installed. Switch to Virtual Simulator or install `streamlit-webrtc`.")
            return

        if "webrtc_state" not in st.session_state:
            st.session_state.webrtc_state = {
                "lock": threading.Lock(),
                "ear": 0.28,
                "mar": 0.0,
                "status": "SEARCHING",
                "ear_counter": 0,
                "mar_counter": 0,
                "drowsy_active": False,
                "yawn_active": False,
                "new_drowsy": False,
                "new_yawn": False,
                "fps": 0.0,
                "prev_t": time.perf_counter(),
                "ear_history": deque([0.28] * 50, maxlen=50),
                "face_mesh": mp_face_mesh.FaceMesh(
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=0.50,
                    min_tracking_confidence=0.50,
                ),
            }

        wstate = st.session_state.webrtc_state
        _ear_t = float(ear_threshold)
        _ear_f = int(ear_consec_frames)
        _mar_t = float(mar_threshold)
        _mar_f = int(mar_consec_frames)

        def video_frame_callback(frame):
            img = frame.to_ndarray(format="bgr24")
            img = cv2.flip(img, 1)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            with wstate["lock"]:
                results = wstate["face_mesh"].process(rgb)
                now_t = time.perf_counter()
                dt = max(now_t - wstate["prev_t"], 1e-5)
                wstate["prev_t"] = now_t
                wstate["fps"] = 0.85 * wstate["fps"] + 0.15 * (1.0 / dt)

                if results.multi_face_landmarks:
                    lms = results.multi_face_landmarks[0].landmark
                    ih, iw = img.shape[:2]
                    l_ear = calculate_ear(lms, LEFT_EYE_IDX, iw, ih)
                    r_ear = calculate_ear(lms, RIGHT_EYE_IDX, iw, ih)
                    ear_v = (l_ear + r_ear) * 0.5
                    mar_v = calculate_mar(lms, INNER_LIPS_IDX, iw, ih)

                    if ear_v < _ear_t:
                        wstate["ear_counter"] += 1
                    else:
                        wstate["ear_counter"] = 0
                        wstate["drowsy_active"] = False

                    if wstate["ear_counter"] >= _ear_f:
                        if not wstate["drowsy_active"]:
                            wstate["new_drowsy"] = True
                        wstate["drowsy_active"] = True

                    if mar_v > _mar_t:
                        wstate["mar_counter"] += 1
                    else:
                        wstate["mar_counter"] = 0
                        wstate["yawn_active"] = False

                    if wstate["mar_counter"] >= _mar_f:
                        if not wstate["yawn_active"]:
                            wstate["new_yawn"] = True
                        wstate["yawn_active"] = True

                    if wstate["drowsy_active"]:
                        st_txt = "DROWSY ALERT"
                    elif wstate["yawn_active"]:
                        st_txt = "WARNING: YAWNING"
                    else:
                        st_txt = "AWAKE"

                    wstate["ear"] = ear_v
                    wstate["mar"] = mar_v
                    wstate["status"] = st_txt
                    wstate["ear_history"].append(float(ear_v))
                    draw_3d_head_pose_and_hud(
                        img, lms, ear_v, mar_v, _ear_t, _mar_t,
                        wstate["drowsy_active"], wstate["yawn_active"]
                    )
                else:
                    wstate["status"] = "SEARCHING"
                    wstate["ear_counter"] = max(0, wstate["ear_counter"] - 1)
                    wstate["mar_counter"] = max(0, wstate["mar_counter"] - 1)
                    wstate["drowsy_active"] = False
                    wstate["yawn_active"] = False

            return av.VideoFrame.from_ndarray(img, format="bgr24")

        cam_placeholder.empty()
        with col_video:
            st.info("👇 Click **START** below and allow browser **Camera** permission to begin live detection.")
            ctx = webrtc_streamer(
                key="netraguard-webrtc",
                video_frame_callback=video_frame_callback,
                rtc_configuration=RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )

        last_buzz_t = 0.0
        while ctx.state.playing:
            with wstate["lock"]:
                cur_ear = wstate["ear"]
                cur_mar = wstate["mar"]
                cur_status = wstate["status"]
                cur_fps = wstate["fps"]
                is_drowsy = wstate["drowsy_active"]
                is_yawn = wstate["yawn_active"]
                new_d = wstate["new_drowsy"]
                new_y = wstate["new_y"]
                wstate["new_drowsy"] = False
                wstate["new_y"] = False
                ear_hist = list(wstate["ear_history"])

            if new_d:
                st.session_state.total_incidents += 1
                st.session_state.drowsy_event_count += 1
                cur_telem = get_vehicle_telemetry()
                log_incident("DROWSY ALERT", cur_ear, "CRITICAL", cur_telem["coordinates"])
            if new_y:
                st.session_state.total_incidents += 1
                cur_telem = get_vehicle_telemetry()
                log_incident("WARNING: YAWNING", cur_mar, "WARNING", cur_telem["coordinates"])

            if is_drowsy:
                alert_badge_placeholder.markdown('<div class="alert-banner alert-red">🚨 DROWSY ALERT — ALARM ACTIVE</div>', unsafe_allow_html=True)
                if enable_audio and not st.session_state.is_muted and (time.time() - last_buzz_t >= 1.2):
                    last_buzz_t = time.time()
                    with buzzer_placeholder:
                        components.html(
                            f"""<script>
                            (function() {{
                                try {{
                                    var host = window.parent || window;
                                    var Ctx = host.AudioContext || host.webkitAudioContext || window.AudioContext || window.webkitAudioContext;
                                    if (!Ctx) return;
                                    var ctx = host._ngAudioCtx || new Ctx();
                                    host._ngAudioCtx = ctx;
                                    if (ctx.state === 'suspended') ctx.resume();
                                    var osc = ctx.createOscillator();
                                    var gain = ctx.createGain();
                                    osc.type = 'sawtooth';
                                    osc.frequency.setValueAtTime(880, ctx.currentTime);
                                    gain.gain.setValueAtTime(0.18, ctx.currentTime);
                                    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.45);
                                    osc.connect(gain);
                                    gain.connect(ctx.destination);
                                    osc.start();
                                    osc.stop(ctx.currentTime + 0.45);
                                }} catch (e) {{}}
                            }})();
                            </script><!-- {last_buzz_t} -->""",
                            height=0,
                        )
            elif is_yawn:
                buzzer_placeholder.empty()
                alert_badge_placeholder.markdown('<div class="alert-banner alert-amber">😮 WARNING: YAWNING DETECTED</div>', unsafe_allow_html=True)
            elif cur_status == "SEARCHING":
                buzzer_placeholder.empty()
                alert_badge_placeholder.markdown('<div class="alert-banner alert-amber">🔍 SEARCHING FOR DRIVER...</div>', unsafe_allow_html=True)
            else:
                buzzer_placeholder.empty()
                alert_badge_placeholder.markdown('<div class="alert-banner alert-green">✅ DRIVER ATTENTIVE</div>', unsafe_allow_html=True)

            chart_df = pd.DataFrame({
                "EAR": ear_hist,
                "Threshold": [_ear_t] * len(ear_hist),
            })
            chart_placeholder.line_chart(chart_df, height=230, color=["#ff1744", "#38bdf8"])
            kpi_status.metric("Driver Status", cur_status)
            kpi_ear.metric("Current EAR", f"{cur_ear:.3f}")
            kpi_mar.metric("Current MAR", f"{cur_mar:.3f}")
            kpi_incidents.metric("Total Incidents", str(st.session_state.total_incidents))
            kpi_fps.metric("Camera FPS", f"{cur_fps:.1f}")

            if st.session_state.drowsy_event_count >= 3:
                sos_telem = get_vehicle_telemetry()
                sos_placeholder.markdown(f"""
                <div class="sos-banner">
                    <h4>🚨 CRITICAL VIOLATION: EMERGENCY FLEET DISPATCH</h4>
                    <p>Automated SOS dispatched to <strong>Fleet Manager & Emergency Services</strong> with Live Telemetry.</p>
                    <p>📍 Driver Coordinates: <a href="{sos_telem['maps_url']}" target="_blank">{sos_telem['coordinates']}</a>
                       &nbsp;|&nbsp; 🚗 Vehicle Speed: <strong>{sos_telem['speed']} km/h</strong>
                       &nbsp;|&nbsp; ⚠️ Cumulative Drowsy Violations: <strong>{st.session_state.drowsy_event_count}</strong>
                    </p>
                </div>
                """, unsafe_allow_html=True)

            time.sleep(0.25)
        return

    # ──────────────────────────────────────────────────────────────────────────
    # CAMERA / SIMULATOR HARDWARE INITIALIZATION
    # ──────────────────────────────────────────────────────────────────────────
    is_simulator = ("Simulator" in feed_source)
    cap = None

    if not is_simulator:
        cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW)
        if not cap.isOpened() or not cap.read()[0]:
            if cap is not None:
                cap.release()
            cap = cv2.VideoCapture(int(cam_index))

        # If hardware camera fails, automatically fallback to simulator
        if not cap.isOpened() or not cap.read()[0]:
            if cap is not None:
                cap.release()
            cap = None
            is_simulator = True
            st.toast("⚠️ Hardware webcam not responding. Switched automatically to Virtual Driver Simulator.")

    if not is_simulator and cap is not None:
        # Zero-lag buffer & standard 640x480 resolution for high-FPS execution
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Initialize FaceMesh with max_num_faces=1 for high efficiency
    face_mesh = mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.50,
        min_tracking_confidence=0.50
    )

    alarm = ContinuousAlarmController(ALARM_FILE)

    ear_counter = 0
    mar_counter = 0
    drowsy_active = False
    yawn_active   = False
    prev_time     = time.perf_counter()
    fps_history   = deque(maxlen=20)
    last_browser_buzz_t = 0.0

    try:
        # High-FPS streaming loop
        for frame_counter in range(1, 10000):
            if is_simulator:
                frame, sim_landmarks = generate_simulated_driver_frame(sim_scenario, frame_counter, 640, 480)
                results = _SimResultsWrapper(sim_landmarks)
            else:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.015)
                    continue

                frame = cv2.flip(frame, 1)
                h, w = frame.shape[:2]
                if w != 640 or h != 480:
                    frame = cv2.resize(frame, (640, 480))
                    h, w = 480, 640

                # Check for closed physical privacy shutter (black frame)
                if float(frame.mean()) < 16.0:
                    if drowsy_active:
                        alarm.stop()
                    drowsy_active = False
                    ear_counter = 0
                    cv2.rectangle(frame, (int(w * 0.1), int(h * 0.35)), (int(w * 0.9), int(h * 0.65)), (25, 6, 12), -1)
                    cv2.rectangle(frame, (int(w * 0.1), int(h * 0.35)), (int(w * 0.9), int(h * 0.65)), (255, 30, 80), 2)
                    cv2.putText(frame, "WEBCAM PRIVACY SHUTTER IS CLOSED", (int(w * 0.11), int(h * 0.48)),
                                cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 40, 80), 2, cv2.LINE_AA)
                    cv2.putText(frame, "Slide open physical webcam shutter or switch to Simulator in sidebar",
                                (int(w * 0.08), int(h * 0.56)), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (230, 210, 220), 1, cv2.LINE_AA)
                    cam_placeholder.markdown(frame_to_html(frame), unsafe_allow_html=True)
                    alert_badge_placeholder.markdown('<div class="alert-banner alert-amber">⚠️ SHUTTER CLOSED</div>', unsafe_allow_html=True)
                    time.sleep(0.04)
                    continue

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = face_mesh.process(rgb)
                rgb.flags.writeable = True

            # Calculate live FPS
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            cur_fps = 1.0 / dt if dt > 0 else 30.0
            fps_history.append(cur_fps)
            avg_fps = sum(fps_history) / len(fps_history)

            h, w = frame.shape[:2]
            status_text = "AWAKE"

            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark

                # Compute EAR and MAR metrics
                ear_l = calculate_ear(landmarks, LEFT_EYE_IDX, w, h)
                ear_r = calculate_ear(landmarks, RIGHT_EYE_IDX, w, h)
                ear   = (ear_l + ear_r) / 2.0
                mar   = calculate_mar(landmarks, INNER_LIPS_IDX, w, h)

                st.session_state.last_valid_ear = ear

                # Drowsiness detection logic
                if ear < ear_threshold:
                    ear_counter += 1
                else:
                    ear_counter = 0
                    if drowsy_active:
                        alarm.stop()
                    drowsy_active = False

                if ear_counter >= ear_consec_frames:
                    if not drowsy_active:
                        # New drowsy incident trigger
                        st.session_state.total_incidents += 1
                        st.session_state.drowsy_event_count += 1
                        cur_telem = get_vehicle_telemetry()
                        log_incident("DROWSY ALERT", ear, "CRITICAL", cur_telem["coordinates"])
                    drowsy_active = True
                    status_text = "DROWSY ALERT"
                    if enable_audio and not st.session_state.is_muted:
                        alarm.start()

                # Yawning detection logic
                if mar > mar_threshold:
                    mar_counter += 1
                else:
                    mar_counter = 0
                    yawn_active = False

                if mar_counter >= mar_consec_frames:
                    if not yawn_active:
                        st.session_state.total_incidents += 1
                        cur_telem = get_vehicle_telemetry()
                        log_incident("WARNING: YAWNING", mar, "WARNING", cur_telem["coordinates"])
                    yawn_active = True
                    if not drowsy_active:
                        status_text = "WARNING: YAWNING"

                # Draw 3D Head Pose Cube, Gaze Vector & facial mesh overlays
                draw_3d_head_pose_and_hud(frame, landmarks, ear, mar, ear_threshold, mar_threshold, drowsy_active, yawn_active)

            else:
                status_text = "SEARCHING"
                # Hold previous valid EAR so the line chart doesn't artificially flatline at 0.00
                ear = st.session_state.last_valid_ear
                mar = 0.0
                ear_counter = max(0, ear_counter - 1)
                mar_counter = max(0, mar_counter - 1)
                if drowsy_active:
                    alarm.stop()
                drowsy_active = False
                yawn_active = False

            # ── Append to Rolling 50-Frame History Deque ──────────────────────
            st.session_state.ear_history.append(float(ear))
            st.session_state.thresh_history.append(float(ear_threshold))

            # ── Push Video Frame via High-FPS Inline Base64 Data URL (EVERY FRAME)
            cam_placeholder.markdown(frame_to_html(frame), unsafe_allow_html=True)

            # ── Update Alert Status Banner & Browser Buzzer ───────────────────
            if drowsy_active:
                alert_badge_placeholder.markdown('<div class="alert-banner alert-red">🚨 DROWSY ALERT — ALARM ACTIVE</div>', unsafe_allow_html=True)
                if enable_audio and not st.session_state.is_muted and (time.time() - last_browser_buzz_t >= 1.2):
                    last_browser_buzz_t = time.time()
                    with buzzer_placeholder:
                        components.html(
                            f"""<script>
                            (function() {{
                                try {{
                                    var host = window.parent || window;
                                    var Ctx = host.AudioContext || host.webkitAudioContext || window.AudioContext || window.webkitAudioContext;
                                    if (!Ctx) return;
                                    var ctx = host._ngAudioCtx || new Ctx();
                                    host._ngAudioCtx = ctx;
                                    if (ctx.state === 'suspended') ctx.resume();
                                    var osc = ctx.createOscillator();
                                    var gain = ctx.createGain();
                                    osc.type = 'sawtooth';
                                    osc.frequency.setValueAtTime(880, ctx.currentTime);
                                    gain.gain.setValueAtTime(0.18, ctx.currentTime);
                                    gain.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.45);
                                    osc.connect(gain);
                                    gain.connect(ctx.destination);
                                    osc.start();
                                    osc.stop(ctx.currentTime + 0.45);
                                }} catch (e) {{}}
                            }})();
                            </script><!-- {last_browser_buzz_t} -->""",
                            height=0,
                        )
            elif yawn_active:
                buzzer_placeholder.empty()
                alert_badge_placeholder.markdown('<div class="alert-banner alert-amber">😮 WARNING: YAWNING DETECTED</div>', unsafe_allow_html=True)
            elif status_text == "SEARCHING":
                buzzer_placeholder.empty()
                alert_badge_placeholder.markdown('<div class="alert-banner alert-amber">🔍 SEARCHING FOR DRIVER...</div>', unsafe_allow_html=True)
            else:
                buzzer_placeholder.empty()
                alert_badge_placeholder.markdown('<div class="alert-banner alert-green">✅ DRIVER ATTENTIVE</div>', unsafe_allow_html=True)

            # ── OPTIMIZATION: Update Line Chart & KPI Metrics Every 4 Frames ──
            # Eliminates WebSocket bandwidth bottleneck while keeping video at full 30 FPS!
            if frame_counter % 4 == 0:
                chart_df = pd.DataFrame({
                    "EAR": list(st.session_state.ear_history),
                    "Threshold": list(st.session_state.thresh_history)
                })
                chart_placeholder.line_chart(chart_df, height=230, color=["#ff1744", "#38bdf8"])

                # Update Top Bar KPI Metric Cards
                kpi_status.metric("Driver Status", status_text)
                kpi_ear.metric("Current EAR", f"{ear:.3f}")
                kpi_mar.metric("Current MAR", f"{mar:.3f}")
                kpi_incidents.metric("Total Incidents", str(st.session_state.total_incidents))
                kpi_fps.metric("Camera FPS", f"{avg_fps:.1f}")

                # Emergency escalation check
                if st.session_state.drowsy_event_count >= 3:
                    sos_telem = get_vehicle_telemetry()
                    sos_placeholder.markdown(f"""
                    <div class="sos-banner">
                        <h4>🚨 CRITICAL VIOLATION: EMERGENCY FLEET DISPATCH</h4>
                        <p>Automated SOS dispatched to <strong>Fleet Manager & Emergency Services</strong> with Live Telemetry.</p>
                        <p>📍 Driver Coordinates: <a href="{sos_telem['maps_url']}" target="_blank">{sos_telem['coordinates']}</a>
                           &nbsp;|&nbsp; 🚗 Vehicle Speed: <strong>{sos_telem['speed']} km/h</strong>
                           &nbsp;|&nbsp; ⚠️ Cumulative Drowsy Violations: <strong>{st.session_state.drowsy_event_count}</strong>
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

            time.sleep(0.005)

    except Exception as e:
        print(f"[ERROR] Engine loop exception: {e}")
    finally:
        alarm.stop()
        if cap is not None:
            cap.release()
        try:
            face_mesh.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
