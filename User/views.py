from pathlib import Path
from collections import deque, Counter

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt


# =========================================================
# GLOBAL SMOOTHING STATE
# =========================================================
PRED_HISTORY = deque(maxlen=8)
SCORE_HISTORY = deque(maxlen=8)
FEEDBACK_HISTORY = deque(maxlen=6)

LEFT_KNEE_HISTORY = deque(maxlen=5)
RIGHT_KNEE_HISTORY = deque(maxlen=5)
LEFT_ELBOW_HISTORY = deque(maxlen=5)
RIGHT_ELBOW_HISTORY = deque(maxlen=5)

PERFECT_HOLD_COUNT = 0


def smooth_label(new_label):
    PRED_HISTORY.append(new_label)
    return Counter(PRED_HISTORY).most_common(1)[0][0]


def smooth_score(new_score):
    SCORE_HISTORY.append(new_score)
    return int(sum(SCORE_HISTORY) / len(SCORE_HISTORY))


def smooth_feedback(new_feedback):
    FEEDBACK_HISTORY.append(new_feedback)
    return Counter(FEEDBACK_HISTORY).most_common(1)[0][0]


def smooth_value(history, value):
    history.append(value)
    return float(sum(history) / len(history))


def full_body_visible(landmarks):
    important = [0, 11, 12, 23, 24, 25, 26, 27, 28]
    for idx in important:
        if landmarks[idx].visibility < 0.5:
            return False
    return True


# =========================================================
# PATHS / MODEL LOAD
# =========================================================
BASE_DIR = Path(__file__).resolve().parent.parent

# Use helper to avoid repeating logic
def load_ml_resource(file_name):
    path = BASE_DIR / "ml_models" / file_name
    if not path.exists():
        print(f"ERROR: {file_name} not found at {path}")
        return None
    return joblib.load(path)

model = load_ml_resource("model.pkl")
scaler = load_ml_resource("scaler.pkl")
label_encoder = load_ml_resource("label.pkl")
feature_names = load_ml_resource("feature_names.pkl")

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
)

CONFIDENCE_THRESHOLD = 0.60


# =========================================================
# LANDMARK INDEXES
# =========================================================
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

SELECTED_POINTS = [
    NOSE,
    LEFT_SHOULDER, RIGHT_SHOULDER,
    LEFT_ELBOW, RIGHT_ELBOW,
    LEFT_WRIST, RIGHT_WRIST,
    LEFT_HIP, RIGHT_HIP,
    LEFT_KNEE, RIGHT_KNEE,
    LEFT_ANKLE, RIGHT_ANKLE
]

GREEN = "#00ff00"
RED = "#ff0000"
GRAY = "#cfcfcf"
WHITE = "#ffffff"


# =========================================================
# BASIC VIEWS
# =========================================================
def camera_page(request):
    return render(request, "User/camera.html")


def HomePage(request):
    return render(request, "User/home_page.html")


# =========================================================
# MATH HELPERS
# =========================================================
def calculate_angle(a, b, c):
    a = np.array(a, dtype=np.float32)
    b = np.array(b, dtype=np.float32)
    c = np.array(c, dtype=np.float32)

    ba = a - b
    bc = c - b

    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-6
    cos_angle = np.dot(ba, bc) / denom
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return float(np.degrees(np.arccos(cos_angle)))


def normalize_landmarks(landmarks):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

    hip_center = (pts[LEFT_HIP] + pts[RIGHT_HIP]) / 2.0
    pts = pts - hip_center

    shoulder_dist = np.linalg.norm(pts[LEFT_SHOULDER] - pts[RIGHT_SHOULDER])
    if shoulder_dist < 1e-6:
        shoulder_dist = 1.0

    pts = pts / shoulder_dist
    return pts


# =========================================================
# MODEL FEATURE CREATION (49 FEATURES)
# =========================================================
def create_model_features(landmarks):
    pts = normalize_landmarks(landmarks)

    features = []

    # 13 selected landmarks x 3 = 39
    for idx in SELECTED_POINTS:
        features.extend(pts[idx].tolist())

    # + 10 engineered features
    left_knee = calculate_angle(pts[LEFT_HIP], pts[LEFT_KNEE], pts[LEFT_ANKLE])
    right_knee = calculate_angle(pts[RIGHT_HIP], pts[RIGHT_KNEE], pts[RIGHT_ANKLE])

    left_elbow = calculate_angle(pts[LEFT_SHOULDER], pts[LEFT_ELBOW], pts[LEFT_WRIST])
    right_elbow = calculate_angle(pts[RIGHT_SHOULDER], pts[RIGHT_ELBOW], pts[RIGHT_WRIST])

    left_hip = calculate_angle(pts[LEFT_SHOULDER], pts[LEFT_HIP], pts[LEFT_KNEE])
    right_hip = calculate_angle(pts[RIGHT_SHOULDER], pts[RIGHT_HIP], pts[RIGHT_KNEE])

    shoulder_diff = abs(pts[LEFT_SHOULDER][1] - pts[RIGHT_SHOULDER][1])
    hip_diff = abs(pts[LEFT_HIP][1] - pts[RIGHT_HIP][1])

    left_hand_above_head = float(pts[LEFT_WRIST][1] < pts[NOSE][1])
    right_hand_above_head = float(pts[RIGHT_WRIST][1] < pts[NOSE][1])

    features.extend([
        left_knee, right_knee,
        left_elbow, right_elbow,
        left_hip, right_hip,
        shoulder_diff, hip_diff,
        left_hand_above_head, right_hand_above_head
    ])

    return features, pts


# =========================================================
# AI COACH LOGIC
# =========================================================
def analyze_tree_pose(raw_pts):
    ls, rs = raw_pts[LEFT_SHOULDER], raw_pts[RIGHT_SHOULDER]
    le, re = raw_pts[LEFT_ELBOW], raw_pts[RIGHT_ELBOW]
    lw, rw = raw_pts[LEFT_WRIST], raw_pts[RIGHT_WRIST]
    lh, rh = raw_pts[LEFT_HIP], raw_pts[RIGHT_HIP]
    lk, rk = raw_pts[LEFT_KNEE], raw_pts[RIGHT_KNEE]
    la, ra = raw_pts[LEFT_ANKLE], raw_pts[RIGHT_ANKLE]
    nose = raw_pts[NOSE]

    left_knee = smooth_value(LEFT_KNEE_HISTORY, calculate_angle(lh, lk, la))
    right_knee = smooth_value(RIGHT_KNEE_HISTORY, calculate_angle(rh, rk, ra))
    left_elbow = smooth_value(LEFT_ELBOW_HISTORY, calculate_angle(ls, le, lw))
    right_elbow = smooth_value(RIGHT_ELBOW_HISTORY, calculate_angle(rs, re, rw))
    left_hip = calculate_angle(ls, lh, lk)
    right_hip = calculate_angle(rs, rh, rk)

    shoulder_diff = abs(ls[1] - rs[1])
    hip_diff = abs(lh[1] - rh[1])

    shoulder_center = (ls + rs) / 2.0
    hip_center = (lh + rh) / 2.0
    vertical = hip_center + np.array([0, -0.2, 0], dtype=np.float32)
    torso_tilt = calculate_angle(shoulder_center[:2], hip_center[:2], vertical[:2])

    if left_knee > right_knee:
        standing_side = "left"
        stand_angle = left_knee
        bent_angle = right_knee
        raised_foot = ra
        stand_hip = lh
        stand_knee = lk
        raised_knee = rk
    else:
        standing_side = "right"
        stand_angle = right_knee
        bent_angle = left_knee
        raised_foot = la
        stand_hip = rh
        stand_knee = rk
        raised_knee = lk

    hands_up = (lw[1] < nose[1] + 0.03) and (rw[1] < nose[1] + 0.03)
    arms_straight = left_elbow >= 140 and right_elbow >= 140
    shoulders_level = shoulder_diff < 0.12
    hips_level = hip_diff < 0.12
    torso_ok = torso_tilt < 18

    dist_knee = np.linalg.norm(raised_foot[:2] - stand_knee[:2])
    dist_hip = np.linalg.norm(raised_foot[:2] - stand_hip[:2])

    # more realistic for calf/thigh placement
    foot_place_ok = (dist_knee < 0.32) or (dist_hip < 0.30)

    center_x = hip_center[0]
    if standing_side == "left":
        knee_open_ok = raised_knee[0] > center_x + 0.005
    else:
        knee_open_ok = raised_knee[0] < center_x - 0.005

    checks = {
        "standing_leg": stand_angle >= 145,
        "bent_leg": 25 <= bent_angle <= 130,
        "foot_place": foot_place_ok,
        "knee_open": knee_open_ok,
        "hands_up": hands_up,
        "arms_straight": arms_straight,
        "torso": torso_ok,
        "shoulders": shoulders_level,
        "hips": hips_level,
    }

    # softer, more realistic scoring
    weights = {
        "standing_leg": 16,
        "bent_leg": 12,
        "foot_place": 14,
        "knee_open": 14,
        "hands_up": 10,
        "arms_straight": 8,
        "torso": 10,
        "shoulders": 8,
        "hips": 8,
    }

    score = 0
    for key, ok in checks.items():
        if ok:
            score += weights[key]

    score = min(100, score)

    priority_feedback = []
    if not checks["knee_open"]:
        priority_feedback.append("Open the bent knee outward")
    if not checks["foot_place"]:
        priority_feedback.append("Place the raised foot higher on the inner leg")
    if not checks["standing_leg"]:
        priority_feedback.append("Straighten the standing leg")
    if not checks["hands_up"]:
        priority_feedback.append("Raise both hands above your head")
    if not checks["arms_straight"]:
        priority_feedback.append("Straighten both arms")
    if not checks["torso"]:
        priority_feedback.append("Keep torso upright")
    if not checks["shoulders"]:
        priority_feedback.append("Level your shoulders")
    if not checks["hips"]:
        priority_feedback.append("Level your hips")

    if score >= 90:
        main_feedback = "Perfect Tree pose"
        status = "perfect"
    elif score >= 75:
        main_feedback = priority_feedback[0] if priority_feedback else "Very good Tree pose"
        status = "good"
    elif score >= 55:
        main_feedback = priority_feedback[0] if priority_feedback else "You are close. Make small corrections."
        status = "warning"
    else:
        main_feedback = priority_feedback[0] if priority_feedback else "Stand in Tree pose"
        status = "warning"

    return {
        "score": score,
        "status": status,
        "main_feedback": main_feedback,
        "tips": priority_feedback[:3],
        "standing_side": standing_side,
        "angles": {
            "left_knee_angle": round(left_knee, 2),
            "right_knee_angle": round(right_knee, 2),
            "left_elbow_angle": round(left_elbow, 2),
            "right_elbow_angle": round(right_elbow, 2),
            "left_hip_angle": round(left_hip, 2),
            "right_hip_angle": round(right_hip, 2),
            "torso_tilt": round(torso_tilt, 2),
        },
        "stand_angle": stand_angle,
        "bent_angle": bent_angle,
        "hands_up": hands_up,
        "checks": checks,
    }


def is_tree_like(predicted_label, confidence, stand_angle, bent_angle, hands_up):
    label = str(predicted_label).lower()

    if "tree" in label:
        return True

    if confidence >= 0.55 and stand_angle > 145 and bent_angle < 130:
        return True

    if stand_angle > 150 and bent_angle < 120 and hands_up:
        return True

    return False


# =========================================================
# FRONTEND OVERLAY DATA
# =========================================================
def build_points_for_frontend(raw_pts, analysis, image_width, image_height):
    checks = analysis["checks"]

    points = []
    for idx, p in enumerate(raw_pts):
        x = float(p[0] * image_width)
        y = float(p[1] * image_height)

        color = GRAY

        if idx in SELECTED_POINTS:
            color = GREEN

        # highlight key joints according to current checks
        if idx in [LEFT_KNEE, RIGHT_KNEE]:
            color = GREEN if checks["standing_leg"] or checks["bent_leg"] else RED

        if idx in [LEFT_ELBOW, RIGHT_ELBOW]:
            color = GREEN if checks["arms_straight"] else RED

        if idx in [LEFT_WRIST, RIGHT_WRIST]:
            color = GREEN if checks["hands_up"] else RED

        if idx in [LEFT_HIP, RIGHT_HIP]:
            color = GREEN if checks["hips"] else RED

        if idx in [LEFT_SHOULDER, RIGHT_SHOULDER]:
            color = GREEN if checks["shoulders"] else RED

        points.append({
            "x": x,
            "y": y,
            "color": color,
            "visible": True
        })

    return points


def build_angle_texts(raw_pts, analysis, image_width, image_height):
    return [
        {
            "text": str(int(analysis["angles"]["left_knee_angle"])),
            "x": float(raw_pts[LEFT_KNEE][0] * image_width),
            "y": float(raw_pts[LEFT_KNEE][1] * image_height),
        },
        {
            "text": str(int(analysis["angles"]["right_knee_angle"])),
            "x": float(raw_pts[RIGHT_KNEE][0] * image_width),
            "y": float(raw_pts[RIGHT_KNEE][1] * image_height),
        },
        {
            "text": str(int(analysis["angles"]["left_elbow_angle"])),
            "x": float(raw_pts[LEFT_ELBOW][0] * image_width),
            "y": float(raw_pts[LEFT_ELBOW][1] * image_height),
        },
        {
            "text": str(int(analysis["angles"]["right_elbow_angle"])),
            "x": float(raw_pts[RIGHT_ELBOW][0] * image_width),
            "y": float(raw_pts[RIGHT_ELBOW][1] * image_height),
        },
    ]


# =========================================================
# MAIN API
# =========================================================
@csrf_exempt
def predict_yoga_pose(request):
    global PERFECT_HOLD_COUNT

    if request.method != "POST":
        return JsonResponse({"error": "Only POST method allowed"}, status=405)

    if "image" not in request.FILES:
        return JsonResponse({"error": "No image uploaded"}, status=400)

    try:
        uploaded_file = request.FILES["image"]
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if frame is None:
            return JsonResponse({"error": "Invalid image file"}, status=400)

        frame = cv2.resize(frame, (960, 720))
        frame = cv2.convertScaleAbs(frame, alpha=1.4, beta=30)

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if not results.pose_landmarks:
            return JsonResponse({
                "success": True,
                "pose": "Unknown",
                "model_pose": "Unknown",
                "feedback": "No human pose detected. Move back slightly and show full body clearly.",
                "status": "unknown",
                "confidence": 0.0,
                "score": 0,
                "angles": {},
                "details": ["Show full body", "Improve room lighting"],
                "coach_text": "Stand where your full body is visible.",
                "perfect_hold": False,
                "points": [],
                "angle_texts": []
            })

        landmarks = results.pose_landmarks.landmark

        if not full_body_visible(landmarks):
            return JsonResponse({
                "success": True,
                "pose": "Adjust Camera",
                "model_pose": "Unknown",
                "feedback": "Move back and show full body clearly",
                "status": "warning",
                "confidence": 0.0,
                "score": 0,
                "angles": {},
                "details": ["Show head, knees and feet clearly"],
                "coach_text": "Move back and keep your full body inside the camera frame.",
                "perfect_hold": False,
                "points": [],
                "angle_texts": []
            })

        features, _ = create_model_features(landmarks)

        if len(features) != len(feature_names):
            return JsonResponse({
                "error": f"Feature mismatch: got {len(features)}, expected {len(feature_names)}"
            }, status=500)

        X_input = pd.DataFrame([features], columns=feature_names)
        X_scaled = scaler.transform(X_input)

        prediction = model.predict(X_scaled)[0]
        predicted_label = label_encoder.inverse_transform([prediction])[0]
        stable_predicted_label = smooth_label(str(predicted_label))

        confidence = 1.0
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)[0]
            confidence = float(np.max(probs))

        raw_pts = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)

        analysis = analyze_tree_pose(raw_pts)
        stable_score = smooth_score(analysis["score"])
        stable_feedback = smooth_feedback(analysis["main_feedback"])
        stable_status = analysis["status"]

        tree_like = is_tree_like(
            stable_predicted_label,
            confidence,
            analysis["stand_angle"],
            analysis["bent_angle"],
            analysis["hands_up"]
        )

        if tree_like and stable_score >= 90:
            PERFECT_HOLD_COUNT += 1
        else:
            PERFECT_HOLD_COUNT = 0

        if stable_score >= 90:
            pose_name = "Perfect Tree"
            coach_text = "Excellent. Hold the pose steadily."
        elif stable_score >= 70:
            pose_name = "Tree Pose"
            coach_text = "Good alignment. Refine the remaining correction."
        elif stable_score >= 45:
            pose_name = "Tree Needs Correction"
            coach_text = "You are close. Make small corrections."
        else:
            pose_name = "Not Ready Yet"
            coach_text = "Stand in Tree pose and improve alignment."

        if PERFECT_HOLD_COUNT >= 3:
            pose_name = "Perfect Tree"
            coach_text = "Hold steady. Excellent balance."

        image_height, image_width = frame.shape[:2]
        points = build_points_for_frontend(raw_pts, analysis, image_width, image_height)
        angle_texts = build_angle_texts(raw_pts, analysis, image_width, image_height)

        return JsonResponse({
            "success": True,
            "pose": pose_name,
            "model_pose": stable_predicted_label,
            "feedback": stable_feedback,
            "status": stable_status,
            "confidence": round(confidence, 3),
            "score": stable_score,
            "angles": analysis["angles"],
            "details": analysis["tips"],
            "coach_text": coach_text,
            "perfect_hold": PERFECT_HOLD_COUNT >= 3,
            "points": points,
            "angle_texts": angle_texts
        })

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)