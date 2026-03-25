from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib
import mediapipe as mp

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt

from collections import deque, Counter

PRED_HISTORY = deque(maxlen=8)
SCORE_HISTORY = deque(maxlen=8)
FEEDBACK_HISTORY = deque(maxlen=6)
PERFECT_HOLD_COUNT = 0
LAST_MAIN_FEEDBACK = ""



def smooth_label(new_label):
    PRED_HISTORY.append(new_label)
    return Counter(PRED_HISTORY).most_common(1)[0][0]

def smooth_score(new_score):
    SCORE_HISTORY.append(new_score)
    return int(sum(SCORE_HISTORY) / len(SCORE_HISTORY))

def smooth_feedback(new_feedback):
    FEEDBACK_HISTORY.append(new_feedback)
    return Counter(FEEDBACK_HISTORY).most_common(1)[0][0]

def full_body_visible(landmarks):
    important = [0, 11, 12, 23, 24, 25, 26, 27, 28]
    for idx in important:
        if landmarks[idx].visibility < 0.5:
            return False
    return True



def is_tree_like(predicted_label, confidence, stand_angle, bent_angle, hands_up):
    label = str(predicted_label).lower()

    if "tree" in label:
        return True

    # fallback: body looks like tree even if classifier is unsure
    if confidence >= 0.55 and stand_angle > 145 and bent_angle < 130:
        return True

    if stand_angle > 150 and bent_angle < 120 and hands_up:
        return True

    return False


def analyze_tree_pose(raw_pts):
    ls, rs = raw_pts[11], raw_pts[12]
    le, re = raw_pts[13], raw_pts[14]
    lw, rw = raw_pts[15], raw_pts[16]
    lh, rh = raw_pts[23], raw_pts[24]
    lk, rk = raw_pts[25], raw_pts[26]
    la, ra = raw_pts[27], raw_pts[28]
    nose = raw_pts[0]

    left_knee = calculate_angle(lh, lk, la)
    right_knee = calculate_angle(rh, rk, ra)
    left_elbow = calculate_angle(ls, le, lw)
    right_elbow = calculate_angle(rs, re, rw)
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
    arms_straight = left_elbow >= 145 and right_elbow >= 145
    shoulders_level = shoulder_diff < 0.10
    hips_level = hip_diff < 0.10
    torso_ok = torso_tilt < 15

    dist_knee = np.linalg.norm(raised_foot[:2] - stand_knee[:2])
    dist_hip = np.linalg.norm(raised_foot[:2] - stand_hip[:2])
    foot_place_ok = min(dist_knee, dist_hip) < 0.24

    center_x = hip_center[0]
    if standing_side == "left":
        knee_open_ok = raised_knee[0] > center_x + 0.015
    else:
        knee_open_ok = raised_knee[0] < center_x - 0.015

    checks = {
        "standing_leg": stand_angle >= 145,
        "bent_leg": 25 <= bent_angle <= 125,
        "foot_place": foot_place_ok,
        "knee_open": knee_open_ok,
        "hands_up": hands_up,
        "arms_straight": arms_straight,
        "torso": torso_ok,
        "shoulders": shoulders_level,
        "hips": hips_level,
    }

    weights = {
        "standing_leg": 18,
        "bent_leg": 12,
        "foot_place": 18,
        "knee_open": 12,
        "hands_up": 12,
        "arms_straight": 10,
        "torso": 8,
        "shoulders": 5,
        "hips": 5,
    }

    score = 0
    for key, ok in checks.items():
        if ok:
            score += weights[key]

    score = min(100, score)

    priority_feedback = []
    if not checks["foot_place"]:
        priority_feedback.append("Place the raised foot on the inner leg")
    if not checks["knee_open"]:
        priority_feedback.append("Open the bent knee outward")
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

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "ml_models" / "model.pkl"
SCALER_PATH = BASE_DIR / "ml_models" / "scaler.pkl"
LABEL_PATH = BASE_DIR / "ml_models" / "label.pkl"
FEATURE_NAMES_PATH = BASE_DIR / "ml_models" / "feature_names.pkl"



model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(LABEL_PATH)
feature_names = joblib.load(FEATURE_NAMES_PATH)

mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=1,
    smooth_landmarks=True,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
)

CONFIDENCE_THRESHOLD = 0.60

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

GREEN = "#00ff00"
RED = "#ff0000"


def camera_page(request):
    return render(request, "User/camera.html")


def HomePage(request):
    return render(request, "User/home_page.html")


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



SELECTED_POINTS = [
    0,11,12,13,14,15,16,
    23,24,25,26,27,28
]

def create_model_features(landmarks):
    pts = normalize_landmarks(landmarks)

    features = []

    # ✅ ONLY SELECTED POINTS (like training)
    for idx in SELECTED_POINTS:
        features.extend(pts[idx].tolist())

    # angles
    left_knee = calculate_angle(pts[23], pts[25], pts[27])
    right_knee = calculate_angle(pts[24], pts[26], pts[28])

    left_elbow = calculate_angle(pts[11], pts[13], pts[15])
    right_elbow = calculate_angle(pts[12], pts[14], pts[16])

    left_hip = calculate_angle(pts[11], pts[23], pts[25])
    right_hip = calculate_angle(pts[12], pts[24], pts[26])

    shoulder_diff = abs(pts[11][1] - pts[12][1])
    hip_diff = abs(pts[23][1] - pts[24][1])

    left_hand_above_head = float(pts[15][1] < pts[0][1])
    right_hand_above_head = float(pts[16][1] < pts[0][1])

    features.extend([
        left_knee, right_knee,
        left_elbow, right_elbow,
        left_hip, right_hip,
        shoulder_diff, hip_diff,
        left_hand_above_head, right_hand_above_head
    ])

    return features, pts


def build_points_for_frontend(pts, image_width, image_height, joint_colors):
    points = []
    for idx, p in enumerate(pts):
        x = float(p[0] * image_width)
        y = float(p[1] * image_height)
        color = joint_colors.get(idx, GREEN)
        points.append({
            "x": x,
            "y": y,
            "color": color
        })
    return points


def build_lines_for_frontend(line_colors):
    lines = []
    for item in line_colors:
        lines.append({
            "from": item["from"],
            "to": item["to"],
            "color": item["color"]
        })
    return lines


def is_tree_label(predicted_label, confidence):
    label = str(predicted_label).lower()

    # accept near-tree predictions also
    if "tree" in label:
        return True

    # 🔥 IMPORTANT: use confidence + body logic
    if confidence > 0.5:
        return True

    return False


def get_tree_feedback_and_overlay(raw_pts, image_width, image_height):
    pts = raw_pts

    analysis = analyze_tree_pose(raw_pts)
    stable_score = smooth_score(analysis["score"])
    stable_feedback = smooth_feedback(analysis["main_feedback"])
    stable_status = analysis["status"]

    

    ls, rs = pts[LEFT_SHOULDER], pts[RIGHT_SHOULDER]
    le, re = pts[LEFT_ELBOW], pts[RIGHT_ELBOW]
    lw, rw = pts[LEFT_WRIST], pts[RIGHT_WRIST]
    lh, rh = pts[LEFT_HIP], pts[RIGHT_HIP]
    lk, rk = pts[LEFT_KNEE], pts[RIGHT_KNEE]
    la, ra = pts[LEFT_ANKLE], pts[RIGHT_ANKLE]
    nose = pts[NOSE]

    left_knee_angle = calculate_angle(lh, lk, la)
    right_knee_angle = calculate_angle(rh, rk, ra)

    left_elbow_angle = calculate_angle(ls, le, lw)
    right_elbow_angle = calculate_angle(rs, re, rw)

    shoulder_center = (ls + rs) / 2.0
    hip_center = (lh + rh) / 2.0
    vertical = hip_center + np.array([0, -0.2, 0], dtype=np.float32)
    torso_tilt = calculate_angle(shoulder_center[:2], hip_center[:2], vertical[:2])

    shoulder_diff = abs(ls[1] - rs[1])
    hip_diff = abs(lh[1] - rh[1])
    wrist_diff = abs(lw[1] - rw[1])

    # Decide standing side
    if left_knee_angle > right_knee_angle:
        standing_side = "left"
        stand_knee_idx = LEFT_KNEE
        bent_knee_idx = RIGHT_KNEE
        stand_hip_idx = LEFT_HIP
        stand_ankle_idx = LEFT_ANKLE
        stand_angle = left_knee_angle
        bent_angle = right_knee_angle
        raised_foot = ra
        stand_hip = lh
        stand_knee = lk
        raised_knee = rk
    else:
        standing_side = "right"
        stand_knee_idx = RIGHT_KNEE
        bent_knee_idx = LEFT_KNEE
        stand_hip_idx = RIGHT_HIP
        stand_ankle_idx = RIGHT_ANKLE
        stand_angle = right_knee_angle
        bent_angle = left_knee_angle
        raised_foot = la
        stand_hip = rh
        stand_knee = rk
        raised_knee = lk

    # Allow a little more flexibility for hands
    hands_ok = (lw[1] < nose[1] + 0.06) and (rw[1] < nose[1] + 0.06)
    hand_align_ok = wrist_diff < 0.20

    # Foot should be near inner knee or inner thigh/hip area
    dist_knee = np.linalg.norm(raised_foot[:2] - stand_knee[:2])
    dist_hip = np.linalg.norm(raised_foot[:2] - stand_hip[:2])
    foot_place_ok = min(dist_knee, dist_hip) < 0.32

    center_x = hip_center[0]
    if standing_side == "left":
        knee_open_ok = raised_knee[0] > center_x + 0.01
    else:
        knee_open_ok = raised_knee[0] < center_x - 0.01

    checks = {
        "standing_knee_ok": stand_angle >= 140,
        "bent_knee_ok": 20 <= bent_angle <= 130,
        "left_elbow_ok": left_elbow_angle >= 135,
        "right_elbow_ok": right_elbow_angle >= 135,
        "shoulders_ok": shoulder_diff < 0.12,
        "hips_ok": hip_diff < 0.12,
        "torso_ok": torso_tilt < 18,
        "hands_ok": hands_ok,
        "hand_align_ok": hand_align_ok,
        "foot_place_ok": foot_place_ok,
        "knee_open_ok": knee_open_ok,
    }

    score = 100
    penalties = {
        "standing_knee_ok": 10,
        "bent_knee_ok": 8,
        "knee_open_ok": 6,
        "foot_place_ok": 10,
        "torso_ok": 6,
        "hips_ok": 5,
        "shoulders_ok": 5,
        "hands_ok": 8,
        "left_elbow_ok": 4,
        "right_elbow_ok": 4,
        "hand_align_ok": 4,
    }

    for key, penalty in penalties.items():
        if not checks[key]:
            score -= penalty

    score = max(0, score)

    feedback_list = []
    if not checks["standing_knee_ok"]:
        feedback_list.append("Straighten the standing leg")
    if not checks["foot_place_ok"]:
        feedback_list.append("Place the raised foot on the inner leg")
    if not checks["knee_open_ok"]:
        feedback_list.append("Open the bent knee outward")
    if not checks["hands_ok"]:
        feedback_list.append("Raise both hands above your head")
    if not checks["left_elbow_ok"] or not checks["right_elbow_ok"]:
        feedback_list.append("Straighten both arms")
    if not checks["torso_ok"]:
        feedback_list.append("Keep torso upright")
    if not checks["hand_align_ok"]:
        feedback_list.append("Align both hands")

    if score >= 80:
        pose_label = "Perfect Tree"
        status = "good"
        feedback = "Perfect Tree pose"
    elif score >= 60:
        pose_label = "Tree Pose"
        status = "warning"
        feedback = feedback_list[0] if feedback_list else "Good Tree pose"
    else:
        pose_label = "Tree Needs Correction"
        status = "warning"
        feedback = feedback_list[0] if feedback_list else "Correct your Tree pose"

    joint_colors = {i: GREEN for i in range(len(pts))}

    joint_colors[stand_knee_idx] = GREEN if checks["standing_knee_ok"] else RED
    joint_colors[bent_knee_idx] = GREEN if checks["bent_knee_ok"] else RED
    joint_colors[LEFT_ELBOW] = GREEN if checks["left_elbow_ok"] else RED
    joint_colors[RIGHT_ELBOW] = GREEN if checks["right_elbow_ok"] else RED
    joint_colors[LEFT_SHOULDER] = GREEN if checks["shoulders_ok"] else RED
    joint_colors[RIGHT_SHOULDER] = GREEN if checks["shoulders_ok"] else RED
    joint_colors[LEFT_HIP] = GREEN if checks["hips_ok"] else RED
    joint_colors[RIGHT_HIP] = GREEN if checks["hips_ok"] else RED
    joint_colors[LEFT_WRIST] = GREEN if checks["hands_ok"] and checks["hand_align_ok"] else RED
    joint_colors[RIGHT_WRIST] = GREEN if checks["hands_ok"] and checks["hand_align_ok"] else RED

    line_colors = []

    line_colors.append({
        "from": LEFT_SHOULDER,
        "to": LEFT_ELBOW,
        "color": GREEN if checks["left_elbow_ok"] else RED
    })
    line_colors.append({
        "from": LEFT_ELBOW,
        "to": LEFT_WRIST,
        "color": GREEN if checks["left_elbow_ok"] else RED
    })

    line_colors.append({
        "from": RIGHT_SHOULDER,
        "to": RIGHT_ELBOW,
        "color": GREEN if checks["right_elbow_ok"] else RED
    })
    line_colors.append({
        "from": RIGHT_ELBOW,
        "to": RIGHT_WRIST,
        "color": GREEN if checks["right_elbow_ok"] else RED
    })

    torso_color = GREEN if checks["torso_ok"] and checks["shoulders_ok"] and checks["hips_ok"] else RED
    line_colors.append({"from": LEFT_SHOULDER, "to": LEFT_HIP, "color": torso_color})
    line_colors.append({"from": RIGHT_SHOULDER, "to": RIGHT_HIP, "color": torso_color})

    stand_leg_color = GREEN if checks["standing_knee_ok"] else RED
    line_colors.append({"from": stand_hip_idx, "to": stand_knee_idx, "color": stand_leg_color})
    line_colors.append({"from": stand_knee_idx, "to": stand_ankle_idx, "color": stand_leg_color})

    bent_leg_color = GREEN if checks["bent_knee_ok"] and checks["knee_open_ok"] else RED
    if standing_side == "left":
        line_colors.append({"from": RIGHT_HIP, "to": RIGHT_KNEE, "color": bent_leg_color})
        line_colors.append({"from": RIGHT_KNEE, "to": RIGHT_ANKLE, "color": bent_leg_color})
    else:
        line_colors.append({"from": LEFT_HIP, "to": LEFT_KNEE, "color": bent_leg_color})
        line_colors.append({"from": LEFT_KNEE, "to": LEFT_ANKLE, "color": bent_leg_color})

    points = build_points_for_frontend(pts, image_width, image_height, joint_colors)
    lines = build_lines_for_frontend(line_colors)

    angle_texts = [
        {
            "text": str(int(stand_angle)),
            "x": float(pts[stand_knee_idx][0] * image_width),
            "y": float(pts[stand_knee_idx][1] * image_height)
        },
        {
            "text": str(int(bent_angle)),
            "x": float(pts[bent_knee_idx][0] * image_width),
            "y": float(pts[bent_knee_idx][1] * image_height)
        },
        {
            "text": str(int(left_elbow_angle)),
            "x": float(pts[LEFT_ELBOW][0] * image_width),
            "y": float(pts[LEFT_ELBOW][1] * image_height)
        },
        {
            "text": str(int(right_elbow_angle)),
            "x": float(pts[RIGHT_ELBOW][0] * image_width),
            "y": float(pts[RIGHT_ELBOW][1] * image_height)
        },
    ]

    return {
        "pose_label": pose_label,
        "feedback": feedback,
        "status": status,
        "score": score,
        "angles": {
            "left_knee_angle": round(left_knee_angle, 2),
            "right_knee_angle": round(right_knee_angle, 2),
            "left_elbow_angle": round(left_elbow_angle, 2),
            "right_elbow_angle": round(right_elbow_angle, 2),
            "torso_tilt": round(torso_tilt, 2),
        },
        "details": feedback_list[:2],
        "points": points,
        "lines": lines,
        "angle_texts": angle_texts
    }





@csrf_exempt
def predict_yoga_pose(request):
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
                "details": [
                    "Show full body",
                    "Improve room lighting"
                ],
                "points": [],
                "lines": [],
                "angle_texts": []
            })

        landmarks = results.pose_landmarks.landmark
        features, norm_pts = create_model_features(landmarks)

        if len(features) != len(feature_names):
            return JsonResponse({
                "error": f"Feature mismatch: got {len(features)}, expected {len(feature_names)}"
            }, status=500)

        X_input = pd.DataFrame([features], columns=feature_names)
        X_scaled = scaler.transform(X_input)

        prediction = model.predict(X_scaled)[0]
        predicted_label = label_encoder.inverse_transform([prediction])[0]

        confidence = 1.0
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_scaled)[0]
            confidence = float(np.max(probs))

        print("Predicted Label:", predicted_label)
        print("Confidence:", confidence)

        if confidence < CONFIDENCE_THRESHOLD:
            return JsonResponse({
                "success": True,
                "pose": "Unknown",
                "model_pose": str(predicted_label),
                "feedback": "Pose not clear. Stand fully visible in front of the camera.",
                "status": "unknown",
                "confidence": round(confidence, 3),
                "score": 0,
                "angles": {},
                "details": [
                    "Show full body",
                    "Face the camera"
                ],
                "points": [],
                "lines": [],
                "angle_texts": []
            })

        image_height, image_width = frame.shape[:2]

        if is_tree_label(predicted_label, confidence):   

            tree_result = get_tree_feedback_and_overlay(norm_pts, image_width, image_height)

            return JsonResponse({
                "success": True,
                "pose": tree_result["pose_label"],
                "model_pose": str(predicted_label),
                "feedback": tree_result["feedback"],
                "status": tree_result["status"],
                "confidence": round(confidence, 3),
                "score": tree_result["score"],
                "angles": tree_result["angles"],
                "details": tree_result["details"],
                "points": tree_result["points"],
                "lines": tree_result["lines"],
                "angle_texts": tree_result["angle_texts"]
            })

        return JsonResponse({
            "success": True,
            "pose": "Not Tree Pose",
            "model_pose": str(predicted_label),
            "feedback": f"Detected {predicted_label}. Stand in Tree pose.",
            "status": "warning",
            "confidence": round(confidence, 3),
            "score": 0,
            "angles": {},
            "details": [
                "Bring one foot to inner leg",
                "Raise both hands above head"
            ],
            "points": [],
            "lines": [],
            "angle_texts": []
        })

    except Exception as e:
        return JsonResponse({"error": str(e)}, status=500)