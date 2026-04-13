import os
from base64 import b64decode
from collections import defaultdict
from datetime import datetime
from random import choices
from string import ascii_uppercase, digits

import cv2
import numpy as np
from flask import Flask, render_template, request
from flask_socketio import SocketIO, emit, join_room, leave_room

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

hands_model = None


attention_db = defaultdict(lambda: defaultdict(list))
last_seen = {}
prev_face_pos = {}
room_members = defaultdict(dict)
client_sessions = {}


def build_identity(room_code, sid):
    return f"{room_code}:{sid}"


def generate_room_code():
    return "".join(choices(ascii_uppercase + digits, k=6))


def normalize_room_code(raw_value):
    cleaned = "".join(char for char in (raw_value or "").upper() if char.isalnum())
    return cleaned[:12]


def room_participants(room_code):
    return [
        {"id": sid, "name": name}
        for sid, name in sorted(room_members[room_code].items(), key=lambda item: item[1].lower())
    ]


def finger_folded(landmarks, tip_index, pip_index):
    return landmarks[tip_index].y > landmarks[pip_index].y


def get_hands_model():
    global hands_model

    if hands_model is None:
        import mediapipe as mp

        hands_model = mp.solutions.hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.65,
            min_tracking_confidence=0.65,
        )

    return hands_model


def detect_thumb_gesture(frame):
    model = get_hands_model()
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = model.process(rgb_frame)

    if not result.multi_hand_landmarks:
        return None

    landmarks = result.multi_hand_landmarks[0].landmark
    thumb_tip = landmarks[4]
    thumb_ip = landmarks[3]
    thumb_mcp = landmarks[2]
    wrist = landmarks[0]

    folded_fingers = all(
        finger_folded(landmarks, tip_index, pip_index)
        for tip_index, pip_index in ((8, 6), (12, 10), (16, 14), (20, 18))
    )
    thumb_vertical = abs(thumb_tip.y - thumb_mcp.y) > abs(thumb_tip.x - thumb_mcp.x) * 1.2

    if not folded_fingers or not thumb_vertical:
        return None

    if thumb_tip.y < thumb_ip.y < thumb_mcp.y and thumb_tip.y < wrist.y:
        return "Thumbs Up"

    if thumb_tip.y > thumb_ip.y > thumb_mcp.y and thumb_tip.y > wrist.y:
        return "Thumbs Down"

    return None


def detect_attention(frame, identity):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.1, 3)
    current_time = datetime.now().timestamp()

    if len(faces) == 0:
        recently_seen = identity in last_seen and current_time - last_seen[identity] < 5
        if recently_seen:
            return True, None
        return False, "Warning: inattentive"

    x, y, w, h = faces[0]
    last_seen[identity] = current_time

    face_roi = gray[y:y + h, x:x + w]
    eyes_detected = len(eye_cascade.detectMultiScale(face_roi)) >= 1

    movement = 0
    if identity in prev_face_pos:
        prev_x, prev_y = prev_face_pos[identity]
        movement = abs(x - prev_x) + abs(y - prev_y)

    prev_face_pos[identity] = (x, y)
    attentive = eyes_detected and movement < 40

    if attentive:
        return True, None

    return False, "Warning: inattentive"


def save_attention_record(room_code, user_name, status, gesture, timestamp):
    attention_db[room_code][user_name].append(
        {
            "time": timestamp,
            "status": status,
            "gesture": gesture,
        }
    )


def broadcast_participants(room_code):
    emit(
        "participants_update",
        {
            "room": room_code,
            "participants": room_participants(room_code),
        },
        room=room_code,
    )


def remove_client_from_room(sid):
    session = client_sessions.pop(sid, None)
    if not session:
        return None

    room_code = session["room"]
    user_name = session["user"]
    leave_room(room_code, sid=sid)
    room_members[room_code].pop(sid, None)

    emit(
        "user_left",
        {
            "room": room_code,
            "participant_id": sid,
            "user": user_name,
        },
        room=room_code,
    )
    broadcast_participants(room_code)
    return room_code


@socketio.on("join_meeting")
def join_meeting_event(data):
    user_name = (data.get("user") or "User").strip() or "User"
    room_code = normalize_room_code(data.get("room")) or generate_room_code()

    if request.sid in client_sessions:
        remove_client_from_room(request.sid)

    existing_participants = room_participants(room_code)

    join_room(room_code)
    room_members[room_code][request.sid] = user_name
    client_sessions[request.sid] = {"room": room_code, "user": user_name}

    emit(
        "meeting_joined",
        {
            "room": room_code,
            "user": user_name,
            "participant_id": request.sid,
            "participants": existing_participants,
        },
    )

    emit(
        "user_joined",
        {
            "room": room_code,
            "participant": {"id": request.sid, "name": user_name},
        },
        room=room_code,
        include_self=False,
    )

    broadcast_participants(room_code)


@socketio.on("webrtc_offer")
def webrtc_offer(data):
    target_id = data.get("target")
    if not target_id:
        return

    emit(
        "webrtc_offer",
        {
            "source": request.sid,
            "sdp": data.get("sdp"),
            "user": client_sessions.get(request.sid, {}).get("user", "Guest"),
        },
        room=target_id,
    )


@socketio.on("webrtc_answer")
def webrtc_answer(data):
    target_id = data.get("target")
    if not target_id:
        return

    emit(
        "webrtc_answer",
        {
            "source": request.sid,
            "sdp": data.get("sdp"),
        },
        room=target_id,
    )


@socketio.on("webrtc_ice_candidate")
def webrtc_ice_candidate(data):
    target_id = data.get("target")
    if not target_id:
        return

    emit(
        "webrtc_ice_candidate",
        {
            "source": request.sid,
            "candidate": data.get("candidate"),
        },
        room=target_id,
    )


@socketio.on("leave_meeting")
def leave_meeting_event():
    remove_client_from_room(request.sid)


@socketio.on("disconnect")
def disconnect_event():
    remove_client_from_room(request.sid)


@socketio.on("video_frame")
def handle_video(data):
    user_name = data.get("user", "User")
    room_code = normalize_room_code(data.get("room"))
    voting = data.get("voting", True)

    if not room_code:
        return

    frame_value = data.get("frame")
    if not frame_value or "," not in frame_value:
        return

    encoded = frame_value.split(",", 1)[1]
    frame_array = np.frombuffer(b64decode(encoded), np.uint8)
    frame = cv2.imdecode(frame_array, cv2.IMREAD_COLOR)

    if frame is None:
        return

    identity = build_identity(room_code, request.sid)
    attentive, warning = detect_attention(frame, identity)
    gesture = detect_thumb_gesture(frame) if voting else None

    status = "Attentive" if attentive else "Inattentive"
    timestamp = datetime.now().strftime("%H:%M:%S")
    save_attention_record(room_code, user_name, status, gesture, timestamp)

    emit(
        "attention_status",
        {
            "room": room_code,
            "participant_id": request.sid,
            "user": user_name,
            "status": status,
            "gesture": gesture,
            "warning": warning,
            "timestamp": timestamp,
        },
        room=room_code,
    )


@app.route("/")
def index():
    room_code = normalize_room_code(request.args.get("room"))
    return render_template("index.html", room_code=room_code)


@app.route("/attention-report")
def report():
    room_code = normalize_room_code(request.args.get("room"))

    if room_code:
        room_data = attention_db.get(room_code, {})
    else:
        room_data = {
            f"{room} / {user}": records
            for room, users in attention_db.items()
            for user, records in users.items()
        }

    return render_template("report.html", attention_db=room_data, room_code=room_code)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5050))
    socketio.run(app, host="0.0.0.0", port=port, debug=False)
