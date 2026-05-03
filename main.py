import cv2
import numpy as np
import torch
import os
import time
import winsound
import threading

try:
    from ultralytics import YOLO
    yolo_installed = True
except:
    yolo_installed = False


model_path = "yolov8n.pt"
frame_width = 960
frame_height = 540
confidence_threshold = 0.35

audio_folder = "audio"
audio_gap = 2.5

last_audio_command = ""
last_audio_time = 0

decision_candidate = ""
decision_candidate_count = 0
decision_stable_frames = 12

last_spoken_decision = ""

lane_center_history = []
lane_history_size = 5

max_audio_history = 3

audio_history = []

def smooth_lane_center(new_center):
    global lane_center_history

    lane_center_history.append(new_center)

    if len(lane_center_history) > lane_history_size:
        lane_center_history.pop(0)

    avg_center = int(sum(lane_center_history) / len(lane_center_history))
    return avg_center


def play_audio(command):
    global last_audio_command, last_audio_time

    if command == "":
        return

    now = time.time()

    # same command ko jaldi repeat ni krna
    if command == last_audio_command and now - last_audio_time < audio_gap:
        return

    file_map = {
        "left": "left.wav",
        "right": "right.wav",
        "forward": "forward.wav",
        "slow": "slow.wav",
        "stop": "stop.wav",
        "avoid left": "avoid_left.wav",
        "avoid right": "avoid_right.wav"
    }

    if command not in file_map:
        return

    file_path = os.path.join(audio_folder, file_map[command])

    if not os.path.exists(file_path):
        print("Audio file not found:", file_path)
        return

    def run_sound():
        try:
            winsound.PlaySound(file_path, winsound.SND_FILENAME)
        except Exception as e:
            print("Audio error:", e)

    threading.Thread(target=run_sound, daemon=True).start()

    last_audio_command = command
    last_audio_time = now


def get_stable_decision(raw_decision):
    global decision_candidate, decision_candidate_count

    if raw_decision == decision_candidate:
        decision_candidate_count += 1
    else:
        decision_candidate = raw_decision
        decision_candidate_count = 1

    # speak only when same decision comes 5 times in a row
    if decision_candidate_count >= decision_stable_frames:
        return decision_candidate

    return None


def handle_audio(stable_decision):
    global last_spoken_decision, audio_history

    if stable_decision is None:
        return

    if stable_decision == last_spoken_decision:
        return

    # add to history
    audio_history.append(stable_decision)

    if len(audio_history) > max_audio_history:
        audio_history.pop(0)

    play_audio(stable_decision)

    last_spoken_decision = stable_decision


def load_yolo():
    if not yolo_installed:
        print("YOLO is not installed")
        return None, "cpu"

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    try:
        model = YOLO(model_path)
        print("YOLO loaded on", device)
        return model, device
    except:
        print("Model not loaded")
        return None, device


def get_roi(img):
    h, w = img.shape[:2]

    mask = np.zeros_like(img)

    points = np.array([[
        (int(w * 0.10), h),
        (int(w * 0.40), int(h * 0.62)),
        (int(w * 0.60), int(h * 0.62)),
        (int(w * 0.90), h)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, points, 255)

    roi = cv2.bitwise_and(img, mask)
    return roi



def lane_color_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    white_low = np.array([0, 0, 170])
    white_high = np.array([180, 60, 255])
    white_mask = cv2.inRange(hsv, white_low, white_high)

    yellow_low = np.array([15, 70, 70])
    yellow_high = np.array([40, 255, 255])
    yellow_mask = cv2.inRange(hsv, yellow_low, yellow_high)

    mask = cv2.bitwise_or(white_mask, yellow_mask)
    return mask



def prepare_lane(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)

    color_mask = lane_color_mask(frame)

    combined = cv2.bitwise_or(edges, color_mask)

    roi = get_roi(combined)

    return gray, edges, color_mask, roi



def line_points(y1, y2, line):
    m, c = line

    if abs(m) < 0.001:
        return None

    x1 = int((y1 - c) / m)
    x2 = int((y2 - c) / m)

    return [x1, y1, x2, y2]



def average_lines(frame, lines):
    if lines is None:
        return None, None

    left_lines = []
    right_lines = []

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)

        if x1 == x2:
            continue

        m = (y2 - y1) / (x2 - x1)
        c = y1 - m * x1

        if abs(m) < 0.35:
            continue

        if m < 0:
            left_lines.append((m, c))
        else:
            right_lines.append((m, c))

    h = frame.shape[0]
    y1 = h
    y2 = int(h * 0.62)

    left_lane = None
    right_lane = None

    if len(left_lines) > 0:
        left_avg = np.mean(left_lines, axis=0)
        left_lane = line_points(y1, y2, left_avg)

    if len(right_lines) > 0:
        right_avg = np.mean(right_lines, axis=0)
        right_lane = line_points(y1, y2, right_avg)

    return left_lane, right_lane



def detect_lanes(frame, roi):
    lines = cv2.HoughLinesP(
        roi,
        2,
        np.pi / 180,
        40,
        minLineLength=40,
        maxLineGap=80
    )

    left_lane, right_lane = average_lines(frame, lines)
    return left_lane, right_lane


def find_lane_center(frame, left_lane, right_lane):
    h, w = frame.shape[:2]

    if left_lane is not None and right_lane is not None:
        lane_center = int((left_lane[0] + right_lane[0]) / 2)
        return lane_center

    if left_lane is not None:
        return left_lane[0] + 180

    if right_lane is not None:
        return right_lane[0] - 180

    return w // 2


def detect_objects(frame, model, device):
    if model is None:
        return []

    allowed_classes = ["person", "car", "truck", "bus", "motorcycle", "bicycle"]
    objects = []

    try:
        results = model.predict(frame, conf=confidence_threshold, verbose=False, device=device)
    except:
        return []

    for result in results:
        if result.boxes is None:
            continue

        for box in result.boxes:
            class_id = int(box.cls[0].item())
            name = model.names[class_id]

            if name not in allowed_classes:
                continue

            conf = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            objects.append({
                "name": name,
                "conf": conf,
                "box": (x1, y1, x2, y2)
            })

    return objects



def check_obstacle(frame, objects):
    h, w = frame.shape[:2]

    danger_line = int(h * 0.52)
    front_left = int(w * 0.32)
    front_right = int(w * 0.68)

    obstacle_state = "clear"
    obstacle_side = None
    obstacle_name = None
    biggest_area = 0

    for obj in objects:
        x1, y1, x2, y2 = obj["box"]

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        area = (x2 - x1) * (y2 - y1)

        if front_left <= cx <= front_right and cy >= danger_line:
            if area > biggest_area:
                biggest_area = area
                obstacle_name = obj["name"]

                if cx < int(w * 0.45):
                    obstacle_side = "left"
                elif cx > int(w * 0.55):
                    obstacle_side = "right"
                else:
                    obstacle_side = "front"

                if area > 50000:
                    obstacle_state = "close"
                elif area > 22000:
                    obstacle_state = "medium"
                else:
                    obstacle_state = "clear"

    return obstacle_state, obstacle_side, obstacle_name



def make_decision(frame, lane_center, obstacle_state, obstacle_side):
    w = frame.shape[1]
    car_center = w // 2

    difference = lane_center - car_center

    if obstacle_state == "close":
        if obstacle_side == "left":
            return "avoid right"
        elif obstacle_side == "right":
            return "avoid left"
        else:
            return "stop"

    if obstacle_state == "medium":
        if obstacle_side == "left":
            return "right"
        elif obstacle_side == "right":
            return "left"
        else:
            return "slow"

    turn_threshold = 80
    dead_zone = 20  # no turning inside this range

    if abs(difference) < dead_zone:
        return "forward"

    if difference < -turn_threshold:
        return "left"
    elif difference > turn_threshold:
        return "right"

    return "forward"


def draw_lanes(frame, left_lane, right_lane):
    output = frame.copy()

    if left_lane is not None:
        x1, y1, x2, y2 = left_lane
        cv2.line(output, (x1, y1), (x2, y2), (0, 255, 0), 6)

    if right_lane is not None:
        x1, y1, x2, y2 = right_lane
        cv2.line(output, (x1, y1), (x2, y2), (0, 255, 0), 6)

    return output



def draw_objects(frame, objects):
    output = frame.copy()

    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        name = obj["name"]
        conf = obj["conf"]

        text = name + " " + str(round(conf, 2))

        cv2.rectangle(output, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(
            output,
            text,
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 0, 0),
            2
        )

    return output

def detect_corridor_center(frame):
    h, w = frame.shape[:2]

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blur, 50, 150)

    mask = np.zeros_like(edges)

    roi_points = np.array([[
        (int(w * 0.05), h),
        (int(w * 0.20), int(h * 0.45)),
        (int(w * 0.80), int(h * 0.45)),
        (int(w * 0.95), h)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, roi_points, 255)

    roi = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        roi,
        2,
        np.pi / 180,
        45,
        minLineLength=50,
        maxLineGap=90
    )

    left_x = []
    right_x = []

    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line.reshape(4)

            if x1 == x2:
                continue

            slope = (y2 - y1) / (x2 - x1)

            if abs(slope) < 0.3:
                continue

            mid_x = (x1 + x2) // 2

            if mid_x < w // 2:
                left_x.append(mid_x)
            else:
                right_x.append(mid_x)

    if len(left_x) > 0 and len(right_x) > 0:
        left_wall = int(np.mean(left_x))
        right_wall = int(np.mean(right_x))
        corridor_center = (left_wall + right_wall) // 2

    elif len(left_x) > 0:
        left_wall = int(np.mean(left_x))
        corridor_center = left_wall + int(w * 0.35)

    elif len(right_x) > 0:
        right_wall = int(np.mean(right_x))
        corridor_center = right_wall - int(w * 0.35)

    else:
        corridor_center = w // 2

    return corridor_center, roi



def draw_info(frame, lane_center, decision, obstacle_name, obstacle_state, obstacle_side):
    output = frame.copy()
    h, w = output.shape[:2]

    car_center = w // 2
    difference = lane_center - car_center

    # draw center lines
    cv2.line(output, (car_center, h), (car_center, int(h * 0.75)), (0, 0, 255), 2)
    cv2.line(output, (lane_center, h), (lane_center, int(h * 0.75)), (0, 200, 200), 2)

    font = cv2.FONT_HERSHEY_SIMPLEX
    color_main = (0, 0, 150)      # dark green
    color_secondary = (180, 80, 80)  # dark gray
    size_main = 0.9
    size_small = 0.6

    cv2.putText(
        output,
        "Decision: " + decision,
        (20, 35),
        font,
        size_main,
        color_main,
        2
    )

    cv2.putText(
        output,
        "Lane Center: " + str(lane_center),
        (20, 70),
        font,
        size_small,
        color_secondary,
        2
    )

    cv2.putText(
        output,
        "Car Center: " + str(car_center),
        (20, 95),
        font,
        size_small,
        color_secondary,
        2
    )

    cv2.putText(
        output,
        "Difference: " + str(int(difference)),
        (20, 120),
        font,
        size_small,
        color_secondary,
        2
    )

    if obstacle_name is not None:
        text = "Object: " + obstacle_name + " | " + obstacle_state

        if obstacle_side is not None:
            text += " | " + obstacle_side

        cv2.putText(
            output,
            text,
            (20, 150),
            font,
            size_small,
            (150, 120, 0),   # soft brown
            2
        )

    return output

def run_system(source=0):
    model, device = load_yolo()

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print("Video not opened")
        return

    while True:
        ok, frame = cap.read()

        #if not not ok:
         #   frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        #else:
          #  print("Video ended")
           #z break

        frame = cv2.resize(frame, (frame_width, frame_height))

        gray, edges, color_mask, lane_roi = prepare_lane(frame)

        left_lane, right_lane = detect_lanes(frame, lane_roi)

        line_center = find_lane_center(frame, left_lane, right_lane)

        lane_center = smooth_lane_center(line_center)

        objects = detect_objects(frame, model, device)

        obstacle_state, obstacle_side, obstacle_name = check_obstacle(frame, objects)

        # decision
        raw_decision = make_decision(
            frame,
            lane_center,
            obstacle_state,
            obstacle_side
        )

        stable_decision = get_stable_decision(raw_decision)

        if stable_decision is not None:
            decision = stable_decision
        else:
            decision = raw_decision

        handle_audio(stable_decision)

        # drawing
        output = draw_lanes(frame, left_lane, right_lane)

        output = draw_objects(output, objects)

        output = draw_info(
            output,
            lane_center,
            decision,
            obstacle_name,
            obstacle_state,
            obstacle_side
        )

        cv2.imshow("Final Output", output)
        cv2.imshow("Gray", gray)
        cv2.imshow("Edges", edges)
        cv2.imshow("Color Mask", color_mask)
        cv2.imshow("Lane ROI", lane_roi)

        print("Decision:", decision)

        key = cv2.waitKey(1) & 0xFF

        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


#run_system(0)
#run_system("http://192.168.137.121/stream")

run_system(r"videos\80400-572395752.mp4")