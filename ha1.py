
import pandas as pd
from datetime import datetime
import numpy as np
import os
import urllib.request
import argparse
import sys
import math
from asnn.api import asnn
from asnn.types import *
import cv2 as cv
import time
import threading
import queue


import websocket
import json

GRID0 = 20
GRID1 = 40
GRID2 = 80
LISTSIZE = 65
SPAN = 1
NUM_CLS = 1
MAX_BOXES = 500
OBJ_THRESH = 0.4
NMS_THRESH = 0.5
mean = [0, 0, 0]
var = [255]


# Home Assistant WebSocket details
HA_URL = "ws://192.168.1.34:8123/api/websocket"
HA_TOKEN = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiIzN2EzYjUyNDk3NWI0NWQ2YmRiZjg2YzgxODk3OWRlMiIsImlhdCI6MTc1NjQ2MDczOCwiZXhwIjoyMDcxODIwNzM4fQ.QnQTfOHlCKKeITCn3VZISiwf_ZBVNL9oX9ojmX8ZDRc"

# Zone → Light entity mapping
zone_lights = {
    1: "light.tz3210_ksuiwy91_ts0505b_light_7",
    5: "light.tz3210_9rmssnf0_ts0502b_light_3",
    3: "light.tz3210_ksuiwy91_ts0505b_light_8",
    4: "light.tz3210_ksuiwy91_ts0505b_light_3",
    2: "light.tz3210_9rmssnf0_ts0502b_light_5",
    6: "light.tz3210_ksuiwy91_ts0505b_light_4"
}

os.environ["QT_QPA_PLATFORM"] = "xcb"

constant_martix = np.array([[0,  1,  2,  3,
                             4,  5,  6,  7,
                             8,  9,  10, 11,
                             12, 13, 14, 15]]).T

CLASSES = ("Person",)


# CLASSES = ("person", "bicycle", "car","motorbike ","aeroplane ","bus ","train","truck ","boat","traffic light",
#            "fire hydrant","stop sign ","parking meter","bench","bird","cat","dog ","horse ","sheep","cow","elephant",
#            "bear","zebra ","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite",
#            "baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife ",
#            "spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza ","donut","cake","chair","sofa",
#            "pottedplant","bed","diningtable","toilet ","tvmonitor","laptop    ","mouse    ","remote ","keyboard ","cell phone","microwave ",
#            "oven ","toaster","sink","refrigerator ","book","clock","vase","scissors ","teddy bear ","hair drier", "toothbrush ")


# ---- PERSON TIMER MANAGEMENT ----
zone_timers = {}   # {zone_id: {"start": datetime, "last_seen": datetime}}
log_file = "zone_logs.xlsx"

# Initialize Excel file if not exists
if not os.path.exists(log_file):
    df = pd.DataFrame(columns=["Zone ID", "Start Time", "End Time", "Duration"])
    df.to_excel(log_file, index=False)


# Connect to HA WebSocket
def connect_ha():
    ws = websocket.WebSocket()
    ws.connect(HA_URL)
    auth_msg = ws.recv()  # wait for auth_required
    ws.send(json.dumps({"type": "auth", "access_token": HA_TOKEN}))
    auth_resp = ws.recv()
    print("[HA] Auth response:", auth_resp)
    return ws

# ha_ws = connect_ha()

def call_service(entity_id, turn_on=True):
    global ha_ws
    action = "turn_on" if turn_on else "turn_off"
    msg = {
        "id": 1,
        "type": "call_service",
        "domain": "light",
        "service": action,
        "target": {"entity_id": entity_id}
    }
    try:
        ha_ws.send(json.dumps(msg))
        print(f"[HA] {action.upper()} {entity_id}")
    except Exception as e:
        print(f"[HA ERROR] {e} -> reconnecting...")
        try:
            ha_ws = connect_ha()   # ✅ correct function name
            ha_ws.send(json.dumps(msg))
        except Exception as e2:
            print(f"[HA ERROR] Reconnect failed: {e2}")


# def call_service(entity_id, turn_on=True):
#     """Turn on/off light in Home Assistant"""
#     msg = {
#         "id": int(time.time()),  # unique ID
#         "type": "call_service",
#         "domain": "light",
#         "service": "turn_on" if turn_on else "turn_off",
#         "target": {"entity_id": entity_id}
#     }
#     ha_ws.send(json.dumps(msg))
#     print(f"[HA] {'ON' if turn_on else 'OFF'} {entity_id}")


def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def softmax(x, axis=0):
    x = np.exp(x)
    return x / x.sum(axis=axis, keepdims=True)

def process(input):
    grid_h, grid_w = map(int, input.shape[0:2])
    
    box_class_probs = sigmoid(input[..., :NUM_CLS])

    box_0 = softmax(input[..., NUM_CLS: NUM_CLS + 16], -1)
    box_1 = softmax(input[..., NUM_CLS + 16:NUM_CLS + 32], -1)
    box_2 = softmax(input[..., NUM_CLS + 32:NUM_CLS + 48], -1)
    box_3 = softmax(input[..., NUM_CLS + 48:NUM_CLS + 64], -1)
    
    result = np.zeros((grid_h, grid_w, 1, 4))
    result[..., 0] = np.dot(box_0, constant_martix)[..., 0]
    result[..., 1] = np.dot(box_1, constant_martix)[..., 0]
    result[..., 2] = np.dot(box_2, constant_martix)[..., 0]
    result[..., 3] = np.dot(box_3, constant_martix)[..., 0]

    col = np.tile(np.arange(0, grid_w), grid_w).reshape(-1, grid_w)
    row = np.tile(np.arange(0, grid_h).reshape(-1, 1), grid_h)

    col = col.reshape(grid_h, grid_w, 1, 1)
    row = row.reshape(grid_h, grid_w, 1, 1)
    grid = np.concatenate((col, row), axis=-1)

    result[..., 0:2] = (0.5 - result[..., 0:2] + grid) / (grid_w, grid_h)
    result[..., 2:4] = (0.5 + result[..., 2:4] + grid) / (grid_w, grid_h)

    return result, box_class_probs

def filter_boxes(boxes, box_class_probs):
    box_classes = np.argmax(box_class_probs, axis=-1)
    box_class_scores = np.max(box_class_probs, axis=-1)
    pos = np.where(box_class_scores >= OBJ_THRESH)

    boxes = boxes[pos]
    classes = box_classes[pos]
    scores = box_class_scores[pos]

    return boxes, classes, scores

def nms_boxes(boxes, scores):
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w1 = np.maximum(0.0, xx2 - xx1 + 0.00001)
        h1 = np.maximum(0.0, yy2 - yy1 + 0.00001)
        inter = w1 * h1

        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= NMS_THRESH)[0]
        order = order[inds + 1]
    keep = np.array(keep)
    return keep

def yolov3_post_process(input_data):
    boxes, classes, scores = [], [], []
    for i in range(3):
        result, confidence = process(input_data[i])
        b, c, s = filter_boxes(result, confidence)
        boxes.append(b)
        classes.append(c)
        scores.append(s)

    boxes = np.concatenate(boxes)
    classes = np.concatenate(classes)
    scores = np.concatenate(scores)

    nboxes, nclasses, nscores = [], [], []
    for c in set(classes):
        inds = np.where(classes == c)
        b = boxes[inds]
        c = classes[inds]
        s = scores[inds]

        keep = nms_boxes(b, s)

        nboxes.append(b[keep])
        nclasses.append(c[keep])
        nscores.append(s[keep])

    if not nclasses and not nscores:
        return None, None, None

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, scores, classes

# ---- ZONE MANAGEMENT ----
zones = []         # List to store zones
zone_id = 0        # Auto-increment zone IDs
drawing = False    # Flag for drawing state
start_point = None # Start corner of rectangle

def mouse_callback(event, x, y, flags, param):
    global drawing, start_point, zone_id, zones

    if event == cv.EVENT_LBUTTONDOWN:
        drawing = True
        start_point = (x, y)

    elif event == cv.EVENT_LBUTTONUP:
        drawing = False
        end_point = (x, y)
        zone_id += 1

        # Normalize coordinates (so x1<x2, y1<y2 always)
        x1, y1 = start_point
        x2, y2 = end_point
        x_min, y_min = min(x1, x2), min(y1, y2)
        x_max, y_max = max(x1, x2), max(y1, y2)

        zones.append({"id": zone_id, "x1": x_min, "y1": y_min, "x2": x_max, "y2": y_max})
        print(f"Zone {zone_id} created: ({x_min},{y_min}) to ({x_max},{y_max})")

# ---- END ZONE MANAGEMENT ----
def point_in_zone(point, zone):
    """Check if point (x,y) lies inside a rectangular zone"""
    x, y = point
    return zone["x1"] <= x <= zone["x2"] and zone["y1"] <= y <= zone["y2"]

def get_zone_id(x, y):
    """Return zone id if (x,y) is inside any zone, else None"""
    for zone in zones:
        if point_in_zone((x, y), zone):
            return zone["id"]
    return None

def draw(image, boxes, scores, classes):
    global zone_timers, zone_lights, ha_ws

    now = datetime.now()

    # ✅ Draw detections and handle active zones
    for box, score, cl in zip(boxes, scores, classes):
        if score < 0.5 or cl != 0:  # only person class
            continue

        x1, y1, x2, y2 = box
        x1, y1, x2, y2 = int(x1 * image.shape[1]), int(y1 * image.shape[0]), int(x2 * image.shape[1]), int(y2 * image.shape[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Draw box + center point
        cv.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv.circle(image, (cx, cy), 5, (0, 0, 255), -1)

        # Determine zone ID
        zone_id = get_zone_id(cx, cy)
        if zone_id is None:
            continue

        # ✅ Start or refresh timer
        if zone_id not in zone_timers:
            zone_timers[zone_id] = {"start": now, "last_seen": now}
            print(f"[ZONE {zone_id}] Person entered at {now}")

            # 👉 Turn ON light in HA
            if zone_id in zone_lights:
                call_service(zone_lights[zone_id], turn_on=True)
        else:
            zone_timers[zone_id]["last_seen"] = now

        # Display timer on frame
        elapsed = (now - zone_timers[zone_id]["start"]).total_seconds()
        cv.putText(image, f"Zone {zone_id}: {int(elapsed)}s",
                   (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    # ✅ Check for expired timers
    expired_zones = []
    for zid, tdata in zone_timers.items():
        if (now - tdata["last_seen"]).total_seconds() > 60:  # timeout (1 min no detection)
            duration = (tdata["last_seen"] - tdata["start"]).total_seconds()
            print(f"[ZONE {zid}] Session ended. Duration: {duration:.1f}s")

            # --- Save to Excel ---
            if os.path.exists(log_file):
                df = pd.read_excel(log_file)
            else:
                df = pd.DataFrame(columns=["Zone ID", "Start Time", "End Time", "Duration"])

            new_entry = pd.DataFrame([{
                "Zone ID": zid,
                "Start Time": tdata["start"],
                "End Time": tdata["last_seen"],
                "Duration": duration
            }])

            df = pd.concat([df, new_entry], ignore_index=True)
            df.to_excel(log_file, index=False)

            # 👉 Turn OFF light in HA
            if zid in zone_lights:
                call_service(zone_lights[zid], turn_on=False)

            expired_zones.append(zid)

    # Cleanup expired zones
    for zid in expired_zones:
        del zone_timers[zid]

    return image


# def draw(image, boxes, scores, classes):
#     global zone_timers, zone_lights, ha_ws, df, writer

#     now = datetime.now()

#     # ✅ Draw detections and handle active zones
#     for box, score, cl in zip(boxes, scores, classes):
#         if score < 0.5 or cl != 0:  # only person class
#             continue

#         x1, y1, x2, y2 = box
#         x1, y1, x2, y2 = int(x1 * image.shape[1]), int(y1 * image.shape[0]), int(x2 * image.shape[1]), int(y2 * image.shape[0])
#         cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

#         # Draw box + center point
#         cv.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
#         cv.circle(image, (cx, cy), 5, (0, 0, 255), -1)

#         # Determine zone ID (your custom function)
#         zone_id = get_zone_id(cx, cy)
#         if zone_id is None:
#             continue

#         # ✅ Start or refresh timer
#         if zone_id not in zone_timers:
#             zone_timers[zone_id] = {"start": now, "last_seen": now}
#             print(f"[ZONE {zone_id}] Person entered at {now}")

#             # 👉 Turn ON light in HA
#             if zone_id in zone_lights:
#                 call_service(zone_lights[zone_id], turn_on=True)
#         else:
#             zone_timers[zone_id]["last_seen"] = now

#         # Display timer on frame
#         elapsed = (now - zone_timers[zone_id]["start"]).total_seconds()
#         cv.putText(image, f"Zone {zone_id}: {int(elapsed)}s",
#                    (x1, y1 - 10), cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

#     # ✅ Check for expired timers
#     expired_zones = []
#     for zid, tdata in zone_timers.items():
#         if (now - tdata["last_seen"]).total_seconds() > 60:  # timeout
#             duration = (tdata["last_seen"] - tdata["start"]).total_seconds()
#             print(f"[ZONE {zid}] Session ended. Duration: {duration:.1f}s")

#             # Log to Excel
#             df = pd.concat([df, pd.DataFrame([{
#                 "Zone": zid, "Start": tdata["start"],
#                 "End": tdata["last_seen"], "Duration": duration
#             }])])
#             df.to_excel(writer, index=False)
#             writer.save()

#             # 👉 Turn OFF light in HA
#             if zid in zone_lights:
#                 call_service(zone_lights[zid], turn_on=False)

#             expired_zones.append(zid)

#     # Cleanup expired zones
#     for zid in expired_zones:
#         del zone_timers[zid]

#     return image

# Frame capture thread
frame_queue = queue.Queue(maxsize=1)

def capture_frames(cap_type, cap_num):
    """Threaded frame capture with auto-reconnect"""
    def open_camera():
        if cap_type == "usb":
            cap = cv.VideoCapture(int(cap_num), cv.CAP_V4L2)
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
        elif cap_type == "rtsp":
            rtsp_url = f"{cap_num}?tcp&buffer_size=0&fflags=nobuffer&flags=low_delay"
            cap = cv.VideoCapture(rtsp_url, cv.CAP_FFMPEG)
            cap.set(cv.CAP_PROP_FRAME_WIDTH, 640)
            cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
            cap.set(cv.CAP_PROP_FPS, 15)
            cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
        elif cap_type == "mipi":
            pipeline = f"v4l2src device=/dev/video{cap_num} io-mode=dmabuf ! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 ! queue ! videoconvert ! appsink"
            cap = cv.VideoCapture(pipeline, cv.CAP_GSTREAMER)
        else:
            sys.exit(f'Unsupport camera type \'{cap_type}\' !!!')
        return cap

    cap = open_camera()
    retry_delay = 5  # seconds before retry

    while True:
        if not cap.isOpened():
            print("[WARN] Camera feed lost. Reconnecting...")
            cap.release()
            time.sleep(retry_delay)
            cap = open_camera()
            continue

        # Skip frames to reduce latency
        for _ in range(5):
            cap.grab()

        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] Empty frame. Reconnecting...")
            cap.release()
            time.sleep(retry_delay)
            cap = open_camera()
            continue

        # Put frame into queue (replace old if full)
        try:
            frame_queue.put_nowait(frame)
        except queue.Full:
            pass

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", help="Path to C static library file")
    parser.add_argument("--model", help="Path to nbg file")
    parser.add_argument("--type", help="the type for video device")
    parser.add_argument("--device", help="the number for video device")
    parser.add_argument("--level", help="Information printer level: 0/1/2")

    args = parser.parse_args()
    
    if args.model:
        if not os.path.exists(args.model):
            sys.exit(f'Model \'{args.model}\' not exist')
        model = args.model
    else:
        sys.exit("NBG file not found !!! Please use format: --model")
    if args.device:
        cap_num = args.device
    else:
        sys.exit("video device not found !!! Please use format :--device ")
    if args.type:
        cap_type = args.type
    else:
        sys.exit("video device not found !!! Please use format :--type ")
    if args.library:
        if not os.path.exists(args.library):
            sys.exit(f'C static library \'{args.library}\' not exist')
        library = args.library
    else:
        sys.exit("C static library not found !!! Please use format: --library")
    if args.level in ['1', '2']:
        level = int(args.level)
    else:
        level = 0
    
    yolov3 = asnn('Electron')
    print(f' |---+ ASNN Version: {yolov3.get_nn_version()} +---| ')

    print('Start init neural network ...')
    yolov3.nn_init(library=library, model=model, level=level)
    print('Done.')
    
    # Start capture thread
    capture_thread = threading.Thread(target=capture_frames, args=(cap_type, cap_num), daemon=True)
    capture_thread.start()

    # Create display window
    cv.namedWindow("capture", cv.WINDOW_NORMAL)
    cv.resizeWindow("capture", 640, 480)

    # FPS tracking
    frame_count = 0
    start_time = time.time()

    while True:
        try:
            orig_img = frame_queue.get(timeout=1)
        except queue.Empty:
            continue

        start = time.time()
        img = cv.resize(orig_img, (640, 640)).astype(np.float32)
        img[:, :, 0] = img[:, :, 0] - mean[0]
        img[:, :, 1] = img[:, :, 1] - mean[1]
        img[:, :, 2] = img[:, :, 2] - mean[2]
        img = img / var[0]
    
        img = img.transpose(2, 0, 1)
        
        cv_img = [img]
        
        data = yolov3.nn_inference(cv_img, platform='ONNX', reorder='2 1 0', output_tensor=3, output_format=output_format.OUT_FORMAT_FLOAT32)
        
        input0_data = data[2]
        input1_data = data[1]
        input2_data = data[0]

        input0_data = input0_data.reshape(SPAN, LISTSIZE, GRID0, GRID0)
        input1_data = input1_data.reshape(SPAN, LISTSIZE, GRID1, GRID1)
        input2_data = input2_data.reshape(SPAN, LISTSIZE, GRID2, GRID2)
        
        input_data = [
            np.transpose(input0_data, (2, 3, 0, 1)),
            np.transpose(input1_data, (2, 3, 0, 1)),
            np.transpose(input2_data, (2, 3, 0, 1))
        ]

        boxes, scores, classes = yolov3_post_process(input_data)

        if boxes is not None:
            draw(orig_img, boxes, scores, classes)

        cv.imshow("capture", orig_img)
        cv.setMouseCallback("capture", mouse_callback)
        end = time.time()
        
        # Log FPS every 30 frames
        frame_count += 1
        if frame_count % 30 == 0:
            elapsed = time.time() - start_time
            print(f"FPS: {frame_count / elapsed:.2f}, Inference time: {end - start:.3f}s")
            frame_count = 0
            start_time = time.time()

        if cv.waitKey(1) & 0xFF == ord('q'):
            break
    
    cv.destroyAllWindows()