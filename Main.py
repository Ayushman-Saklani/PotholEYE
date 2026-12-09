<h5>This file contains the code that starts the camera, automation and control</h1>
#!/usr/bin/env python3
"""Realtime MANUAL/AUTO pothole rover with mock and hardware backends.

Run `python main.py` for mock mode or `python main.py --real` for hardware.
The Flask API defaults to port 5000. Serial commands are F/B/L/R/S; the
sensor streams distances as D:<cm>. Manual drive commands use a watchdog.
"""

from __future__ import annotations

import argparse
import hmac
import logging
import math
import random
import signal
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import List, Optional, Tuple

CAMERA_BACKEND = "mock"
DETECTOR_BACKEND = "mock"
MOTOR_BACKEND = "mock"
DISTANCE_BACKEND = "mock"

CAMERA_SOURCE = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
MOCK_CAMERA_FPS = 20
JPEG_QUALITY = 70
STREAM_MAX_FPS = 20

MODEL_PATH = "models/pothole_yolov8.pt"
YOLO_CONF = 0.40
YOLO_IMGSZ = 640
YOLO_DEVICE = None
POTHOLE_CLASS_NAMES = {"pothole"}

SERIAL_PORT = "/dev/ttyUSB0"
SERIAL_BAUD = 115200

MOTOR_PINS = {
    "left":  {"forward": 17, "backward": 27, "enable": 12},
    "right": {"forward": 22, "backward": 23, "enable": 13},
}
ULTRASONIC_TRIG_PIN = 5
ULTRASONIC_ECHO_PIN = 6      # HC-SR04 echo is 5 V: use a voltage divider for the Pi!
ULTRASONIC_MAX_CM = 200

MOTOR_SPEED = 0.70
TURN_SPEED = 0.60

OBSTACLE_WARN_CM = 50
OBSTACLE_STOP_CM = 25
MANUAL_EMERGENCY_STOP_CM = 15
MANUAL_SAFETY_OVERRIDE = True
DISTANCE_STALE_S = 1.0
VISION_STALE_S = 2.0

PATH_ZONE_X = (0.25, 0.75)
POTHOLE_NEAR_Y = 0.55

CONTROL_HZ = 20
AVOID_PAUSE_S = 0.25
AVOID_TURN_S = 0.70
OBSTACLE_DEFAULT_TURN = "LEFT"
OBSTACLE_REPEAT_WINDOW_S = 3.0

DEFAULT_MODE = "MANUAL"
MANUAL_CMD_TIMEOUT_S = 0.5

ULTRASONIC_HZ = 10
STATUS_PRINT_S = 1.0

SERVER_HOST = "0.0.0.0"
SERVER_PORT = 5000
API_TOKEN = ""

log = logging.getLogger("potholeye")


class Mode(str, Enum):
    MANUAL = "MANUAL"
    AUTO = "AUTO"


class Command(str, Enum):
    FORWARD = "FORWARD"
    BACKWARD = "BACKWARD"
    LEFT = "LEFT"
    RIGHT = "RIGHT"
    STOP = "STOP"

@dataclass
class Detection:
    """One pothole bounding box in pixel coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    label: str = "pothole"

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    def to_dict(self) -> dict:
        return {
            "box": [round(self.x1), round(self.y1), round(self.x2), round(self.y2)],
            "conf": round(self.conf, 2),
            "label": self.label,
        }


def is_in_path(det: Detection, width: int, height: int) -> bool:
    """True if the pothole overlaps the driving corridor AND is close enough to matter."""
    zone_left, zone_right = PATH_ZONE_X[0] * width, PATH_ZONE_X[1] * width
    overlaps = det.x2 >= zone_left and det.x1 <= zone_right
    near = det.y2 >= POTHOLE_NEAR_Y * height
    return overlaps and near


class SharedState:
    def __init__(self) -> None:
        self._cv = threading.Condition()
        self._mode = Mode(DEFAULT_MODE)

        self._distance_cm: Optional[float] = None
        self._distance_ts = 0.0

        self._detections: List[Detection] = []
        self._frame_size: Tuple[int, int] = (FRAME_WIDTH, FRAME_HEIGHT)
        self._jpeg: Optional[bytes] = None
        self._frame_id = 0
        self._frame_ts = 0.0
        self._fps = 0.0

        self._manual_cmd = Command.STOP
        self._manual_ts = 0.0

        self._action = "IDLE"
        self._warning = ""

    def set_mode(self, mode: Mode) -> None:
        with self._cv:
            if mode != self._mode:
                log.info("Mode -> %s", mode.value)
            self._mode = mode
            self._manual_cmd = Command.STOP

    def get_mode(self) -> Mode:
        with self._cv:
            return self._mode

    def set_manual_command(self, cmd: Command) -> None:
        with self._cv:
            self._manual_cmd = cmd
            self._manual_ts = time.monotonic()

    def get_manual_command(self) -> Tuple[Command, float]:
        """Returns (command, age in seconds)."""
        with self._cv:
            return self._manual_cmd, time.monotonic() - self._manual_ts

    def set_distance(self, cm: Optional[float]) -> None:
        with self._cv:
            self._distance_cm = cm
            self._distance_ts = time.monotonic()

    def get_distance(self) -> Optional[float]:
        """Latest distance in cm, or None if missing/stale."""
        with self._cv:
            if self._distance_cm is None:
                return None
            if time.monotonic() - self._distance_ts > DISTANCE_STALE_S:
                return None
            return self._distance_cm

    def publish_frame(self, jpeg: bytes, dets: List[Detection],
                      size: Tuple[int, int], fps: float) -> None:
        with self._cv:
            self._jpeg = jpeg
            self._detections = dets
            self._frame_size = size
            self._fps = fps
            self._frame_id += 1
            self._frame_ts = time.monotonic()
            self._cv.notify_all()

    def wait_for_frame(self, last_id: int, timeout: float = 1.0) -> Tuple[Optional[bytes], int]:
        with self._cv:
            self._cv.wait_for(lambda: self._frame_id != last_id, timeout)
            return self._jpeg, self._frame_id

    def get_vision(self) -> Tuple[List[Detection], Tuple[int, int], float]:
        """Returns (detections, (width, height), age of last frame in seconds)."""
        with self._cv:
            age = time.monotonic() - self._frame_ts if self._frame_ts else float("inf")
            return list(self._detections), self._frame_size, age

    def set_status(self, action: str, warning: str = "") -> None:
        with self._cv:
            self._action = action
            self._warning = warning

    def status_dict(self) -> dict:
        dist = self.get_distance()
        with self._cv:
            w, h = self._frame_size
            in_path = [d for d in self._detections if is_in_path(d, w, h)]
            return {
                "mode": self._mode.value,
                "distance_cm": None if dist is None else round(dist, 1),
                "obstacle_warning": dist is not None and dist <= OBSTACLE_WARN_CM,
                "obstacle_stop": dist is not None and dist <= OBSTACLE_STOP_CM,
                "pothole_count": len(self._detections),
                "pothole_in_path": bool(in_path),
                "detections": [d.to_dict() for d in self._detections],
                "action": self._action,
                "warning": self._warning,
                "fps": round(self._fps, 1),
                "timestamp": time.time(),
            }


class MotorDriver(ABC):
    """Backends only implement _apply(); everything else is shared."""

    def __init__(self) -> None:
        self._current: Optional[Command] = None
        self._lock = threading.Lock()

    @abstractmethod
    def _apply(self, cmd: Command) -> None: ...

    def drive(self, cmd: Command) -> None:
        with self._lock:
            if cmd == self._current:
                return
            self._apply(cmd)
            self._current = cmd

    def forward(self) -> None: self.drive(Command.FORWARD)
    def backward(self) -> None: self.drive(Command.BACKWARD)
    def left(self) -> None: self.drive(Command.LEFT)
    def right(self) -> None: self.drive(Command.RIGHT)
    def stop(self) -> None: self.drive(Command.STOP)

    def shutdown(self) -> None:
        """Force a stop no matter what the cached state says."""
        with self._lock:
            try:
                self._apply(Command.STOP)
            except Exception:
                log.exception("Failed to send final STOP")
            self._current = Command.STOP


class MockMotors(MotorDriver):
    def _apply(self, cmd: Command) -> None:
        log.info("[MOCK MOTORS] %s", cmd.value)


class SerialMotors(MotorDriver):
    CHARS = {Command.FORWARD: "F", Command.BACKWARD: "B", Command.LEFT: "L",
             Command.RIGHT: "R", Command.STOP: "S"}

    def __init__(self, link: "SerialLink") -> None:
        super().__init__()
        self.link = link

    def _apply(self, cmd: Command) -> None:
        self.link.send(self.CHARS[cmd])


class GPIOMotors(MotorDriver):
    """Two-sided tank drive through an L298N-style H-bridge (gpiozero)."""

    def __init__(self) -> None:
        super().__init__()
        from gpiozero import Motor
        self.left_motor = Motor(pwm=True, **MOTOR_PINS["left"])
        self.right_motor = Motor(pwm=True, **MOTOR_PINS["right"])

    @staticmethod
    def _set(motor, value: float) -> None:
        if value > 0:
            motor.forward(value)
        elif value < 0:
            motor.backward(-value)
        else:
            motor.stop()

    def _apply(self, cmd: Command) -> None:
        s, t = MOTOR_SPEED, TURN_SPEED
        left, right = {
            Command.FORWARD: (s, s),
            Command.BACKWARD: (-s, -s),
            Command.LEFT: (-t, t),
            Command.RIGHT: (t, -t),
            Command.STOP: (0, 0),
        }[cmd]
        self._set(self.left_motor, left)
        self._set(self.right_motor, right)


class SerialLink:
    """One serial port shared by motors (writes) and ultrasonic (reads 'D:<cm>')."""

    def __init__(self, port: str, baud: int) -> None:
        import serial
        self._ser = serial.Serial(port, baud, timeout=0.1)
        time.sleep(2.0)
        self._write_lock = threading.Lock()
        self._dist: Tuple[Optional[float], float] = (None, 0.0)
        self._closing = threading.Event()
        self._thread = threading.Thread(target=self._reader, name="serial-reader", daemon=True)
        self._thread.start()
        log.info("Serial link open on %s @ %d", port, baud)

    def _reader(self) -> None:
        while not self._closing.is_set():
            try:
                line = self._ser.readline().decode(errors="ignore").strip()
            except Exception:
                log.exception("Serial read error")
                time.sleep(0.5)
                continue
            if line.startswith("D:"):
                try:
                    self._dist = (float(line[2:]), time.monotonic())
                except ValueError:
                    pass

    def send(self, text: str) -> None:
        with self._write_lock:
            self._ser.write((text + "\n").encode())

    def latest_distance(self) -> Tuple[Optional[float], float]:
        return self._dist

    def close(self) -> None:
        self._closing.set()
        try:
            self._ser.close()
        except Exception:
            pass


class DistanceSensor(ABC):
    @abstractmethod
    def read_cm(self) -> Optional[float]:
        """Distance in cm, or None if the reading is invalid."""

    def close(self) -> None:
        pass


class MockDistance(DistanceSensor):
    """Slowly sweeps ~10-210 cm so you can watch warnings/avoidance trigger."""

    def read_cm(self) -> Optional[float]:
        t = time.monotonic()
        return max(5.0, 110 + 100 * math.sin(t * 0.35) + random.uniform(-2, 2))


class SerialDistance(DistanceSensor):
    def __init__(self, link: SerialLink) -> None:
        self.link = link

    def read_cm(self) -> Optional[float]:
        cm, ts = self.link.latest_distance()
        if cm is None or cm <= 0 or time.monotonic() - ts > DISTANCE_STALE_S:
            return None
        return cm


class GPIODistance(DistanceSensor):
    def __init__(self) -> None:
        from gpiozero import DistanceSensor as GZSensor
        self._sensor = GZSensor(echo=ULTRASONIC_ECHO_PIN, trigger=ULTRASONIC_TRIG_PIN,
                                max_distance=ULTRASONIC_MAX_CM / 100)

    def read_cm(self) -> Optional[float]:
        return self._sensor.distance * 100

    def close(self) -> None:
        self._sensor.close()


class Camera(ABC):
    @abstractmethod
    def read(self):
        """Return a BGR numpy frame, or None if no frame is available."""

    def close(self) -> None:
        pass


class OpenCVCamera(Camera):
    def __init__(self) -> None:
        import cv2
        self.cap = cv2.VideoCapture(CAMERA_SOURCE)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera source {CAMERA_SOURCE!r}")

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self) -> None:
        self.cap.release()


class MockCamera(Camera):
    """Synthetic 'road' with moving lane dashes, paced like a real camera."""

    def read(self):
        import cv2
        import numpy as np
        time.sleep(1.0 / MOCK_CAMERA_FPS)
        frame = np.full((FRAME_HEIGHT, FRAME_WIDTH, 3), 70, dtype=np.uint8)
        offset = int(time.monotonic() * 120) % 80
        for y in range(-80 + offset, FRAME_HEIGHT, 80):
            cv2.line(frame, (FRAME_WIDTH // 2, y), (FRAME_WIDTH // 2, y + 40), (200, 200, 200), 4)
        return frame


class Detector(ABC):
    @abstractmethod
    def detect(self, frame) -> List[Detection]: ...


class YoloDetector(Detector):
    def __init__(self) -> None:
        from ultralytics import YOLO
        self.model = YOLO(MODEL_PATH)
        self.names = self.model.names
        log.info("YOLO model loaded: %s", MODEL_PATH)

    def detect(self, frame) -> List[Detection]:
        result = self.model.predict(frame, conf=YOLO_CONF, imgsz=YOLO_IMGSZ,
                                    device=YOLO_DEVICE, verbose=False)[0]
        out: List[Detection] = []
        for box in result.boxes:
            label = str(self.names[int(box.cls[0])])
            if POTHOLE_CLASS_NAMES and label.lower() not in POTHOLE_CLASS_NAMES:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            out.append(Detection(x1, y1, x2, y2, float(box.conf[0]), label))
        return out


class MockDetector(Detector):
    """Fakes a 16 s cycle: centre pothole, quiet, off-path pothole, quiet."""

    def detect(self, frame) -> List[Detection]:
        h, w = frame.shape[:2]
        phase = time.monotonic() % 16
        if 4 <= phase < 7:
            return [Detection(0.40 * w, 0.55 * h, 0.60 * w, 0.80 * h, 0.88)]
        if 10 <= phase < 12:
            return [Detection(0.05 * w, 0.50 * h, 0.20 * w, 0.75 * h, 0.76)]
        return []


class VisionThread(threading.Thread):
    """Capture -> YOLO -> annotate -> JPEG, as fast as the detector allows."""

    def __init__(self, camera: Camera, detector: Detector,
                 state: SharedState, stop: threading.Event) -> None:
        super().__init__(name="vision", daemon=True)
        self.camera, self.detector, self.state, self.stop_event = camera, detector, state, stop

    def run(self) -> None:
        import cv2
        fps, last = 0.0, time.monotonic()
        while not self.stop_event.is_set():
            try:
                frame = self.camera.read()
                if frame is None:
                    time.sleep(0.05)
                    continue
                dets = self.detector.detect(frame)
                h, w = frame.shape[:2]
                self._annotate(frame, dets)
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                now = time.monotonic()
                fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-3))
                last = now
                if ok:
                    self.state.publish_frame(buf.tobytes(), dets, (w, h), fps)
            except Exception:
                log.exception("Vision loop error")
                time.sleep(0.5)

    def _annotate(self, frame, dets: List[Detection]) -> None:
        import cv2
        h, w = frame.shape[:2]

        for x in (int(PATH_ZONE_X[0] * w), int(PATH_ZONE_X[1] * w)):
            cv2.line(frame, (x, 0), (x, h), (255, 255, 0), 1)
        for d in dets:
            hot = is_in_path(d, w, h)
            colour = (0, 0, 255) if hot else (0, 165, 255)
            p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
            cv2.rectangle(frame, p1, p2, colour, 2)
            cv2.putText(frame, f"{d.label} {d.conf:.2f}", (p1[0], max(15, p1[1] - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 2)
        dist = self.state.get_distance()
        text = f"{self.state.get_mode().value} | " + ("dist --" if dist is None else f"dist {dist:.0f} cm")
        cv2.putText(frame, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)


class UltrasonicThread(threading.Thread):
    def __init__(self, sensor: DistanceSensor, state: SharedState, stop: threading.Event) -> None:
        super().__init__(name="ultrasonic", daemon=True)
        self.sensor, self.state, self.stop_event = sensor, state, stop

    def run(self) -> None:
        period = 1.0 / ULTRASONIC_HZ
        while not self.stop_event.is_set():
            try:
                self.state.set_distance(self.sensor.read_cm())
            except Exception:
                log.exception("Ultrasonic read error")
                self.state.set_distance(None)
            self.stop_event.wait(period)


class Controller(threading.Thread):
    """
    The only place that touches the motors.

    MANUAL: execute the app's latest command (with watchdog + emergency-stop safety).
    AUTO:   DRIVE forward -> on pothole-in-path or close obstacle: PAUSE -> TURN -> DRIVE.
    """

    def __init__(self, motors: MotorDriver, state: SharedState, stop: threading.Event) -> None:
        super().__init__(name="controller", daemon=True)
        self.motors, self.state, self.stop_event = motors, state, stop
        self._last_mode: Optional[Mode] = None
        self._phase = "DRIVE"
        self._phase_until = 0.0
        self._turn_cmd = Command.LEFT
        self._obstacle_dir = Command(OBSTACLE_DEFAULT_TURN)
        self._last_obstacle_avoid = -1e9

    def run(self) -> None:
        period = 1.0 / CONTROL_HZ
        while not self.stop_event.is_set():
            t0 = time.monotonic()
            try:
                self._tick(t0)
            except Exception:
                log.exception("Control error - stopping motors")
                try:
                    self.motors.stop()
                except Exception:
                    pass
            self.stop_event.wait(max(0.0, period - (time.monotonic() - t0)))
        self.motors.shutdown()

    def _tick(self, now: float) -> None:
        mode = self.state.get_mode()
        if mode != self._last_mode:
            self.motors.stop()
            self._phase = "DRIVE"
            self._last_mode = mode

        dist = self.state.get_distance()
        dets, (w, h), frame_age = self.state.get_vision()
        blocking = [d for d in dets if is_in_path(d, w, h)]

        warnings = []
        if dist is not None and dist <= OBSTACLE_WARN_CM:
            warnings.append(f"Obstacle {dist:.0f} cm")
        if blocking:
            warnings.append("Pothole in path")
        warning = " | ".join(warnings)

        if mode == Mode.MANUAL:
            self._manual_step(dist, warning)
        else:
            self._auto_step(now, dist, blocking, (w, h), frame_age, warning)

    def _manual_step(self, dist: Optional[float], warning: str) -> None:
        cmd, age = self.state.get_manual_command()
        if age > MANUAL_CMD_TIMEOUT_S:
            cmd = Command.STOP

        action = cmd.value
        if (MANUAL_SAFETY_OVERRIDE and cmd == Command.FORWARD
                and dist is not None and dist <= MANUAL_EMERGENCY_STOP_CM):
            cmd = Command.STOP                # only forward is blocked; back/turn still work
            action = "STOP (safety override)"
            warning = f"EMERGENCY STOP: obstacle {dist:.0f} cm" + (f" | {warning}" if warning else "")

        self.motors.drive(cmd)
        self.state.set_status(action, warning)

    def _auto_step(self, now: float, dist: Optional[float], blocking: List[Detection],
                   size: Tuple[int, int], frame_age: float, warning: str) -> None:

        if dist is None:
            self.motors.stop()
            self._phase = "DRIVE"
            self.state.set_status("HOLD (no distance data)", "Distance sensor unavailable")
            return
        if frame_age > VISION_STALE_S:
            self.motors.stop()
            self._phase = "DRIVE"
            self.state.set_status("HOLD (no camera data)", "No fresh camera frames")
            return

        if self._phase == "PAUSE":
            self.motors.stop()
            if now >= self._phase_until:
                self._phase, self._phase_until = "TURN", now + AVOID_TURN_S
                self.state.set_status(f"TURN {self._turn_cmd.value}", warning)
            return
        if self._phase == "TURN":
            self.motors.drive(self._turn_cmd)
            if now >= self._phase_until:
                self._phase = "DRIVE"
                self.motors.stop()
            return

        obstacle = dist <= OBSTACLE_STOP_CM
        if blocking or obstacle:
            self._begin_avoidance(now, dist, blocking, size, warning)
        else:
            self.motors.forward()
            self.state.set_status("FORWARD", warning)

    def _begin_avoidance(self, now: float, dist: float, blocking: List[Detection],
                         size: Tuple[int, int], warning: str) -> None:
        w, _ = size
        if blocking:
            nearest = max(blocking, key=lambda d: d.y2)
            self._turn_cmd = Command.RIGHT if nearest.cx < w / 2 else Command.LEFT
            reason = "pothole"
        else:
            if now - self._last_obstacle_avoid < OBSTACLE_REPEAT_WINDOW_S:

                self._obstacle_dir = Command.LEFT if self._obstacle_dir == Command.RIGHT else Command.RIGHT
            self._last_obstacle_avoid = now
            self._turn_cmd = self._obstacle_dir
            reason = f"obstacle {dist:.0f} cm"

        self.motors.stop()
        self._phase, self._phase_until = "PAUSE", now + AVOID_PAUSE_S
        self.state.set_status(f"STOP: {reason}, will turn {self._turn_cmd.value}", warning)


class StatusThread(threading.Thread):
    def __init__(self, state: SharedState, stop: threading.Event) -> None:
        super().__init__(name="status", daemon=True)
        self.state, self.stop_event = state, stop

    def run(self) -> None:
        while not self.stop_event.is_set():
            s = self.state.status_dict()
            dist = "--" if s["distance_cm"] is None else f"{s['distance_cm']} cm"
            confs = ",".join(f"{d['conf']:.2f}" for d in s["detections"])
            lines = [f"MODE {s['mode']}", f"DIST {dist}",
                     f"POTHOLES {s['pothole_count']}" + (f" ({confs})" if confs else ""),
                     f"ACT {s['action']}"]
            if s["warning"]:
                lines.append(f"WARN {s['warning']}")
            log.info(" | ".join(lines))
            self.stop_event.wait(STATUS_PRINT_S)


TEST_PAGE = """<!doctype html>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>PotholEYE</title>
<style>
 body{font-family:sans-serif;background:#111;color:#eee;text-align:center}
 img{max-width:100%;border-radius:8px;min-height:120px;background:#222}
 button{font-size:1.2rem;margin:4px;padding:14px 20px;border-radius:8px}
 pre{text-align:left;display:inline-block}
</style>
<h2>PotholEYE</h2>
<img id=v>
<div><pre id=s>connecting...</pre></div>
<div><button onclick="setMode('MANUAL')">MANUAL</button>
     <button onclick="setMode('AUTO')">AUTO</button></div>
<div>
 <button data-c=FORWARD>&#9650;</button><br>
 <button data-c=LEFT>&#9664;</button><button data-c=STOP>&#9632;</button><button data-c=RIGHT>&#9654;</button><br>
 <button data-c=BACKWARD>&#9660;</button>
</div>
<script>
const T = new URLSearchParams(location.search).get('token') || '';
const H = {'Content-Type':'application/json','X-API-Token':T};
document.getElementById('v').src = '/video?token=' + encodeURIComponent(T);
const post = (url, body) => fetch(url, {method:'POST', headers:H, body:JSON.stringify(body)});
const setMode = m => post('/mode', {mode:m});
let timer = null;
document.querySelectorAll('button[data-c]').forEach(b => {
  const c = b.dataset.c;
  const stop = () => { if (timer) { clearInterval(timer); timer = null; post('/drive', {command:'STOP'}); } };
  b.onpointerdown = () => {
    post('/drive', {command:c});
    if (c !== 'STOP') { clearInterval(timer); timer = setInterval(() => post('/drive', {command:c}), 200); }
  };
  b.onpointerup = stop; b.onpointerleave = stop;
});
setInterval(async () => {
  try {
    const r = await (await fetch('/status?token=' + encodeURIComponent(T))).json();
    document.getElementById('s').textContent =
      `mode: ${r.mode}\\ndistance: ${r.distance_cm ?? '--'} cm\\npotholes: ${r.pothole_count}` +
      `${r.pothole_in_path ? '  (IN PATH)' : ''}\\naction: ${r.action}\\n` + (r.warning ? 'WARNING: ' + r.warning : '');
  } catch (e) { document.getElementById('s').textContent = 'offline'; }
}, 500);
</script>
"""


def create_app(state: SharedState, stop: threading.Event):
    from flask import Flask, Response, jsonify, request

    app = Flask(__name__)

    @app.before_request
    def _auth():
        if request.method == "OPTIONS" or request.path == "/" or not API_TOKEN:
            return None
        supplied = request.headers.get("X-API-Token") or request.args.get("token") or ""
        if not hmac.compare_digest(supplied, API_TOKEN):
            return jsonify(error="unauthorized"), 401
        return None

    @app.after_request
    def _cors(resp):
        resp.headers["Access-Control-Allow-Origin"] = "*"
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type, X-API-Token"
        resp.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
        return resp

    @app.get("/")
    def index():
        return Response(TEST_PAGE, mimetype="text/html")

    @app.get("/status")
    def status():
        return jsonify(state.status_dict())

    @app.get("/mode")
    def get_mode():
        return jsonify(mode=state.get_mode().value)

    @app.post("/mode")
    def set_mode():
        data = request.get_json(silent=True) or {}
        try:
            mode = Mode(str(data.get("mode", "")).upper())
        except ValueError:
            return jsonify(error="mode must be MANUAL or AUTO"), 400
        state.set_mode(mode)
        return jsonify(ok=True, mode=mode.value)

    @app.post("/drive")
    def drive():
        data = request.get_json(silent=True) or {}
        try:
            cmd = Command(str(data.get("command", "")).upper())
        except ValueError:
            return jsonify(error="command must be FORWARD, BACKWARD, LEFT, RIGHT or STOP"), 400
        if state.get_mode() != Mode.MANUAL:
            return jsonify(error="rover is not in MANUAL mode"), 409
        state.set_manual_command(cmd)
        return jsonify(ok=True, command=cmd.value)

    @app.get("/video")
    def video():
        def mjpeg():
            last_id = -1
            while not stop.is_set():
                jpeg, last_id_new = state.wait_for_frame(last_id, timeout=1.0)
                if jpeg is None or last_id_new == last_id:
                    continue
                last_id = last_id_new
                yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                       + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
                time.sleep(1.0 / STREAM_MAX_FPS)
        return Response(mjpeg(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return app


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PotholEYE rover controller")
    p.add_argument("--real", action="store_true",
                   help="shortcut: opencv camera + YOLO + serial motors + serial distance")
    p.add_argument("--camera", choices=["mock", "opencv"])
    p.add_argument("--detector", choices=["mock", "yolo"])
    p.add_argument("--motors", choices=["mock", "serial", "gpio"])
    p.add_argument("--distance", choices=["mock", "serial", "gpio"])
    p.add_argument("--serial-port", default=SERIAL_PORT)
    p.add_argument("--host", default=SERVER_HOST)
    p.add_argument("--port", type=int, default=SERVER_PORT)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()
    if args.real:
        args.camera = args.camera or "opencv"
        args.detector = args.detector or "yolo"
        args.motors = args.motors or "serial"
        args.distance = args.distance or "serial"
    args.camera = args.camera or CAMERA_BACKEND
    args.detector = args.detector or DETECTOR_BACKEND
    args.motors = args.motors or MOTOR_BACKEND
    args.distance = args.distance or DISTANCE_BACKEND
    return args


def build_hardware(args: argparse.Namespace):
    link: Optional[SerialLink] = None
    if "serial" in (args.motors, args.distance):
        link = SerialLink(args.serial_port, SERIAL_BAUD)

    motors: MotorDriver = {
        "mock": lambda: MockMotors(),
        "serial": lambda: SerialMotors(link),
        "gpio": lambda: GPIOMotors(),
    }[args.motors]()
    sensor: DistanceSensor = {
        "mock": lambda: MockDistance(),
        "serial": lambda: SerialDistance(link),
        "gpio": lambda: GPIODistance(),
    }[args.distance]()
    camera: Camera = OpenCVCamera() if args.camera == "opencv" else MockCamera()
    detector: Detector = YoloDetector() if args.detector == "yolo" else MockDetector()
    return link, motors, sensor, camera, detector


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    log.info("PotholEYE starting | camera=%s detector=%s motors=%s distance=%s",
             args.camera, args.detector, args.motors, args.distance)

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))

    state = SharedState()
    stop = threading.Event()
    link, motors, sensor, camera, detector = build_hardware(args)

    threads = [
        VisionThread(camera, detector, state, stop),
        UltrasonicThread(sensor, state, stop),
        Controller(motors, state, stop),
        StatusThread(state, stop),
    ]
    for t in threads:
        t.start()

    app = create_app(state, stop)
    log.info("App server on http://%s:%d  (mode: %s)", args.host, args.port, state.get_mode().value)
    try:
        app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)
    except KeyboardInterrupt:
        pass
    finally:
        log.info("Shutting down...")
        stop.set()
        for t in threads:
            t.join(timeout=2.0)
        motors.shutdown()
        for closer in (camera.close, sensor.close, link.close if link else (lambda: None)):
            try:
                closer()
            except Exception:
                pass

if __name__ == "__main__":
    main()

Have fun <h1><b>coder</b></h1>
