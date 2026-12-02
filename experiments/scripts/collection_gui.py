#!/usr/bin/env python3
"""
RWR26 Task 2 - data collection GUI.

Replaces the keyboard_runner terminal during recording sessions:
  - status lights for the Franka controller, Rokoko, retargeter, ORCA hand, cameras and logger
  - live previews of the front and wrist cameras
  - buttons for move-to-init, resume/pause teleop, record, stop, save, discard
  - Move to init pauses teleop and the retargeter first, then calls move2init; the initial pose is
    the one the teleop node commands on /<side>/arm/end_effector_pose_cmd
  - Record is blocked unless the arm is at the initial pose (within --init-tol-cm / --init-tol-deg)
    and while the Franka is in reflex or user_stopped mode
  - Franka reflex detection (from a franka_msgs/FrankaState topic): stops the recording,
    pauses teleop and shows a red banner until the robot leaves reflex mode
  - a per-session CSV log (one row per demo)
  - start/stop of the recording or teleop launch file
  - sync to 10 Hz, inspect the last demo, copy the processed data to the GPU instance

It calls the same ROS 2 services as experiments/keyboard_runner.py:
  /franka_teleop/<side>/move2init|pause|resume   (std_srvs/Trigger)
  /<side>/retargeter/set_enabled                 (std_srvs/SetBool)
  /demo_logger/start_recording|stop_recording|save_recording  (std_srvs/Trigger)

Run it from the workspace root, inside the pixi environment:
  cd ~/rwr_humble_ws
  pixi run python src/rwr_system/experiments/scripts/collection_gui.py           # real robot
  pixi run python src/rwr_system/experiments/scripts/collection_gui.py --mock    # no hardware (VM)

The Franka controller on the NUC is still started by hand in its own terminal.
This GUI is not a safety device: keep a person at the emergency stop at all times.
"""

import argparse
import csv
import datetime as dt
import glob
import os
import re
import shutil
import signal
import sys
import threading
import time
from collections import deque

import numpy as np

try:
    import cv2
except ImportError:  # previews then show a message instead of images
    cv2 = None

# --------------------------------------------------------------------------------------
# Command line and environment (must be settled before rclpy is imported/initialised)
# --------------------------------------------------------------------------------------

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="RWR26 Task 2 data collection GUI")
    p.add_argument("--mock", action="store_true",
                   help="simulate robot, cameras and services (for development without hardware)")
    p.add_argument("--ws", default=os.path.expanduser("~/rwr_humble_ws"),
                   help="ROS 2 workspace root (default: ~/rwr_humble_ws)")
    p.add_argument("--storage", default=None,
                   help="storage_base_path for raw recordings (default: <ws>/data/raw)")
    p.add_argument("--remote", default="rwr-instance:~/task_2/data",
                   help="rsync destination for processed data (default: rwr-instance:~/task_2/data)")
    p.add_argument("--side", default="right", help="hand chirality used in topic/service names")
    p.add_argument("--front-topic", default="/oakd_front_view/color")
    p.add_argument("--wrist-topic", default="/oakd_wrist_view/color")
    p.add_argument("--sampling-freq", type=int, default=10, help="sync frequency in Hz")
    p.add_argument("--logger-cfg", default="datacollection_right.yaml",
                   help="logger config file in experiments/cfgs/logger/")
    p.add_argument("--init-pose", type=float, nargs=7, metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
                   default=None,
                   help="fixed initial end-effector pose for the Record check. If not given, the GUI "
                        "uses the pose the teleop node commands after each successful 'Move to init'")
    p.add_argument("--init-tol-cm", type=float, default=2.0,
                   help="max position distance from the initial pose to allow Record (cm)")
    p.add_argument("--init-tol-deg", type=float, default=10.0,
                   help="max orientation difference from the initial pose to allow Record (degrees); "
                        "10 because the Franka controller stops a repeatable ~6-7 deg short of the init "
                        "orientation with the ORCA hand")
    p.add_argument("--run-length", type=float, default=30.0,
                   help="automatic stop after this many seconds of recording (default 30 = 0:30, like an evaluation run; 0 = off)")
    p.add_argument("--mode", choices=["continuous", "discrete"], default="continuous",
                   help="continuous: 1-minute runs from the init pose (auto-stop). discrete: one pick & place "
                        "per recording, each starting where the previous one ended (default continuous)")
    p.add_argument("--temp-warn", type=float, default=60.0,
                   help="hand motor temperature (deg C) from which the motors are listed in orange (default 60)")
    p.add_argument("--temp-crit", type=float, default=68.0,
                   help="hand motor temperature (deg C) from which a red banner is shown and new recordings "
                        "are blocked until it is 3 deg below again (default 68; servos are rated for 70)")
    p.add_argument("--recovery-service", default=None,
                   help="franka_msgs/ErrorRecovery service used by 'Recover from reflex' "
                        "(default /paco/<side>_error_recovery_service_server/error_recovery)")
    p.add_argument("--franka-state-topic", default=None,
                   help="topic with franka_msgs/FrankaState (default: found automatically by type)")
    return p.parse_args(argv)


MOCK_DOMAIN_ID = "42"


def setup_ros_env(mock):
    """Same settings as every terminal in the team notes.

    Mock mode is forced onto its own domain and localhost only: its fake services and its
    fake arm command must never reach the real robot (which uses ROS_DOMAIN_ID=7)."""
    if mock:
        os.environ["ROS_DOMAIN_ID"] = MOCK_DOMAIN_ID
        os.environ["ROS_LOCALHOST_ONLY"] = "1"
    else:
        os.environ.setdefault("ROS_DOMAIN_ID", "7")
        os.environ.setdefault("RMW_IMPLEMENTATION", "rmw_cyclonedds_cpp")


# --------------------------------------------------------------------------------------
# Pure helpers (no ROS / Qt, easy to test)
# --------------------------------------------------------------------------------------

DATASET_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def valid_dataset_name(name):
    return bool(name) and bool(DATASET_RE.match(name))


def image_msg_to_rgb(msg, max_width=360):
    """sensor_msgs/Image -> contiguous RGB uint8 array (downscaled). Raises ValueError."""
    enc = msg.encoding.lower()
    h, w, step = msg.height, msg.width, msg.step
    channels = {"bgr8": 3, "rgb8": 3, "bgra8": 4, "rgba8": 4, "mono8": 1, "8uc1": 1, "8uc3": 3}
    if enc not in channels:
        raise ValueError(f"unsupported encoding '{msg.encoding}'")
    ch = channels[enc]
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    rows = buf[: h * step].reshape(h, step)[:, : w * ch]
    img = rows.reshape(h, w, ch) if ch > 1 else rows.reshape(h, w)
    if ch == 1:
        rgb = np.repeat(img[:, :, None], 3, axis=2)
    elif enc in ("bgr8", "8uc3"):
        rgb = img[:, :, ::-1]
    elif enc == "bgra8":
        rgb = img[:, :, 2::-1]
    elif enc == "rgba8":
        rgb = img[:, :, :3]
    else:
        rgb = img
    return downscale(rgb, max_width)


def compressed_msg_to_rgb(msg, max_width=360):
    """sensor_msgs/CompressedImage -> RGB array."""
    if cv2 is None:
        raise ValueError("OpenCV not available for compressed images")
    bgr = cv2.imdecode(np.frombuffer(bytes(msg.data), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not decode compressed image")
    return downscale(bgr[:, :, ::-1], max_width)


def downscale(rgb, max_width):
    h, w = rgb.shape[:2]
    if w > max_width:
        new_h = max(1, int(round(h * max_width / w)))
        if cv2 is not None:
            rgb = cv2.resize(np.ascontiguousarray(rgb), (max_width, new_h), interpolation=cv2.INTER_AREA)
        else:
            ys = np.linspace(0, h - 1, new_h).astype(int)
            xs = np.linspace(0, w - 1, max_width).astype(int)
            rgb = rgb[ys][:, xs]
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def rate_hz(stamps, now, window=2.0):
    """Message rate over the last `window` seconds."""
    n = sum(1 for t in stamps if now - t <= window)
    return n / window


def health(hz, min_hz):
    if hz <= 0:
        return "down"
    return "ok" if hz >= min_hz else "slow"


def pose_distance(p1, q1, p2, q2):
    """Position distance (m) and rotation angle (deg) between two poses. q = (x, y, z, w)."""
    p1, p2 = np.asarray(p1, float), np.asarray(p2, float)
    q1, q2 = np.asarray(q1, float), np.asarray(q2, float)
    q1 = q1 / (np.linalg.norm(q1) or 1.0)
    q2 = q2 / (np.linalg.norm(q2) or 1.0)
    dot = min(1.0, abs(float(np.dot(q1, q2))))   # |dot| handles q and -q being the same rotation
    return float(np.linalg.norm(p1 - p2)), float(np.degrees(2.0 * np.arccos(dot)))


def pose_from_msg(msg):
    """(position[3], quaternion[4]) from PoseStamped or Pose, else None."""
    pose = getattr(msg, "pose", msg)
    pos, ori = getattr(pose, "position", None), getattr(pose, "orientation", None)
    if pos is None or ori is None:
        return None
    return (np.array([pos.x, pos.y, pos.z]), np.array([ori.x, ori.y, ori.z, ori.w]))


# libfranka robot modes as used in franka_msgs/FrankaState.robot_mode
FRANKA_MODES = {0: "other", 1: "idle", 2: "move", 3: "guiding", 4: "reflex",
                5: "user_stopped", 6: "auto_error_recovery"}


def franka_state_summary(msg):
    """(mode name or None, list of active error names) from a FrankaState-like message."""
    mode = getattr(msg, "robot_mode", None)
    name = FRANKA_MODES.get(int(mode), str(mode)) if mode is not None else None
    errors = []
    for field in ("current_errors", "last_motion_errors"):
        errs = getattr(msg, field, None)
        if errs is None or not hasattr(errs, "get_fields_and_field_types"):
            continue
        for key in errs.get_fields_and_field_types():
            if getattr(errs, key, False) is not True or key in errors:
                continue
            # last_motion_errors stay set after the robot recovered: keep them apart from current ones
            errors.append(key if field == "current_errors" else f"last: {key}")
    return name, [e for e in errors if not (e.startswith("last: ") and e[6:] in errors)]


def split_franka_errors(errors):
    """(current errors, errors of the last motion) from franka_state_summary's list."""
    return ([e for e in errors if not e.startswith("last: ")],
            [e[6:] for e in errors if e.startswith("last: ")])


# Joint order of the /<side>/hand/* arrays (orca config joint_ids = scheme_orcahand_v2.yaml order).
HAND_JOINTS = ["wrist", "thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip",
               "index_abd", "index_mcp", "index_pip", "middle_abd", "middle_mcp", "middle_pip",
               "ring_abd", "ring_mcp", "ring_pip", "pinky_abd", "pinky_mcp", "pinky_pip"]


def motor_temp_status(temps, warn, crit, names=HAND_JOINTS):
    """Hand motor temperatures [deg C] -> (level, max_temp, hot).

    level: 'none' (no valid reading), 'ok', 'warn' (>= warn) or 'hot' (>= crit).
    hot: [(joint name, temp)] for every motor >= warn, hottest first.
    0 / NaN entries are motors that did not answer and are ignored.
    """
    vals = []
    for i, t in enumerate(temps or []):
        try:
            t = float(t)
        except (TypeError, ValueError):
            continue
        if np.isfinite(t) and t > 0:
            vals.append((names[i] if i < len(names) else f"motor {i + 1}", t))
    if not vals:
        return "none", None, []
    mx = max(t for _, t in vals)
    hot = sorted([(n, t) for n, t in vals if t >= warn], key=lambda x: -x[1])
    return ("hot" if mx >= crit else "warn" if mx >= warn else "ok"), mx, hot


def fmt_hot(hot, limit=6):
    """[(name, temp)] -> 'index_mcp 69 °C, thumb_mcp 66 °C'."""
    return ", ".join(f"{n} {t:.0f} °C" for n, t in hot[:limit]) + (" …" if len(hot) > limit else "")


# Modes in which the arm must not be commanded (Move to init and Record are blocked).
FRANKA_BLOCKING = {"reflex": "in reflex mode", "user_stopped": "user-stopped (emergency stop pressed)"}


def franka_mode_level(mode):
    """Status colour for a Franka mode: 'ok' (idle/move), 'down' (reflex/user_stopped), else 'slow'."""
    if mode in ("idle", "move"):
        return "ok"
    if mode in FRANKA_BLOCKING:
        return "down"
    return "slow"


# Copy of the start_target in experiments/run_teleop_rokoko.py (move2init_callback), as
# (position, quaternion x y z w). Only used to warn when the node's command differs from it:
# the GUI's reference is always the pose the teleop node actually commands.
TELEOP_INIT_POSES = {
    "right": (np.array([0.45, 0.0, 0.2]), np.array([1.0, 0.0, 0.0, 0.0])),
    "left": (np.array([0.40, 0.36, 0.2]), np.array([1.0, 0.0, 0.0, 0.0])),
}

# move2init/pause answer success=False with an empty message, so say what that means.
REFUSAL_HINTS = {
    "pause": "the teleop node is not ready: it has not received an arm pose yet "
             "(is the Franka controller running?)",
    "move2init": "the teleop node refuses move2init while teleop is running or before it has "
                 "received an arm pose",
}


def settle_start(now):
    """State for settle_step, created when move2init has answered success."""
    return {"since": now, "cmd": None, "last": None, "still_since": None}


def settle_step(s, now, arm, cmd, tol_m, tol_deg, still_s=1.0, fail_still_s=3.0,
                cmd_timeout=3.0, timeout=30.0, eps_m=0.0005, eps_deg=0.2):
    """Confirms Move to init. Call about every 0.2 s.

    arm: latest measured end-effector pose (pos, quat) or None.
    cmd: first pose the teleop node commanded after move2init was called, or None.
    Returns ("wait", text), ("ok", init pose = cmd) or ("fail", reason). Updates s.
    The reference is always the commanded pose, never wherever the arm stands."""
    if s["cmd"] is None and cmd is not None:
        s["cmd"] = cmd
    if s["cmd"] is None:
        if now - s["since"] > cmd_timeout:
            return "fail", (f"no init pose was commanded on the arm command topic within "
                            f"{cmd_timeout:g} s after move2init")
        return "wait", "waiting for the init command"
    if arm is None:
        if now - s["since"] > timeout:
            return "fail", "no end-effector pose received from the Franka controller"
        return "wait", "no arm pose yet"
    if s["last"] is None:
        s["still_since"] = now
    else:
        dpos, dang = pose_distance(arm[0], arm[1], s["last"][0], s["last"][1])
        if dpos > eps_m or dang > eps_deg:
            s["still_since"] = now
    s["last"] = arm
    still = now - s["still_since"]
    dpos, dang = pose_distance(arm[0], arm[1], s["cmd"][0], s["cmd"][1])
    within = dpos <= tol_m and dang <= tol_deg
    if within and still >= still_s:
        return "ok", s["cmd"]
    if not within and still >= fail_still_s:
        return "fail", (f"the arm stopped {dpos * 100:.1f} cm / {dang:.0f}° from the commanded init "
                        f"pose (allowed {tol_m * 100:g} cm / {tol_deg:g}°). Is the Franka "
                        f"controller running and the robot not stopped?")
    if now - s["since"] > timeout:
        return "fail", f"the arm did not come to rest at the init pose within {timeout:g} s"
    return "wait", f"moving… {dpos * 100:.1f} cm {dang:.0f}°"


def dir_size(path):
    """Total size in bytes of the files directly in `path` (0 if missing)."""
    try:
        return sum(e.stat().st_size for e in os.scandir(path) if e.is_file())
    except OSError:
        return 0


def fmt_time(seconds):
    """Seconds -> 'mm:ss'."""
    t = max(0, int(seconds))
    return f"{t // 60:02d}:{t % 60:02d}"


def list_h5(folder):
    return set(glob.glob(os.path.join(folder, "*.h5")))


def newest_file(paths):
    paths = [p for p in paths if os.path.isfile(p)]
    return max(paths, key=os.path.getmtime) if paths else None


def last_demo_file(raw_dir, processed_dir):
    """The file of the last recorded demo: its synchronized version if it is up to date, else the raw one.

    Raw files are named by timestamp, so the last one by name is the last demo. syncronize_data.py numbers
    its outputs by the sorted position of the raw files ({idx:04d}.h5), and writes them in parallel, so
    the newest output by mtime is not the last demo."""
    raw = sorted(p for p in list_h5(raw_dir) if os.path.isfile(p))
    if not raw:
        return newest_file(list_h5(processed_dir))
    last = raw[-1]
    proc = os.path.join(processed_dir, f"{len(raw) - 1:04d}.h5")
    if (len(list_h5(processed_dir)) == len(raw) and os.path.isfile(proc)
            and os.path.getmtime(proc) >= os.path.getmtime(last)):
        return proc
    return last


MODES = {"continuous": "Continuous (30 s)", "discrete": "Discrete (pick & place)"}


def discrete_numbering(start_at_init, last_chain, last_step):
    """(chain, step) of the next discrete recording.

    A recording that starts at the init pose opens a new chain (sequence) at step 1; one that
    starts where the previous recording ended continues the chain.
    """
    if start_at_init or last_chain <= 0:
        return last_chain + 1, 1
    return last_chain, last_step + 1


def last_chain_step(rows):
    """Highest chain number in the session log rows and the last step recorded in it."""
    chain, step = 0, 0
    for r in rows:
        try:
            c, k = int(r.get("chain") or 0), int(r.get("step") or 0)
        except ValueError:
            continue
        if c > chain or (c == chain and k > step):
            chain, step = c, k
    return chain, step


def mode_tag(row):
    """Short label for the table: 'cont.' or 'P&P 3.2' (chain.step)."""
    if row.get("mode") == "discrete":
        return f"P&P {row.get('chain', '?')}.{row.get('step', '?')}"
    return "cont." if row.get("mode") == "continuous" else ""


class SessionLog:
    """One CSV row per demo, stored next to (not inside) the raw folder so sync ignores it."""

    FIELDS = ["index", "time", "status", "file", "size_mb", "duration_s",
              "dataset", "color", "operator", "note", "mode", "chain", "step", "start"]

    def __init__(self, storage, dataset):
        self.path = os.path.join(storage, f"{dataset}_session_log.csv")
        self.rows = []
        if os.path.isfile(self.path):
            with open(self.path, newline="") as f:
                reader = csv.DictReader(f)
                self.rows = list(reader)
                header = reader.fieldnames or []
            if header != self.FIELDS:
                self._upgrade(header)

    def _upgrade(self, header):
        """Rewrite an older log with the current columns (old rows keep their values).

        A copy of the old file is kept as <log>.bak; the new file replaces it atomically.
        """
        shutil.copy2(self.path, self.path + ".bak")
        tmp = self.path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS, extrasaction="ignore")
            w.writeheader()
            for r in self.rows:
                w.writerow({k: r.get(k, "") or "" for k in self.FIELDS})
        os.replace(tmp, self.path)

    def add(self, **row):
        row = {k: row.get(k, "") for k in self.FIELDS}
        row["index"] = str(len(self.rows) + 1)
        row["time"] = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.rows.append(row)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        new = not os.path.isfile(self.path)
        with open(self.path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            if new:
                w.writeheader()
            w.writerow(row)
        return row

    def counts(self):
        saved = sum(1 for r in self.rows if r["status"] == "saved")
        discarded = sum(1 for r in self.rows if r["status"] == "discarded")
        return saved, discarded


# --------------------------------------------------------------------------------------
# GUI + ROS (imported lazily so the helpers above can be tested without them)
# --------------------------------------------------------------------------------------

def main(argv=None):
    args = parse_args(argv)
    setup_ros_env(args.mock)

    import rclpy
    from rclpy.node import Node
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.callback_groups import ReentrantCallbackGroup
    from rclpy.qos import qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message
    from std_srvs.srv import Trigger, SetBool

    from python_qt_binding.QtCore import Qt, QObject, QTimer, QProcess, Signal
    from python_qt_binding.QtGui import QImage, QPixmap, QKeySequence, QPainter, QColor, QFont, QPen
    from python_qt_binding.QtWidgets import (
        QApplication, QMainWindow, QWidget, QLabel, QLineEdit, QComboBox, QPushButton,
        QHBoxLayout, QVBoxLayout, QGridLayout, QGroupBox, QTableWidget, QTableWidgetItem,
        QPlainTextEdit, QMessageBox, QShortcut, QHeaderView, QSizePolicy, QCheckBox,
    )

    storage = args.storage or os.path.join(args.ws, "data", "raw")
    side = args.side

    SERVICES = {
        "move2init": (f"/franka_teleop/{side}/move2init", Trigger),
        "pause": (f"/franka_teleop/{side}/pause", Trigger),
        "resume": (f"/franka_teleop/{side}/resume", Trigger),
        "retargeter": (f"/{side}/retargeter/set_enabled", SetBool),
        "start_rec": ("/demo_logger/start_recording", Trigger),
        "stop_rec": ("/demo_logger/stop_recording", Trigger),
        "save_rec": ("/demo_logger/save_recording", Trigger),
    }
    try:   # the multipanda controller's error recovery (clears a Franka reflex)
        from franka_msgs.srv import ErrorRecovery
        SERVICES["recover"] = (args.recovery_service
                               or f"/paco/{side}_error_recovery_service_server/error_recovery", ErrorRecovery)
    except Exception:
        ErrorRecovery = None
    # name -> (topic, minimum rate for "ok", is_camera)
    WATCH = {
        "Franka arm": (f"/{side}/arm/end_effector_pose", 10.0, False),
        "Rokoko glove": (f"/ingress/{side}/mano", 10.0, False),
        "Retargeter": (f"/{side}/hand/policy_output", 5.0, False),
        "ORCA hand": (f"/{side}/hand/joint_position_from_motor", 10.0, False),
        "Front cam": (args.front_topic, 5.0, True),
        "Wrist cam": (args.wrist_topic, 5.0, True),
    }
    CRITICAL = ["Franka arm", "ORCA hand", "Front cam", "Wrist cam"]
    # the teleop node publishes the init pose here once when move2init succeeds
    ARM_CMD_TOPIC = f"/{side}/arm/end_effector_pose_cmd"
    TEMP_TOPIC = f"/{side}/hand/motor_temperature"   # published by hand_control_node.py, 1 Hz
    from geometry_msgs.msg import PoseStamped
    from std_msgs.msg import Float32MultiArray

    # ---------------- Qt <-> ROS bridge ----------------
    class Bridge(QObject):
        image = Signal(str, object)          # camera name, RGB array or error string
        status = Signal(object)              # dict
        service_done = Signal(str, bool, str)  # tag, success, message
        franka = Signal(str, object)         # robot mode name, list of active errors

    bridge = Bridge()

    # ---------------- ROS node used by the GUI ----------------
    class GuiNode(Node):
        def __init__(self):
            super().__init__("rwr_collection_gui")
            self.cbg = ReentrantCallbackGroup()
            self.stamps = {k: deque(maxlen=2000) for k in WATCH}
            self.subs = {}
            self.last_img = {k: 0.0 for k in WATCH}
            self.clients_ = {k: self.create_client(t, n, callback_group=self.cbg)
                             for k, (n, t) in SERVICES.items()}
            self.lock = threading.Lock()
            self.arm_pose = None          # (pos, quat) of the latest end-effector pose
            self.franka = (None, [])      # (mode name, active errors)
            self.franka_stamp = 0.0
            self.franka_topic = None
            # first arm command received after mark_cmd() (= the init pose after move2init)
            self.cmd_mark = None
            self.cmd_after_mark = None
            # reliable, so the single message move2init publishes is not dropped
            self.create_subscription(PoseStamped, ARM_CMD_TOPIC, self._on_cmd, 10,
                                     callback_group=self.cbg)
            self.temps = (None, 0.0)      # (latest motor temperatures, receive time)
            self.create_subscription(Float32MultiArray, TEMP_TOPIC, self._on_temps, 10,
                                     callback_group=self.cbg)
            self.create_timer(1.0, self._tick, callback_group=self.cbg)
            self.create_timer(0.1, self._fast_tick, callback_group=self.cbg)

        def get_arm_pose(self):
            with self.lock:
                return self.arm_pose

        def _on_temps(self, msg):
            with self.lock:
                self.temps = (list(msg.data), time.monotonic())

        def mark_cmd(self):
            """Forget earlier arm commands; call right before move2init."""
            with self.lock:
                self.cmd_mark = time.monotonic()
                self.cmd_after_mark = None

        def get_cmd_after_mark(self):
            with self.lock:
                return self.cmd_after_mark

        def _on_cmd(self, msg):
            p = pose_from_msg(msg)
            with self.lock:
                if p is not None and self.cmd_mark is not None and self.cmd_after_mark is None:
                    self.cmd_after_mark = p

        def _fast_tick(self):
            # reflex must be noticed quickly, not only once per second
            with self.lock:
                mode, errors = self.franka
            if mode is not None:
                bridge.franka.emit(mode, list(errors))

        def _subscribe_franka_state(self, topics):
            if self.franka_topic is not None:
                return
            candidates = []
            if args.franka_state_topic:
                if args.franka_state_topic in topics:
                    candidates = [(args.franka_state_topic, topics[args.franka_state_topic][0])]
            else:
                candidates = [(t, ty[0]) for t, ty in topics.items()
                              if ty and ty[0].endswith("/FrankaState")]
            if not candidates:
                return
            topic, type_str = sorted(candidates)[0]
            try:
                msg_cls = get_message(type_str)
            except Exception as e:
                self.get_logger().warn(f"cannot subscribe {topic} ({type_str}): {e}")
                return

            def cb(msg):
                summary = franka_state_summary(msg)
                with self.lock:
                    self.franka = summary
                    self.franka_stamp = time.monotonic()

            self.subs["_franka"] = self.create_subscription(
                msg_cls, topic, cb, qos_profile_sensor_data, callback_group=self.cbg)
            self.franka_topic = topic
            self.get_logger().info(f"Franka state from {topic} ({type_str})")

        def _tick(self):
            try:
                topics = dict(self.get_topic_names_and_types())
            except Exception:
                topics = {}
            self._subscribe_franka_state(topics)
            for name, (topic, _, is_cam) in WATCH.items():
                if name not in self.subs and topic in topics and topics[topic]:
                    type_str = topics[topic][0]
                    try:
                        msg_cls = get_message(type_str)
                    except Exception as e:  # unknown message package
                        self.get_logger().warn(f"cannot subscribe {topic} ({type_str}): {e}")
                        continue
                    self.subs[name] = self.create_subscription(
                        msg_cls, topic, self._make_cb(name, is_cam, type_str),
                        qos_profile_sensor_data, callback_group=self.cbg)
            now = time.monotonic()
            st = {}
            for name, (topic, min_hz, _) in WATCH.items():
                hz = rate_hz(list(self.stamps[name]), now)
                st[name] = (hz, health(hz, min_hz), name in self.subs)
            st["_logger"] = self.clients_["start_rec"].service_is_ready()
            st["_teleop"] = self.clients_["pause"].service_is_ready()
            with self.lock:
                fresh = now - self.franka_stamp < 2.0
                st["_franka"] = (self.franka[0] if fresh else None, list(self.franka[1]), self.franka_topic)
                temps, t_temps = self.temps
                st["_temps"] = temps if temps is not None and now - t_temps < 5.0 else None
            bridge.status.emit(st)

        def _make_cb(self, name, is_cam, type_str):
            compressed = "CompressedImage" in type_str
            is_arm = name == "Franka arm"

            def cb(msg):
                now = time.monotonic()
                self.stamps[name].append(now)
                if is_arm:
                    p = pose_from_msg(msg)
                    if p is not None:
                        with self.lock:
                            self.arm_pose = p
                if not is_cam or now - self.last_img[name] < 0.1:  # preview at ~10 Hz
                    return
                self.last_img[name] = now
                try:
                    rgb = compressed_msg_to_rgb(msg) if compressed else image_msg_to_rgb(msg)
                    bridge.image.emit(name, rgb)
                except Exception as e:
                    bridge.image.emit(name, str(e))
            return cb

        def call(self, key, request, tag):
            client = self.clients_[key]
            if not client.service_is_ready():
                bridge.service_done.emit(tag, False, f"service {SERVICES[key][0]} not available")
                return
            future = client.call_async(request)

            def done(fut):
                try:
                    res = fut.result()
                    ok = getattr(res, "success", True)
                    bridge.service_done.emit(tag, bool(ok), getattr(res, "message", "") or getattr(res, "error", ""))
                except Exception as e:
                    bridge.service_done.emit(tag, False, str(e))
            future.add_done_callback(done)

    # ---------------- Mock robot for development without hardware ----------------
    class MockRobot(Node):
        def __init__(self, raw_dir_fn):
            super().__init__("rwr_mock_robot")
            from sensor_msgs.msg import Image, JointState
            from geometry_msgs.msg import PoseStamped
            from std_msgs.msg import Float32MultiArray
            self.Image, self.JointState = Image, JointState
            self.PoseStamped, self.F32 = PoseStamped, Float32MultiArray
            self.raw_dir_fn = raw_dir_fn
            self.recording = False
            self.t0 = time.monotonic()
            # same init pose as run_teleop_rokoko.py; the arm starts away from it
            self.init_pos, self.quat = TELEOP_INIT_POSES.get(side, TELEOP_INIT_POSES["right"])
            self.pos = self.init_pos + np.array([0.08, -0.05, 0.04])
            self.target = None             # last pose commanded on ARM_CMD_TOPIC
            self.teleop = False
            self.reflex_until = 0.0
            self.user_stopped = False
            try:  # publish a FrankaState if franka_msgs is built in the workspace
                from franka_msgs.msg import FrankaState
                self.FrankaState = FrankaState
            except Exception:
                self.FrankaState = None
            cbg = ReentrantCallbackGroup()
            if self.FrankaState is not None:
                self.pub_state = self.create_publisher(self.FrankaState, "/mock/franka_robot_state", 10)
                self.create_timer(1 / 20, self._state, callback_group=cbg)
            self.pub_front = self.create_publisher(Image, args.front_topic, 5)
            self.pub_wrist = self.create_publisher(Image, args.wrist_topic, 5)
            self.pub_pose = self.create_publisher(PoseStamped, WATCH["Franka arm"][0], 10)
            self.pub_arm_cmd = self.create_publisher(PoseStamped, ARM_CMD_TOPIC, 10)
            self.pub_hand = self.create_publisher(JointState, WATCH["ORCA hand"][0], 10)
            self.pub_cmd = self.create_publisher(JointState, WATCH["Retargeter"][0], 10)
            self.pub_mano = self.create_publisher(Float32MultiArray, WATCH["Rokoko glove"][0], 10)
            self.pub_temp = self.create_publisher(Float32MultiArray, TEMP_TOPIC, 10)
            self.heat = {}                 # joint name -> extra deg C (tests: m.heat = {"index_mcp": 30})
            self.create_timer(1.0, self._temps, callback_group=cbg)
            self.create_timer(1 / 15, self._cams, callback_group=cbg)
            self.create_timer(1 / 50, self._robot, callback_group=cbg)
            for key, (srv_name, srv_type) in SERVICES.items():
                self.create_service(srv_type, srv_name, self._make_srv(key), callback_group=cbg)

        def _frame(self, label, phase):
            h, w = 240, 320
            t = time.monotonic() - self.t0
            img = np.zeros((h, w, 3), np.uint8)
            img[:, :, 0] = np.linspace(40, 120, w, dtype=np.uint8)[None, :]
            img[:, :, 1] = np.linspace(60, 140, h, dtype=np.uint8)[:, None]
            cx = int(w / 2 + 100 * np.sin(t + phase))
            cy = int(h / 2 + 60 * np.cos(1.3 * t + phase))
            if cv2 is not None:
                cv2.circle(img, (cx, cy), 18, (40, 40, 220), -1)
                cv2.putText(img, f"MOCK {label}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                if self.recording:
                    cv2.circle(img, (w - 20, 20), 8, (0, 0, 255), -1)
            else:
                img[max(cy - 15, 0):cy + 15, max(cx - 15, 0):cx + 15] = (40, 40, 220)
            msg = self.Image()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.height, msg.width, msg.encoding, msg.step = h, w, "bgr8", w * 3
            msg.data = img.tobytes()
            return msg

        def _cams(self):
            self.pub_front.publish(self._frame("front_view", 0.0))
            self.pub_wrist.publish(self._frame("wrist_view", 1.5))

        def trigger_reflex(self, seconds=6.0):
            self.reflex_until = time.monotonic() + seconds
            self.get_logger().warn("[mock] simulated Franka reflex")

        def toggle_user_stop(self):
            self.user_stopped = not self.user_stopped
            self.get_logger().warn(f"[mock] user stop {'pressed' if self.user_stopped else 'released'}")

        def _in_reflex(self):
            return time.monotonic() < self.reflex_until

        def _stopped(self):
            return self._in_reflex() or self.user_stopped

        def _state(self):
            if getattr(self, "state_off", False):
                return             # controller silent, like the real one can be after a reflex
            msg = self.FrankaState()
            if hasattr(msg, "robot_mode"):
                if self._in_reflex():
                    msg.robot_mode = 4
                elif self.user_stopped:
                    msg.robot_mode = 5
                else:
                    msg.robot_mode = 2   # a controller is active (like multipanda while running)
            errs = getattr(msg, "current_errors", None)
            if errs is not None and hasattr(errs, "cartesian_reflex"):
                errs.cartesian_reflex = self._in_reflex()
            self.pub_state.publish(msg)

        def _pose_msg(self, pos, stamp):
            pose = self.PoseStamped()
            pose.header.stamp = stamp
            pose.header.frame_id = "world"
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = map(float, pos)
            (pose.pose.orientation.x, pose.pose.orientation.y,
             pose.pose.orientation.z, pose.pose.orientation.w) = map(float, self.quat)
            return pose

        def _temps(self):
            base = 38.0 + 2.0 * np.sin(time.monotonic() / 30.0)
            self.pub_temp.publish(self.F32(data=[float(base + 0.3 * i + self.heat.get(n, 0.0))
                                                 for i, n in enumerate(HAND_JOINTS)]))

        def _robot(self):
            now = self.get_clock().now().to_msg()
            t = time.monotonic() - self.t0
            if self.teleop:   # like the real node: stream commands while running
                wobble = 0.05 * np.array([np.sin(t), np.sin(0.7 * t), 0.3 * np.sin(0.5 * t)])
                self.target = self.init_pos + wobble
                self.pub_arm_cmd.publish(self._pose_msg(self.target, now))
            if self.target is not None and not self._stopped():
                step = self.target - self.pos
                self.pos = self.pos + (0.08 * step if np.linalg.norm(step) > 1e-4 else step)
            self.pub_pose.publish(self._pose_msg(self.pos, now))
            js = self.JointState()
            js.header.stamp = now
            js.position = [0.0] * 17
            self.pub_hand.publish(js)
            self.pub_cmd.publish(js)
            self.pub_mano.publish(self.F32(data=[0.0] * 63))

        def _make_srv(self, key):
            def handler(request, response):
                self.get_logger().info(f"[mock] {key} called")
                if key == "move2init" and self.teleop:
                    # like run_teleop_rokoko.py: refuses while running, with an empty message
                    response.success = False
                    return response
                if key == "start_rec":
                    self.recording = True
                elif key == "stop_rec":
                    self.recording = False
                elif key == "save_rec":
                    time.sleep(1.5)  # pretend HDF5 conversion
                    folder = self.raw_dir_fn()
                    os.makedirs(folder, exist_ok=True)
                    name = dt.datetime.now().strftime("%Y%m%d_%H%M%S") + ".h5"
                    with open(os.path.join(folder, name), "wb") as f:
                        f.write(b"\0" * 2048)  # dummy file, NOT a real recording
                elif key == "move2init":   # publishes the init pose once, like the real node
                    self.target = self.init_pos.copy()
                    self.pub_arm_cmd.publish(self._pose_msg(self.target, self.get_clock().now().to_msg()))
                elif key == "recover":
                    self.reflex_until = 0.0
                    self.state_off = False
                elif key == "resume":
                    self.teleop = True
                elif key == "pause":
                    self.teleop = False
                if hasattr(response, "success"):
                    response.success = True
                if hasattr(response, "message"):    # ErrorRecovery has 'error' instead
                    response.message = f"mock {key} ok"
                return response
            return handler

    # ---------------- Main window ----------------
    class MainWindow(QMainWindow):
        def __init__(self, node):
            super().__init__()
            self.node = node
            self.state = "idle"            # idle | starting | recording | unsaved | saving
            self.teleop_active = False
            self.rec_started = None
            self.rec_duration = 0.0
            self.pending_before = set()
            self.pending_note = ""
            self.pending_since = 0.0
            self.last_size = {}
            self.launch_proc = None
            self.launch_kind = None        # "record" | "teleop" while a GUI-started launch runs
            self.tool_proc = None
            self.tool_after = None
            self.last_status = {}
            self.log = None
            # initial-pose check
            self.init_ref = None           # (pos, quat) the arm must be at before Record
            self.init_source = None        # "configured" | "teleop node"
            if args.init_pose:
                v = args.init_pose
                self.init_ref = (np.array(v[:3]), np.array(v[3:]))
                self.init_source = "configured"
            self.init_chain = None         # Move to init step: "pause" | "retargeter" | "move2init"
            self.settle = None             # confirming the init pose after move2init (settle_step)
            self.last_init_fail = None     # reason the last Move to init was not confirmed
            self.temp_hot = []             # [(joint, temp)] while a motor is >= --temp-crit (Record blocked)
            self.temp_level = "none"
            self._temp_logged = []
            self.settle_text = ""
            self.at_init = (None, 0.0, 0.0)
            # recording mode (continuous / discrete pick & place)
            self.mode = args.mode
            self.capture_end_at = None     # discrete: when to store the end pose as the next start
            self.recover_chain = None      # "pause" | "retargeter" | "recover" while recovering a reflex
            self.franka_state_lost = False  # the Franka state stopped after having been received
            self.franka_state_seen = False
            self.franka_current_errors = []
            self.franka_last_errors = []
            self.rec_meta = {}             # mode/chain/step/start of the current recording
            # Franka reflex / user stop handling
            self.franka_mode = None
            self.in_reflex = False
            self.stop_after_start = False
            self.autostop_warned = False
            self.autostop_done = False
            self.mock_node = None

            self.setWindowTitle("RWR data collection" + ("  [MOCK]" if args.mock else ""))
            self._build_ui()
            self._open_log()
            if self.mode == "discrete":
                self._on_mode_changed()
            self._update_buttons()

            bridge.image.connect(self._on_image)
            bridge.status.connect(self._on_status)
            bridge.service_done.connect(self._on_service_done)
            bridge.franka.connect(self._on_franka)

            self.clock = QTimer(self)
            self.clock.timeout.connect(self._on_clock)
            self.clock.start(200)

            if not args.mock:
                dom = os.environ.get("ROS_DOMAIN_ID")
                rmw = os.environ.get("RMW_IMPLEMENTATION")
                self.msg(f"ROS_DOMAIN_ID={dom}  RMW_IMPLEMENTATION={rmw}")
            else:
                self.msg("MOCK mode: fake robot, cameras and services. Files written are dummies.")

        # ---------- UI ----------
        def _build_ui(self):
            central = QWidget()
            root = QVBoxLayout(central)

            # session row
            top = QHBoxLayout()
            self.ed_dataset = QLineEdit("mock_test" if args.mock else "red_s04")
            self.ed_dataset.setToolTip("dataset_name: raw files go to <storage>/<dataset>/")
            self.ed_dataset.editingFinished.connect(self._open_log)
            self.cb_color = QComboBox()
            self.cb_color.addItems(["red", "blue", "yellow", "mixed"])
            self.ed_operator = QLineEdit()
            self.ed_operator.setPlaceholderText("Operator")
            self.cb_mode = QComboBox()
            for key, label in MODES.items():
                self.cb_mode.addItem(label, key)
            self.cb_mode.setCurrentIndex(list(MODES).index(args.mode))
            self.cb_mode.setToolTip("Continuous: 1-minute runs, each from the init pose.\n"
                                    "Discrete: one pick & place per recording (press Stop after placing);\n"
                                    "the next one starts where the previous one ended. Move to init starts\n"
                                    "a new sequence.")
            self.cb_mode.currentIndexChanged.connect(lambda _i: self._on_mode_changed())
            self.lb_disk = QLabel("disk: ?")
            for wdg, lab in ((self.ed_dataset, "Dataset"), (self.cb_color, "Color"), (self.ed_operator, "Operator"),
                             (self.cb_mode, "Mode")):
                top.addWidget(QLabel(lab))
                top.addWidget(wdg)
            top.addStretch(1)
            top.addWidget(self.lb_disk)
            root.addLayout(top)

            mid = QHBoxLayout()

            # status panel
            box = QGroupBox("System status")
            grid = QGridLayout(box)
            self.st_labels = {}
            self.st_names = {}
            names = list(WATCH) + ["Hand temp", "Logger", "Teleop", "Franka mode", "At init"]
            for i, name in enumerate(names):
                dot = QLabel("●")
                txt = QLabel(name)
                val = QLabel("-")
                val.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
                grid.addWidget(dot, i, 0)
                grid.addWidget(txt, i, 1)
                grid.addWidget(val, i, 2)
                self.st_labels[name] = (dot, val)
                self.st_names[name] = txt
            r = len(names)
            self.bt_launch_rec = QPushButton("Start recording stack")
            self.bt_launch_tel = QPushButton("Start teleop test")
            self.bt_launch_stop = QPushButton("Stop launch")
            self.bt_launch_rec.clicked.connect(lambda: self._start_launch("record"))
            self.bt_launch_tel.clicked.connect(lambda: self._start_launch("teleop"))
            self.bt_launch_stop.clicked.connect(lambda: self._stop_launch())
            grid.addWidget(self.bt_launch_rec, r, 0, 1, 3)
            grid.addWidget(self.bt_launch_tel, r + 1, 0, 1, 3)
            grid.addWidget(self.bt_launch_stop, r + 2, 0, 1, 3)
            self.bt_recover = QPushButton("Recover from reflex")
            self.bt_recover.setStyleSheet("color:#c0392b;font-weight:bold")
            self.bt_recover.setToolTip("Only during a Franka reflex: pauses teleop, turns the retargeter off and "
                                       "calls the controller's error recovery.\nThe arm stays where it is.")
            self.bt_recover.clicked.connect(lambda: self._recover())
            grid.addWidget(self.bt_recover, r + 3, 0, 1, 3)
            box.setFixedWidth(265)
            mid.addWidget(box)

            # cameras + controls
            right = QVBoxLayout()
            self.banner = QLabel("")
            self.banner.setWordWrap(True)
            self.banner.setVisible(False)
            right.addWidget(self.banner)
            if args.mock:  # lets you test the reflex handling without a robot
                sc = QShortcut(QKeySequence("Ctrl+Shift+R"), self)
                sc.activated.connect(lambda: self.mock_node and self.mock_node.trigger_reflex())
                sc2 = QShortcut(QKeySequence("Ctrl+Shift+E"), self)
                sc2.activated.connect(lambda: self.mock_node and self.mock_node.toggle_user_stop())
                self.mock_shortcuts = (sc, sc2)
            cams = QHBoxLayout()
            self.cam_views = {}
            for name in ("Front cam", "Wrist cam"):
                v = QVBoxLayout()
                lab = QLabel(f"{name}: waiting for {WATCH[name][0]}")
                lab.setAlignment(Qt.AlignCenter)
                lab.setMinimumSize(360, 270)
                lab.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
                lab.setStyleSheet("background:#222;color:#bbb;border-radius:6px")
                v.addWidget(lab)
                cams.addLayout(v)
                self.cam_views[name] = lab
            right.addLayout(cams)

            ctl = QHBoxLayout()
            self.bt_init = QPushButton("Move to init [F1]")
            self.bt_resume = QPushButton("Resume teleop [F3]")
            self.bt_pause = QPushButton("Pause teleop [F2]")
            self.bt_record = QPushButton("● Record [F5]")
            self.bt_stop = QPushButton("■ Stop [F6]")
            self.bt_save = QPushButton("✓ Save [F9]")
            self.bt_discard = QPushButton("✗ Discard [F10]")
            self.bt_record.setStyleSheet("color:#c0392b;font-weight:bold")
            self.bt_save.setStyleSheet("color:#1e8449;font-weight:bold")
            for b in (self.bt_init, self.bt_resume, self.bt_pause, self.bt_record,
                      self.bt_stop, self.bt_save, self.bt_discard):
                b.setMinimumHeight(38)
                ctl.addWidget(b)
            self.bt_init.clicked.connect(lambda: self._move_init())
            self.bt_resume.clicked.connect(lambda: self._resume())
            self.bt_pause.clicked.connect(lambda: self._pause())
            self.bt_record.clicked.connect(lambda: self._record())
            self.bt_stop.clicked.connect(lambda: self._stop())
            self.bt_save.clicked.connect(lambda: self._save())
            self.bt_discard.clicked.connect(lambda: self._discard())
            self.shortcuts = []
            for key, fn in (("F1", self._move_init), ("F3", self._resume), ("F2", self._pause), ("F5", self._record),
                            ("F6", self._stop), ("F9", self._save), ("F10", self._discard)):
                sc = QShortcut(QKeySequence(key), self)
                sc.activated.connect(lambda f=fn: f())
                self.shortcuts.append(sc)
            right.addLayout(ctl)

            info = QHBoxLayout()
            self.ed_note = QLineEdit()
            self.ed_note.setPlaceholderText("Note for this run (arena is fixed during the run), "
                                            "for example: arena 3 cm left, 7° cw; cube far left")
            self.lb_state = QLabel("idle")
            self.lb_timer = QLabel("00:00")
            self.lb_timer.setStyleSheet("font-size:20px;font-weight:bold")
            self.lb_count = QLabel("0 saved · 0 discarded")
            info.addWidget(self.ed_note, 1)
            info.addWidget(self.lb_state)
            self.cb_autostop = QCheckBox(f"Auto-stop at {fmt_time(args.run_length)}")
            self.cb_autostop.setChecked(args.run_length > 0)
            self.cb_autostop.setEnabled(args.run_length > 0)
            self.cb_autostop.setToolTip("Stops the recording automatically (beep 10 s before)")
            info.addWidget(self.cb_autostop)
            info.addWidget(self.lb_timer)
            info.addWidget(self.lb_count)
            right.addLayout(info)
            mid.addLayout(right, 1)
            root.addLayout(mid)

            # session log table
            self.table = QTableWidget(0, 8)
            self.table.setHorizontalHeaderLabels(["#", "Time", "Status", "Mode", "File", "MB", "s", "Note"])
            self.table.horizontalHeader().setSectionResizeMode(7, QHeaderView.Stretch)
            self.table.setEditTriggers(QTableWidget.NoEditTriggers)
            self.table.setMaximumHeight(170)
            root.addWidget(self.table)

            # post-session row
            post = QHBoxLayout()
            self.bt_sync = QPushButton(f"Sync to {args.sampling_freq} Hz")
            self.bt_inspect = QPushButton("Inspect last demo")
            self.bt_copy = QPushButton("Copy processed to GPU")
            self.bt_folder = QPushButton("Open folder")
            self.bt_sync.clicked.connect(lambda: self._sync())
            self.bt_inspect.clicked.connect(lambda: self._inspect())
            self.bt_copy.clicked.connect(lambda: self._copy())
            self.bt_folder.clicked.connect(lambda: self._run_tool(["xdg-open", self._raw_dir()], "open folder"))
            for b in (self.bt_sync, self.bt_inspect, self.bt_copy, self.bt_folder):
                post.addWidget(b)
            post.addStretch(1)
            root.addLayout(post)

            self.out = QPlainTextEdit()
            self.out.setReadOnly(True)
            self.out.setMaximumBlockCount(3000)
            self.out.setMaximumHeight(140)
            root.addWidget(self.out)

            self.setCentralWidget(central)
            self.resize(1150, 820)

        # ---------- helpers ----------
        def msg(self, text):
            self.out.appendPlainText(f"[{dt.datetime.now().strftime('%H:%M:%S')}] {text}")

        def _dataset(self):
            return self.ed_dataset.text().strip()

        def _raw_dir(self):
            return os.path.join(storage, self._dataset())

        def _processed_dir(self):
            return self._raw_dir() + f"_processed_{args.sampling_freq}hz_lzf"

        def _on_mode_changed(self):
            self.mode = self.cb_mode.currentData()
            discrete = self.mode == "discrete"
            self.cb_autostop.setChecked(not discrete and args.run_length > 0)
            self.st_names["At init"].setText("At start" if discrete else "At init")
            self.ed_note.setPlaceholderText(
                "Note for this pick & place, for example: cube 2 from far left to red bin" if discrete else
                "Note for this run (arena is fixed during the run), for example: arena 3 cm left, 7° cw; "
                "cube far left")
            if not discrete and self.init_source == "previous end":
                self.init_ref = None      # continuous runs always start from the init pose
                self.init_source = None
            self.capture_end_at = None
            self.msg("Mode: " + ("DISCRETE pick & place: press Move to init to start a sequence; Record -> "
                                 "Resume -> pick & place -> Stop [F6]; the next one starts where this one "
                                 "ended." if discrete else
                                 f"CONTINUOUS: Move to init, then Record; auto-stop at {fmt_time(args.run_length)}."))
            self._update_buttons()

        def _open_log(self):
            name = self._dataset()
            if not valid_dataset_name(name):
                self.msg("Dataset name: use only letters, digits, _ and -")
                return
            self.log = SessionLog(storage, name)
            self.table.setRowCount(0)
            for row in self.log.rows:
                self._add_table_row(row)
            self._update_counts()
            existing = len(list_h5(self._raw_dir()))
            self.msg(f"Dataset '{name}': {existing} .h5 files already in {self._raw_dir()}; "
                     f"log {self.log.path}")

        def _add_table_row(self, row):
            r = self.table.rowCount()
            self.table.insertRow(r)
            for c, key in enumerate(["index", "time", "status", "mode", "file", "size_mb", "duration_s", "note"]):
                text = mode_tag(row) if key == "mode" else str(row.get(key, "") or "")
                self.table.setItem(r, c, QTableWidgetItem(text))
            self.table.scrollToBottom()

        def _update_counts(self):
            s, d = self.log.counts() if self.log else (0, 0)
            self.lb_count.setText(f"{s} saved · {d} discarded")

        def _update_buttons(self):
            st = self.state
            busy = st in ("starting", "recording", "unsaved", "saving")
            blocked = self.in_reflex or self.franka_mode in FRANKA_BLOCKING
            init_busy = self.init_chain is not None
            # also while a stopped recording waits for Save/Discard (e.g. after a reflex): the logger has
            # stopped, so moving the arm does not change the file. Reflex/user stop: clickable, explains why not.
            self.bt_init.setEnabled(st in ("idle", "unsaved") and not init_busy and self.recover_chain is None)
            self.bt_resume.setEnabled(st not in ("saving", "starting") and not self.in_reflex
                                      and not init_busy)
            self.bt_pause.setEnabled(st not in ("saving", "starting"))
            self.bt_record.setEnabled(st == "idle" and not blocked and not init_busy
                                      and self.settle is None)
            self.bt_stop.setEnabled(st == "recording")
            # usable whenever nothing is being recorded: the multipanda controller does not always report
            # robot_mode 'reflex' (it can show 'move' or go silent), so do not rely on detection only
            self.bt_recover.setEnabled("recover" in SERVICES and self.recover_chain is None
                                       and st in ("idle", "unsaved"))
            needed = self.in_reflex or self.franka_state_lost
            self.bt_recover.setStyleSheet("background:#c0392b;color:white;font-weight:bold" if needed
                                          else "color:#c0392b")
            self.bt_save.setEnabled(st == "unsaved")
            self.bt_discard.setEnabled(st == "unsaved")
            launch_running = self.launch_proc is not None
            self.ed_dataset.setEnabled(not busy and not launch_running)
            self.cb_mode.setEnabled(not busy)
            self.bt_launch_rec.setEnabled(not args.mock and not launch_running)
            self.bt_launch_tel.setEnabled(not args.mock and not launch_running)
            self.bt_launch_stop.setEnabled(launch_running and not busy)
            self.bt_launch_stop.setText({"record": "Stop recording stack", "teleop": "Stop teleop test"}
                                        .get(self.launch_kind, "Stop launch"))
            tools_ok = not args.mock and not busy and self.tool_proc is None
            for b in (self.bt_sync, self.bt_inspect, self.bt_copy):
                b.setEnabled(tools_ok)
            self.lb_state.setText({"idle": "ready", "starting": "starting…", "recording": "RECORDING",
                                   "unsaved": "save or discard?", "saving": "saving…"}[st])
            self.lb_state.setStyleSheet("color:#c0392b;font-weight:bold" if st == "recording" else "")
            for lab in self.cam_views.values():
                lab.setStyleSheet("background:#222;color:#bbb;border-radius:6px"
                                  + (";border:5px solid #dc0000" if st == "recording" else ""))

        # ---------- ROS callbacks (in Qt thread via signals) ----------
        def _on_image(self, name, data):
            lab = self.cam_views[name]
            if isinstance(data, str):
                lab.setText(f"{name}: {data}")
                return
            h, w = data.shape[:2]
            qimg = QImage(data.tobytes(), w, h, 3 * w, QImage.Format_RGB888).copy()
            pix = QPixmap.fromImage(qimg).scaled(lab.width(), lab.height(),
                                                 Qt.KeepAspectRatio, Qt.SmoothTransformation)
            if self.state == "recording":
                self._draw_rec_overlay(pix)
            lab.setPixmap(pix)

        def _draw_rec_overlay(self, pix):
            """Red frame + blinking dot + 'RECORDING mm:ss' on a camera image while recording."""
            elapsed = time.monotonic() - self.rec_started if self.rec_started else 0.0
            blink_on = int(time.monotonic() * 2) % 2 == 0          # 1 Hz blink
            p = QPainter(pix)
            p.setRenderHint(QPainter.Antialiasing)
            p.setPen(QPen(QColor(220, 0, 0), 8))
            p.setBrush(Qt.NoBrush)
            p.drawRect(4, 4, pix.width() - 8, pix.height() - 8)
            font = QFont()
            font.setBold(True)
            font.setPixelSize(max(16, pix.height() // 14))
            p.setFont(font)
            text = f"RECORDING {fmt_time(elapsed)}"
            if self.rec_meta.get("mode") == "discrete":
                text = f"RECORDING P&P {self.rec_meta['chain']}.{self.rec_meta['step']}  {fmt_time(elapsed)}"
            th = font.pixelSize()
            tw = p.fontMetrics().horizontalAdvance(text) if hasattr(p.fontMetrics(), "horizontalAdvance") \
                else p.fontMetrics().width(text)
            pad, dot = th // 2, th
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(0, 0, 0, 170))
            p.drawRoundedRect(14, 14, pad * 3 + dot + tw, th + pad * 2, 6, 6)
            if blink_on:
                p.setBrush(QColor(255, 30, 30))
                p.drawEllipse(14 + pad, 14 + pad, dot, dot)
            p.setPen(QColor(255, 255, 255))
            p.drawText(14 + pad * 2 + dot, 14 + pad + th - th // 6, text)
            p.end()

        def _on_status(self, st):
            self.last_status = st
            colors = {"ok": "#27ae60", "slow": "#e67e22", "down": "#c0392b"}
            for name in WATCH:
                hz, h, subscribed = st[name]
                dot, val = self.st_labels[name]
                dot.setStyleSheet(f"color:{colors[h]}")
                val.setText(f"{hz:.0f} Hz" if subscribed else "no topic")
            for name, key in (("Logger", "_logger"), ("Teleop", "_teleop")):
                dot, val = self.st_labels[name]
                ok = st.get(key, False)
                dot.setStyleSheet(f"color:{colors['ok' if ok else 'down']}")
                val.setText("ready" if ok else "not found")
            self._on_temps(st.get("_temps"), colors)
            mode, errors, topic = st.get("_franka", (None, [], None))
            dot, val = self.st_labels["Franka mode"]
            if topic is None:
                dot.setStyleSheet("color:#888")
                val.setText("no state topic")
                val.setToolTip("No franka_msgs/FrankaState topic found: reflex detection is off")
            elif mode is None:
                dot.setStyleSheet(f"color:{colors['down']}")
                val.setText("no data")
                if self.franka_state_seen and not self.franka_state_lost:
                    self.franka_state_lost = True
                    QApplication.beep()
                    self.msg("FRANKA STATE LOST: no robot state for 2 s.")
                    self._show_banner("Franka state lost: the controller may have stopped after a reflex. "
                                      "Press 'Recover from reflex'; if that does not help, restart the "
                                      "controller on the NUC, then Move to init.", "#c0392b")
                    self._update_buttons()
            else:
                self.franka_state_seen = True
                if self.franka_state_lost:
                    self.franka_state_lost = False
                    self.msg(f"Franka state received again (mode: {mode}). Press Move to init.")
                    if self.banner.text().startswith("Franka state lost"):
                        self.banner.setVisible(False)
                    self._update_buttons()
                dot.setStyleSheet(f"color:{colors[franka_mode_level(mode)]}")
                val.setText(mode)
                val.setStyleSheet(f"color:{colors['down']};font-weight:bold"
                                  if mode in FRANKA_BLOCKING else "")
                cur, last = split_franka_errors(errors)
                val.setToolTip(f"{topic}\ncurrent errors: {', '.join(cur) or 'none'}"
                               f"\nlast motion stopped by: {', '.join(last) or '-'}")
            try:
                free = shutil.disk_usage(storage if os.path.isdir(storage) else os.path.expanduser("~")).free / 1e9
                col = "#c0392b" if free < 5 else "#e67e22" if free < 20 else ""
                self.lb_disk.setText(f"{free:.0f} GB free")
                self.lb_disk.setStyleSheet(f"color:{col}" if col else "")
            except OSError:
                pass

        def _on_temps(self, temps, colors):
            level, mx, hot = motor_temp_status(temps, args.temp_warn, args.temp_crit)
            dot, val = self.st_labels["Hand temp"]
            if level == "none":
                dot.setStyleSheet("color:#888")
                val.setText("no data")
                val.setToolTip(f"No temperatures on {TEMP_TOPIC} (hand driver not running or older version)")
            else:
                hottest = motor_temp_status(temps, -1e9, 1e9)[2][0][0]
                dot.setStyleSheet(f"color:{colors[{'ok': 'ok', 'warn': 'slow', 'hot': 'down'}[level]]}")
                val.setText(f"{mx:.0f} °C")
                val.setStyleSheet(f"color:{colors['down']};font-weight:bold" if level == "hot" else "")
                val.setToolTip(f"hottest: {hottest}\n>= {args.temp_warn:g} °C: {fmt_hot(hot, 17) or 'none'}")
            # log when a motor first passes the warning threshold, or the list of hot motors grows
            if level in ("warn", "hot") and (self.temp_level not in ("warn", "hot")
                                            or {n for n, _ in hot} - {n for n, _ in self._temp_logged}):
                self.msg(f"Hand motors >= {args.temp_warn:g} °C: {fmt_hot(hot)}")
                self._temp_logged = hot
            elif level in ("ok", "none"):
                self._temp_logged = []
            self.temp_level = level
            # critical: red banner + new recordings blocked, cleared 3 °C below the limit
            if level == "hot":
                crit = [(n, t) for n, t in hot if t >= args.temp_crit]
                if not self.temp_hot:
                    QApplication.beep()
                    self.msg(f"HAND MOTORS HOT (>= {args.temp_crit:g} °C): {fmt_hot(crit)}. "
                             "New recordings are blocked until they cool down.")
                self.temp_hot = crit
                self._show_banner(f"Hand motors hot: {fmt_hot(crit)} (rated max 70 °C). "
                                  "Pause teleop and let the hand cool down; Record is blocked.", "#c0392b")
                self._update_buttons()
            elif self.temp_hot and (mx is None or mx < args.temp_crit - 3):
                self.temp_hot = []
                self.msg(f"Hand motors cooled down (max {mx:.0f} °C)." if mx is not None
                         else "Hand motor temperatures no longer received.")
                if self.banner.text().startswith("Hand motors hot"):
                    self.banner.setVisible(False)
                self._update_buttons()

        def _on_service_done(self, tag, ok, message):
            self.msg(f"{tag}: {'ok' if ok else 'FAILED'} {message}")
            if tag.startswith("init/") or tag == "move2init":
                self._init_chain_step(tag, ok, message)
                self._update_buttons()
                return
            if tag.startswith("recover"):
                self._recover_step(tag, ok, message)
                self._update_buttons()
                return
            if tag == "start_rec":
                if ok:
                    self.state = "recording"
                    self.rec_started = time.monotonic()
                    self.autostop_warned = False
                    self.autostop_done = False
                    if self.stop_after_start:   # a reflex happened while the logger was starting
                        self.stop_after_start = False
                        self._stop()
                else:
                    self.state = "idle"
            elif tag == "stop_rec":
                self.rec_duration = time.monotonic() - (self.rec_started or time.monotonic())
                self.state = "unsaved" if ok else "recording"
                if ok:  # same as keyboard_runner: pause the teleop after stopping
                    self._pause(quiet=True)
                    if self.rec_meta.get("mode") == "discrete":
                        # the arm holds where the pick & place ended; store that pose as the next
                        # start once it has settled
                        self.init_ref = None
                        self.init_source = None
                        self.capture_end_at = time.monotonic() + 1.5
            elif tag == "save_rec":
                if ok:
                    self.pending_since = time.monotonic()
                    self.last_size = {}
                    self.msg("Waiting for the HDF5 file to be written…")
                else:
                    self.state = "unsaved"
            elif tag in ("resume", "pause") and ok:
                self.teleop_active = tag == "resume"
            self._update_buttons()

        def _on_clock(self):
            if self.state == "recording" and self.rec_started:
                elapsed = time.monotonic() - self.rec_started
                auto = self.cb_autostop.isChecked() and args.run_length > 0
                self.lb_timer.setText(fmt_time(elapsed) + (f" / {fmt_time(args.run_length)}" if auto else ""))
                if auto and not self.autostop_warned and elapsed >= args.run_length - 10:
                    self.autostop_warned = True
                    QApplication.beep()
                    self.msg("10 s left")
                if auto and not self.autostop_done and elapsed >= args.run_length:
                    self.autostop_done = True
                    QApplication.beep()
                    self.msg(f"Run length {fmt_time(args.run_length)} reached: stopping the recording")
                    self._stop()
            if self.state == "saving" and self.pending_since:
                self._check_saved_file()
            self._update_init_check()

        # ---------- initial pose ----------
        def _show_banner(self, text, color):
            if self.in_reflex:   # the reflex banner has priority
                return
            self.banner.setText(text)
            self.banner.setStyleSheet(f"background:{color};color:white;padding:8px;"
                                      "border-radius:6px;font-weight:bold")
            self.banner.setVisible(True)

        def _init_failed(self, reason):
            self.last_init_fail = reason
            self.init_chain = None
            self.settle = None
            QApplication.beep()
            self.msg(f"MOVE TO INIT NOT CONFIRMED: {reason}")
            self._show_banner(f"MOVE TO INIT NOT CONFIRMED: {reason}", "#c0392b")
            self._update_buttons()

        def _init_chain_step(self, tag, ok, message):
            """pause -> retargeter off -> move2init, each only after the previous answered."""
            if self.init_chain is None:
                return   # cancelled meanwhile
            if tag == "init/pause":
                if not ok:
                    self._init_failed(f"pause refused: {message or REFUSAL_HINTS['pause']}")
                    return
                self.teleop_active = False
                self.init_chain = "retargeter"
                self.node.call("retargeter", SetBool.Request(data=False), "init/retargeter off")
            elif tag == "init/retargeter off":
                if not ok:   # the arm can still go home; the hand just keeps its last command
                    self.msg("Warning: could not turn the retargeter off; continuing with move2init.")
                self.init_chain = "move2init"
                self.node.mark_cmd()   # only commands published after this count as the init pose
                self.node.call("move2init", Trigger.Request(), "move2init")
            elif tag == "move2init":
                if not ok:
                    self._init_failed(f"move2init refused: {message or REFUSAL_HINTS['move2init']}")
                    return
                self.init_chain = None
                self.settle = settle_start(time.monotonic())
                self.settle_text = "waiting for the init command"
                self.msg("move2init accepted. Waiting for the arm to stop at the commanded init pose…")
                self._show_banner("Moving to the initial pose…", "#e67e22")

        def _settle_tick(self, pose):
            status, info = settle_step(
                self.settle, time.monotonic(), pose, self.node.get_cmd_after_mark(),
                args.init_tol_cm / 100.0, args.init_tol_deg)
            if status == "wait":
                self.settle_text = info
                return
            self.settle = None
            if status == "fail":
                self._init_failed(info)
                return
            p, q = info
            text = " ".join(f"{v:.3f}" for v in list(p) + list(q))
            exp = TELEOP_INIT_POSES.get(side)
            if exp is not None:
                dpos, dang = pose_distance(p, q, *exp)
                if dpos > 0.005 or dang > 1.0:
                    self.msg(f"Note: the teleop node's init pose differs from the one copied in this GUI "
                             f"({dpos * 100:.1f} cm, {dang:.0f}°). Using the teleop node's pose.")
            if self.init_source == "configured":
                dpos, dang = pose_distance(p, q, *self.init_ref)
                self.msg(f"Arm at the teleop node's init pose ({text}); Record still checks the "
                         f"--init-pose ({dpos * 100:.1f} cm, {dang:.0f}° away from it).")
            else:
                self.init_ref = (np.array(p, float), np.array(q, float))
                self.init_source = "teleop node"
                self.msg(f"Initial pose from the teleop node: {text}")
            self._show_banner("Initial pose from the teleop node confirmed.", "#27ae60")
            QTimer.singleShot(4000, self._hide_init_ok_banner)
            self._update_buttons()

        def _hide_init_ok_banner(self):
            if not self.in_reflex and self.banner.text().startswith("Initial pose from"):
                self.banner.setVisible(False)

        def _update_init_check(self):
            pose = self.node.get_arm_pose()
            if self.settle is not None:
                self._settle_tick(pose)
            if (self.settle is None and self.init_chain is None and self.banner.isVisible()
                    and self.banner.text().startswith("Moving to the initial pose")):
                self.banner.setVisible(False)   # move was cancelled (e.g. Resume) without a result
            if self.capture_end_at is not None and time.monotonic() >= self.capture_end_at:
                self.capture_end_at = None
                if pose is not None and self.mode == "discrete":
                    self.init_ref = (np.array(pose[0], float), np.array(pose[1], float))
                    self.init_source = "previous end"
                    self.msg("Next pick & place starts here: "
                             + " ".join(f"{v:.3f}" for v in list(pose[0]) + list(pose[1])))
            dot, val = self.st_labels["At init"]
            if self.capture_end_at is not None:
                self.at_init = (None, 0.0, 0.0)
                dot.setStyleSheet("color:#e67e22")
                val.setText("storing end pose…")
                return
            if self.init_chain is not None:
                self.at_init = (None, 0.0, 0.0)
                dot.setStyleSheet("color:#e67e22")
                val.setText(f"{self.init_chain}…")
            elif self.settle is not None:
                self.at_init = (None, 0.0, 0.0)
                dot.setStyleSheet("color:#e67e22")
                val.setText(self.settle_text)
            elif self.init_ref is None:
                self.at_init = (None, 0.0, 0.0)
                dot.setStyleSheet("color:#888")
                val.setText("press Move to init")
            elif pose is None:
                self.at_init = (None, 0.0, 0.0)
                dot.setStyleSheet("color:#c0392b")
                val.setText("no arm pose")
            else:
                dpos, dang = pose_distance(pose[0], pose[1], *self.init_ref)
                ok = dpos * 100 <= args.init_tol_cm and dang <= args.init_tol_deg
                self.at_init = (ok, dpos, dang)
                dot.setStyleSheet(f"color:{'#27ae60' if ok else '#c0392b'}")
                val.setText(f"{'yes' if ok else 'no'} {dpos * 100:.1f} cm {dang:.0f}°")
                val.setToolTip("reference: where the last pick & place ended" if self.init_source == "previous end"
                               else "reference: the teleop node's initial pose")

        # ---------- Franka reflex ----------
        def _on_franka(self, mode, errors):
            current, last = split_franka_errors(errors)
            if last and last != self.franka_last_errors:
                self.msg(f"Franka: the last motion was stopped by: {', '.join(last)}")
            self.franka_last_errors, self.franka_current_errors = last, current
            if mode != self.franka_mode:
                was_stopped = self.franka_mode == "user_stopped"
                self.franka_mode = mode
                if mode == "user_stopped":
                    self.msg("Franka is user-stopped (emergency stop pressed): Move to init and Record "
                             "are blocked.")
                    if self.settle is not None or self.init_chain is not None:
                        self._init_failed("the Franka was user-stopped")
                    self._show_banner("Franka user-stopped (emergency stop pressed): Move to init "
                                      "and Record are blocked until it is released.", "#c0392b")
                elif was_stopped:
                    self.msg(f"Franka user stop released (now: {mode}). Press Move to init.")
                    if not self.in_reflex:
                        self.banner.setVisible(False)
                self._update_buttons()
            if mode == "reflex" and not self.in_reflex:
                self.in_reflex = True
                if self.settle is not None or self.init_chain is not None:
                    self.msg("Move to init cancelled by the reflex.")
                    self.init_chain = None
                    self.settle = None
                QApplication.beep()
                when = ""
                if self.state == "recording" and self.rec_started:
                    t = int(time.monotonic() - self.rec_started)
                    when = f" at {t // 60:02d}:{t % 60:02d}"
                    note = self.ed_note.text()
                    self.ed_note.setText(f"REFLEX{when}" + (f"; {note}" if note else ""))
                    self._stop()                     # also pauses the teleop afterwards
                elif self.state == "starting":
                    self.stop_after_start = True
                # always pause teleop, so the arm does not jump to the glove pose after recovery
                self._pause(quiet=True)
                self.msg(f"FRANKA REFLEX{when}. Errors: {', '.join(errors) or 'unknown'}")
                self.banner.setText(
                    f"Franka reflex{when}: the arm stopped. Recording was stopped and teleop paused.\n"
                    f"Errors: {', '.join(errors) or 'unknown'}\n"
                    "Free the hand if it presses on something, press 'Recover from reflex', then Move to init.")
                self.banner.setStyleSheet("background:#c0392b;color:white;padding:8px;"
                                          "border-radius:6px;font-weight:bold")
                self.banner.setVisible(True)
                self._update_buttons()
            elif mode != "reflex" and self.in_reflex:
                self.in_reflex = False
                self.msg(f"Franka left reflex mode (now: {mode}).")
                self.banner.setText("Reflex cleared. Press Move to init before the next run.")
                self.banner.setStyleSheet("background:#e67e22;color:white;padding:8px;border-radius:6px")
                QTimer.singleShot(15000, lambda: self.banner.setVisible(self.in_reflex))
                self._update_buttons()

        def _check_saved_file(self):
            new = list_h5(self._raw_dir()) - self.pending_before
            f = newest_file(new)
            if f:
                size = os.path.getsize(f)
                if self.last_size.get(f) == size and size > 0:  # size stable for one tick
                    self._finish_demo("saved", f)
                    return
                self.last_size[f] = size
            if time.monotonic() - self.pending_since > 180:
                self.msg("No new .h5 after 3 minutes. Check the logger output before recording again.")
                self._finish_demo("saved?", "")

        def _finish_demo(self, status, path):
            size = f"{os.path.getsize(path) / 1e6:.1f}" if path and os.path.isfile(path) else ""
            row = self.log.add(status=status, file=os.path.basename(path) if path else "",
                               size_mb=size, duration_s=f"{self.rec_duration:.0f}",
                               dataset=self._dataset(), color=self.cb_color.currentText(),
                               operator=self.ed_operator.text(), note=self.pending_note,
                               **self.rec_meta)
            self._add_table_row(row)
            self._update_counts()
            self.ed_note.clear()
            self.state = "idle"
            self.pending_since = 0.0
            self.lb_timer.setText("00:00")
            self._update_buttons()

        # ---------- actions ----------
        def _blocked_reason(self):
            if self.in_reflex:
                return "The Franka is in reflex mode. Recover it first."
            if self.franka_mode in FRANKA_BLOCKING:
                return f"The Franka is {FRANKA_BLOCKING[self.franka_mode]}. Release it first."
            return None

        def _recover(self):
            if self.recover_chain is not None or "recover" not in SERVICES or self.state not in ("idle", "unsaved"):
                return
            if self.in_reflex or self.franka_state_lost:
                detected = ""
            else:
                cur = ", ".join(self.franka_current_errors) or "none"
                last = ", ".join(self.franka_last_errors)
                detected = (f"The robot reports mode '{self.franka_mode or 'unknown'}' and current errors: {cur}."
                            + (f"\nThe last motion was stopped by: {last} (an old error; it stays listed "
                               "until the next motion error)." if last else "")
                            + "\nIf the robot shows no current error, recovery is not needed: if the arm does "
                              "not move, check that teleop runs (Teleop row) and press Move to init.\n\n"
                              "Run the error recovery anyway?\n\n")
            r = QMessageBox.question(
                self, "Recover from reflex",
                detected +
                "Teleop is paused and the retargeter turned off, then the Franka error recovery is called.\n"
                "The arm is re-enabled where it stands; it does not follow the glove.\n\n"
                "Is the hand free (not pressing on the table or a cube) and is someone at the "
                "emergency stop?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                return
            self.recover_chain = "pause"
            self.msg("Recovering from the reflex: pausing teleop first…")
            self._update_buttons()
            self.node.call("pause", Trigger.Request(), "recover/pause")
            QTimer.singleShot(15000, self._recover_timeout)

        def _recover_timeout(self):
            if self.recover_chain is None:
                return
            step, self.recover_chain = self.recover_chain, None
            QApplication.beep()
            self.msg(f"ERROR RECOVERY: no answer within 15 s (step: {step}).")
            QMessageBox.warning(self, "Recovery not confirmed",
                                f"No answer within 15 s (step: {step}).\n\n"
                                "Check the controller on the NUC (restart it if needed), then try again.")
            self._update_buttons()

        def _recover_step(self, tag, ok, message):
            """pause -> retargeter off -> error recovery, each after the previous answered."""
            if self.recover_chain is None:
                return
            if tag == "recover/pause":
                # pause can only fail when teleop is not running or not ready; then nothing commands the arm
                if ok:
                    self.teleop_active = False
                else:
                    self.msg(f"Note: pause not confirmed ({message or 'teleop not running'}); continuing.")
                self.recover_chain = "retargeter"
                self.node.call("retargeter", SetBool.Request(data=False), "recover/retargeter off")
            elif tag == "recover/retargeter off":
                self.recover_chain = "recover"
                self.node.call("recover", ErrorRecovery.Request(), "recover")
            elif tag == "recover":
                self.recover_chain = None
                if ok:
                    self.msg("Error recovery done. Press Move to init before the next run.")
                else:
                    QApplication.beep()
                    self.msg(f"ERROR RECOVERY FAILED: {message or 'no details'}")
                    QMessageBox.warning(
                        self, "Recovery failed",
                        f"The Franka error recovery failed:\n{message or 'no details'}\n\n"
                        "Check that nothing presses on the hand and try again. If it keeps failing, "
                        "restart the controller on the NUC.")

        def _move_init(self):
            if self.state not in ("idle", "unsaved") or self.init_chain is not None or self.recover_chain is not None:
                return
            why = self._blocked_reason()
            if why:
                QMessageBox.warning(self, "Move to init", why)
                return
            r = QMessageBox.question(
                self, "Move to init",
                "Teleop will be paused and the retargeter turned off, then the arm moves to the "
                "teleop node's initial pose.\n\n"
                "Is the path clear and is someone at the emergency stop?",
                QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                return
            if self.init_source != "configured" or self.mode == "discrete":
                self.init_ref = None      # never keep a reference from an earlier move
                self.init_source = None
            self.settle = None
            self.last_init_fail = None
            self.capture_end_at = None
            if not self.in_reflex:
                self.banner.setVisible(False)
            self.init_chain = "pause"
            self._update_buttons()
            self.node.call("pause", Trigger.Request(), "init/pause")

        def _resume(self):
            if self.state in ("saving", "starting") or self.init_chain is not None:
                return
            if self.settle is not None:
                self.settle = None
                self.msg("Move to init cancelled: teleop resumed before the arm reached the init pose.")
                self._update_buttons()
            self.node.call("resume", Trigger.Request(), "resume")
            self.node.call("retargeter", SetBool.Request(data=True), "retargeter on")

        def _pause(self, quiet=False):
            if self.state in ("saving", "starting") and not quiet:
                return
            self.node.call("pause", Trigger.Request(), "pause")
            self.node.call("retargeter", SetBool.Request(data=False), "retargeter off")

        def _record(self):
            if self.state != "idle" or not self.log:
                return
            why = self._blocked_reason()
            if why:
                QMessageBox.warning(self, "Franka stopped", why)
                return
            if self.temp_hot:
                QMessageBox.warning(self, "Hand motors hot",
                                    f"Hand motors at or above {args.temp_crit:g} °C: {fmt_hot(self.temp_hot)}.\n\n"
                                    "Pause teleop and let the hand cool down. Record is possible again "
                                    f"below {args.temp_crit - 3:g} °C.")
                return
            at, dpos, dang = self.at_init
            from_prev = self.mode == "discrete" and self.init_source == "previous end"
            if at is not True:
                if self.capture_end_at is not None:
                    why = "Waiting for the arm to stop after the last pick & place (about 1.5 s)."
                elif from_prev and at is False:
                    why = (f"The arm moved {dpos * 100:.1f} cm / {dang:.0f}° since the last pick & place ended "
                           f"(allowed: {args.init_tol_cm:g} cm, {args.init_tol_deg:g}°).\n\n"
                           "In discrete mode the next pick & place starts exactly where the previous one "
                           "stopped. Press Move to init to start a new sequence.")
                elif self.init_chain is not None or self.settle is not None:
                    why = "The arm is still moving to the initial pose. Wait until it stops."
                elif self.init_ref is None and self.last_init_fail:
                    why = (f"The last Move to init was not confirmed:\n{self.last_init_fail}\n\n"
                           "Fix the cause and press Move to init again.")
                elif self.init_ref is None:
                    why = "The initial pose is not known yet. Press Move to init first."
                elif at is None:
                    why = "No end-effector pose is received from the Franka controller."
                else:
                    why = (f"The arm is {dpos * 100:.1f} cm and {dang:.0f}° away from the initial pose "
                           f"(allowed: {args.init_tol_cm:g} cm, {args.init_tol_deg:g}°).\n"
                           "Press Move to init, then Record.")
                QMessageBox.warning(self, "Not at the initial pose", why)
                return
            st = self.last_status
            bad = [n for n in CRITICAL if st.get(n, (0, "down", False))[1] != "ok"]
            if not st.get("_logger", False):
                bad.append("Logger")
            if bad and not args.mock:
                r = QMessageBox.question(self, "Not everything is OK",
                                         "Not OK: " + ", ".join(bad) + "\n\nRecord anyway?",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if r != QMessageBox.Yes:
                    return
            if not self.teleop_active:
                self.msg("Note: teleop was not resumed from this GUI (press Resume first if needed).")
            if self.mode == "discrete":
                chain, step = discrete_numbering(not from_prev, *last_chain_step(self.log.rows))
                self.rec_meta = {"mode": "discrete", "chain": str(chain), "step": str(step),
                                 "start": "previous end" if from_prev else "init"}
                self.msg(f"Pick & place {chain}.{step} (start: {self.rec_meta['start']}). "
                         "Press Stop [F6] after placing.")
            else:
                self.rec_meta = {"mode": "continuous", "chain": "", "step": "", "start": "init"}
            self.state = "starting"  # blocks double clicks until the service answers
            self._update_buttons()
            self.node.call("start_rec", Trigger.Request(), "start_rec")

        def _stop(self):
            if self.state != "recording":
                return
            self.node.call("stop_rec", Trigger.Request(), "stop_rec")

        def _save(self):
            if self.state != "unsaved":
                return
            self.pending_before = list_h5(self._raw_dir())
            self.pending_note = self.ed_note.text()
            self.state = "saving"
            self._update_buttons()
            self.node.call("save_rec", Trigger.Request(), "save_rec")

        def _discard(self):
            # keyboard_runner discards by simply not calling save_recording. The logger keeps the
            # rosbag in <dataset>/rosbag2 until the next start_recording deletes it.
            if self.state != "unsaved":
                return
            self.pending_note = self.ed_note.text()
            self._finish_demo("discarded", "")
            bag = os.path.join(self._raw_dir(), "rosbag2")
            size = dir_size(bag)
            if size:
                self.msg(f"Discarded. The rosbag ({size / 1e9:.1f} GB) stays in {bag} until the next "
                         f"Record deletes it.")

        # ---------- launch files ----------
        def _start_launch(self, which):
            name = self._dataset()
            if which == "record":
                if not valid_dataset_name(name):
                    QMessageBox.warning(self, "Dataset name", "Use only letters, digits, _ and -")
                    return
                cmd = ["launch", "experiments", "record_demonstration.launch.py",
                       f"storage_base_path:={storage}", f"dataset_name:={name}",
                       "enable_keyboard_runner:=false"]
            else:
                cmd = ["launch", "experiments", "teleop_rokoko.launch.py", "enable_keyboard_runner:=false"]
            r = QMessageBox.question(self, "Start launch",
                                     "The ORCA hand can move during initialization.\n"
                                     "Keep clear of the hand and keep the emergency stop ready.\n\n"
                                     "ros2 " + " ".join(cmd),
                                     QMessageBox.Ok | QMessageBox.Cancel, QMessageBox.Cancel)
            if r != QMessageBox.Ok:
                return
            proc = QProcess(self)
            proc.setProcessChannelMode(QProcess.MergedChannels)
            proc.setWorkingDirectory(args.ws)
            proc.readyReadStandardOutput.connect(
                lambda: self._pipe(proc, "launch"))
            proc.finished.connect(self._launch_finished)
            proc.start("ros2", cmd)
            self.launch_proc = proc
            self.launch_kind = which
            self.msg("started: ros2 " + " ".join(cmd))
            self._update_buttons()

        def _stop_launch(self):
            if self.launch_proc is None:
                return
            pid = self.launch_proc.processId()
            if pid:
                os.kill(int(pid), signal.SIGINT)  # like Ctrl+C in a terminal
            self.msg("stopping launch (SIGINT)…")

        def _launch_finished(self, *_):
            self.msg("launch exited")
            self.launch_proc = None
            self.launch_kind = None
            self._update_buttons()

        def _pipe(self, proc, prefix):
            data = bytes(proc.readAllStandardOutput()).decode(errors="replace")
            for line in data.rstrip().splitlines():
                self.out.appendPlainText(f"{prefix}> {line}")

        # ---------- post-session tools ----------
        def _run_tool(self, cmd, label, after=None):
            if self.tool_proc is not None:
                self.msg("another tool is still running")
                return
            proc = QProcess(self)
            proc.setProcessChannelMode(QProcess.MergedChannels)
            proc.setWorkingDirectory(args.ws)
            proc.readyReadStandardOutput.connect(lambda: self._pipe(proc, label))
            proc.finished.connect(lambda code, _s: self._tool_finished(label, code))
            self.tool_after = after
            self.tool_proc = proc
            self.msg(f"{label}: {' '.join(cmd)}")
            proc.start(cmd[0], cmd[1:])
            self._update_buttons()

        def _tool_finished(self, label, code):
            self.msg(f"{label}: finished with exit code {code}")
            after, self.tool_after, self.tool_proc = self.tool_after, None, None
            if after and code == 0:
                after()
            self._update_buttons()

        def _sync(self):
            try:
                from ament_index_python.packages import get_package_share_directory
                cfg = os.path.join(get_package_share_directory("experiments"),
                                   "cfgs", "logger", args.logger_cfg)
            except Exception as e:
                self.msg(f"cannot find the experiments package: {e}")
                return
            if not list_h5(self._raw_dir()):
                self.msg(f"no .h5 files in {self._raw_dir()}")
                return
            self._run_tool(["ros2", "run", "logger", "syncronize_data.py", self._raw_dir(),
                            "--sampling_freq", str(args.sampling_freq), "--compress",
                            "--cfg_file", cfg], "sync")

        def _inspect(self):
            f = last_demo_file(self._raw_dir(), self._processed_dir())
            if not f:
                self.msg("no .h5 file to inspect")
                return
            self.msg(f"Inspecting {f}")
            script = os.path.join(args.ws, "src", "rwr_system", "experiments", "scripts",
                                  "inspect_demonstration.py")
            out = os.path.join(args.ws, "work", f"preview_{self._dataset()}")
            video = os.path.join(out, "preview.mp4")
            self._run_tool([sys.executable, script, f, "--output", out], "inspect",
                           after=lambda: QProcess.startDetached("xdg-open", [video]))

        def _copy(self):
            src = self._processed_dir()
            if not os.path.isdir(src):
                self.msg(f"{src} does not exist yet. Run Sync first.")
                return
            dest = f"{args.remote.rstrip('/')}/{self._dataset()}/"
            # BatchMode: fail instead of hanging on a password prompt (set up ssh-copy-id first)
            self._run_tool(["rsync", "-avP", "-e", "ssh -o BatchMode=yes", src + "/", dest], "copy")

        # ---------- closing ----------
        def closeEvent(self, event):
            if self.state in ("starting", "recording", "unsaved", "saving"):
                r = QMessageBox.question(self, "Quit", "A demo is not finished. Quit anyway?",
                                         QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
                if r != QMessageBox.Yes:
                    event.ignore()
                    return
            if self.launch_proc is not None:
                self._stop_launch()
                self.launch_proc.waitForFinished(8000)
            event.accept()

    # ---------------- start everything ----------------
    rclpy.init()
    node = GuiNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)

    app = QApplication(sys.argv)
    win = MainWindow(node)
    if args.mock:
        mock = MockRobot(win._raw_dir)
        executor.add_node(mock)
        win.mock_node = mock
        win.msg(f"Mock (ROS_DOMAIN_ID={MOCK_DOMAIN_ID}, localhost only): Ctrl+Shift+R simulates a "
                "Franka reflex, Ctrl+Shift+E toggles the user stop"
                + ("" if mock.FrankaState else " (needs franka_msgs, not found: reflex test off)"))

    spin = threading.Thread(target=executor.spin, daemon=True)
    spin.start()
    signal.signal(signal.SIGINT, lambda *_: app.quit())  # Ctrl+C in the terminal closes the GUI
    keepalive = QTimer()
    keepalive.timeout.connect(lambda: None)  # lets Python handle Ctrl+C while Qt runs
    keepalive.start(250)

    win.show()
    code = app.exec_()
    executor.shutdown()
    rclpy.try_shutdown()
    sys.exit(code)


if __name__ == "__main__":
    main()
