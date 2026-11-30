#!/usr/bin/env python3
"""Print the retargeted thumb TM angles (thumb_cmc, thumb_abd) live, in degrees. Read-only: only subscribes.

Usage (in pixi, ROS_DOMAIN_ID=7, while the retargeter helper or teleop is running):
    python src/rwr_system/experiments/scripts/watch_thumb_angles.py [--side right] [--motor]
--motor also prints the measured motor positions from the hand driver.
Hold the pose you want, read the values, Ctrl+C to quit.
"""
import argparse
import math

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Float32MultiArray

# order of /<side>/hand/policy_output = gc_limits order in scheme_orcahand_v2.yaml
NAMES = ["wrist", "thumb_cmc", "thumb_abd", "thumb_mcp", "thumb_dip"]


class Watch(Node):
    def __init__(self, side, motor):
        super().__init__("watch_thumb_angles")
        self.cmd = self.meas = None
        self.create_subscription(Float32MultiArray, f"/{side}/hand/policy_output", self.on_cmd, 5)
        if motor:
            self.create_subscription(Float32MultiArray, f"/{side}/hand/joint_position_from_motor", self.on_meas, 5)
        self.create_timer(0.25, self.show)

    def on_cmd(self, msg):
        self.cmd = list(msg.data)

    def on_meas(self, msg):
        self.meas = list(msg.data)

    def show(self):
        if self.cmd is None:
            print("waiting for policy_output ...", end="\r", flush=True)
            return
        line = "  ".join(f"{n}={math.degrees(v):6.1f}" for n, v in zip(NAMES, self.cmd))
        if self.meas is not None:
            # hand_control_node publishes radians, assumed same joint order as policy_output
            line += "   | motor cmc/abd: " + "  ".join(f"{math.degrees(v):6.1f}" for v in self.meas[1:3])
        print(line + "   ", end="\r", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="right")
    ap.add_argument("--motor", action="store_true")
    a = ap.parse_args()
    rclpy.init()
    node = Watch(a.side, a.motor)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        print()
        try:
            node.destroy_node()
            rclpy.try_shutdown()
        except (KeyboardInterrupt, Exception):
            pass


if __name__ == "__main__":
    main()
