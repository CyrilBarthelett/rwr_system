#!/usr/bin/env python3
"""Tests for the pure helpers of collection_gui.py (no ROS, no Qt, no hardware).

Run from the workspace root:
  pixi run python -I src/rwr_system/experiments/scripts/test_collection_gui.py
"""
import os
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import collection_gui as cg  # noqa: E402

INIT = cg.TELEOP_INIT_POSES["right"]
TOL_M, TOL_DEG = 0.02, 5.0


def pose(x, y, z, q=INIT[1]):
    return np.array([x, y, z], float), np.array(q, float)


def run(s, samples, cmd, t0=0.0, dt=0.2):
    """Feed arm poses every dt seconds; return the first non-wait result (or the last wait)."""
    t = t0
    result = None
    for arm in samples:
        result = cg.settle_step(s, t, arm, cmd, TOL_M, TOL_DEG)
        if result[0] != "wait":
            return result, t
        t += dt
    return result, t


class SettleStep(unittest.TestCase):
    def test_reference_is_commanded_pose_not_arm_pose(self):
        cmd = INIT
        arm = pose(0.455, 0.005, 0.2)            # 7 mm off, within tolerance
        s = cg.settle_start(0.0)
        (status, value), _ = run(s, [arm] * 10, cmd)
        self.assertEqual(status, "ok")
        np.testing.assert_allclose(value[0], cmd[0])  # the command, not where the arm stands

    def test_needs_about_one_second_of_stillness(self):
        s = cg.settle_start(0.0)
        (status, _), t = run(s, [INIT] * 20, INIT)
        self.assertEqual(status, "ok")
        self.assertGreaterEqual(t, 1.0)
        self.assertLess(t, 1.5)

    def test_moving_arm_is_not_accepted(self):
        s = cg.settle_start(0.0)
        samples = [pose(0.45 + 0.002 * i, 0.0, 0.2) for i in range(10)]   # 1 cm/s drift
        (status, _), _ = run(s, samples, INIT)
        self.assertEqual(status, "wait")

    def test_arm_stopped_away_from_init_fails(self):
        # the old bug: arm did not move (y = 0.13), GUI "learned" that as init
        s = cg.settle_start(0.0)
        (status, reason), t = run(s, [pose(0.45, 0.13, 0.2)] * 30, INIT)
        self.assertEqual(status, "fail")
        self.assertIn("13.0 cm", reason)
        self.assertGreaterEqual(t, 3.0)          # waits for controller lag before failing

    def test_slow_start_then_arrives(self):
        far = pose(0.45, 0.13, 0.2)
        samples = [far] * 8 + [pose(0.45, 0.13 * (1 - k / 5), 0.2) for k in range(1, 6)] + [INIT] * 8
        s = cg.settle_start(0.0)
        (status, _), _ = run(s, samples, INIT)
        self.assertEqual(status, "ok")

    def test_no_command_fails(self):
        s = cg.settle_start(0.0)
        (status, reason), t = run(s, [INIT] * 30, None)
        self.assertEqual(status, "fail")
        self.assertIn("no init pose was commanded", reason)
        self.assertLessEqual(t, 3.5)

    def test_command_arriving_late_is_used(self):
        s = cg.settle_start(0.0)
        self.assertEqual(cg.settle_step(s, 0.0, INIT, None, TOL_M, TOL_DEG)[0], "wait")
        (status, _), _ = run(s, [INIT] * 10, INIT, t0=0.2)
        self.assertEqual(status, "ok")

    def test_command_is_kept_once_received(self):
        s = cg.settle_start(0.0)
        cg.settle_step(s, 0.0, INIT, INIT, TOL_M, TOL_DEG)
        other = pose(0.3, 0.3, 0.3)
        (status, value), _ = run(s, [INIT] * 10, other, t0=0.2)  # later commands ignored
        self.assertEqual(status, "ok")
        np.testing.assert_allclose(value[0], INIT[0])

    def test_rotation_out_of_tolerance_fails(self):
        q = [np.cos(np.radians(5)), 0.0, np.sin(np.radians(5)), 0.0]   # 10° about y from (1,0,0,0)
        s = cg.settle_start(0.0)
        (status, reason), _ = run(s, [pose(0.45, 0.0, 0.2, q)] * 30, INIT)
        self.assertEqual(status, "fail")
        self.assertIn("10°", reason)

    def test_no_arm_pose_times_out(self):
        s = cg.settle_start(0.0)
        self.assertEqual(cg.settle_step(s, 5.0, None, INIT, TOL_M, TOL_DEG)[0], "wait")
        self.assertEqual(cg.settle_step(s, 31.0, None, INIT, TOL_M, TOL_DEG)[0], "fail")


class InitPose(unittest.TestCase):
    def test_matches_teleop_node(self):
        # run_teleop_rokoko.py: [0.45, 0, 0.2], complete_rotation_matrix(x=[1,0,0], z=[0,0,-1])
        p, q = INIT
        np.testing.assert_allclose(p, [0.45, 0.0, 0.2])
        x, y, z, w = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        np.testing.assert_allclose(R[:, 0], [1, 0, 0], atol=1e-12)
        np.testing.assert_allclose(R[:, 2], [0, 0, -1], atol=1e-12)


class FrankaMode(unittest.TestCase):
    def test_levels(self):
        self.assertEqual(cg.franka_mode_level("idle"), "ok")
        self.assertEqual(cg.franka_mode_level("move"), "ok")
        self.assertEqual(cg.franka_mode_level("user_stopped"), "down")
        self.assertEqual(cg.franka_mode_level("reflex"), "down")
        for m in ("guiding", "auto_error_recovery", "other", "7"):
            self.assertEqual(cg.franka_mode_level(m), "slow")

    def test_blocking(self):
        self.assertIn("user_stopped", cg.FRANKA_BLOCKING)
        self.assertIn("reflex", cg.FRANKA_BLOCKING)
        self.assertNotIn("move", cg.FRANKA_BLOCKING)

    def test_summary(self):
        errs = types.SimpleNamespace(cartesian_reflex=True, joint_reflex=False,
                                     get_fields_and_field_types=lambda: {"cartesian_reflex": "bool",
                                                                         "joint_reflex": "bool"})
        msg = types.SimpleNamespace(robot_mode=5, current_errors=errs)
        self.assertEqual(cg.franka_state_summary(msg), ("user_stopped", ["cartesian_reflex"]))


class Misc(unittest.TestCase):
    def test_pose_distance(self):
        d, a = cg.pose_distance([0, 0, 0], [0, 0, 0, 1], [0.03, 0.04, 0], [0, 0, 0, -1])
        self.assertAlmostEqual(d, 0.05)
        self.assertAlmostEqual(a, 0.0)   # q and -q are the same rotation

    def test_mock_env_is_isolated(self):
        saved = {k: os.environ.get(k) for k in ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY")}
        try:
            os.environ["ROS_DOMAIN_ID"] = "7"     # as in the robot terminals
            cg.setup_ros_env(mock=True)
            self.assertNotEqual(os.environ["ROS_DOMAIN_ID"], "7")
            self.assertEqual(os.environ["ROS_LOCALHOST_ONLY"], "1")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_dir_size_and_fmt(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "a"), "wb") as f:
                f.write(b"x" * 100)
            self.assertEqual(cg.dir_size(d), 100)
        self.assertEqual(cg.dir_size("/nonexistent/path"), 0)
        self.assertEqual(cg.fmt_time(185), "03:05")


if __name__ == "__main__":
    unittest.main(verbosity=1)
