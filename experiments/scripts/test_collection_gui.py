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

    def test_last_motion_errors_kept_apart(self):
        def flags(**kw):
            return types.SimpleNamespace(**kw, get_fields_and_field_types=lambda: {k: "bool" for k in kw})
        msg = types.SimpleNamespace(robot_mode=2, current_errors=flags(cartesian_reflex=False),
                                    last_motion_errors=flags(self_collision_avoidance_violation=True))
        mode, errors = cg.franka_state_summary(msg)
        self.assertEqual((mode, errors), ("move", ["last: self_collision_avoidance_violation"]))
        self.assertEqual(cg.split_franka_errors(errors), ([], ["self_collision_avoidance_violation"]))
        both = types.SimpleNamespace(robot_mode=4, current_errors=flags(cartesian_reflex=True),
                                     last_motion_errors=flags(cartesian_reflex=True))
        self.assertEqual(cg.franka_state_summary(both)[1], ["cartesian_reflex"])   # not listed twice


class MotorTemps(unittest.TestCase):
    def test_levels_and_hot_list(self):
        t = [40.0] * 17
        self.assertEqual(cg.motor_temp_status(t, 60, 68)[:2], ("ok", 40.0))
        t[6], t[3] = 62.0, 61.0                      # index_mcp, thumb_mcp
        level, mx, hot = cg.motor_temp_status(t, 60, 68)
        self.assertEqual((level, mx), ("warn", 62.0))
        self.assertEqual(hot, [("index_mcp", 62.0), ("thumb_mcp", 61.0)])   # hottest first
        t[6] = 69.0
        self.assertEqual(cg.motor_temp_status(t, 60, 68)[0], "hot")
        self.assertEqual(cg.fmt_hot([("index_mcp", 69.2)]), "index_mcp 69 °C")

    def test_unread_motors_are_ignored(self):
        t = [0.0] * 17
        self.assertEqual(cg.motor_temp_status(t, 60, 68), ("none", None, []))
        self.assertEqual(cg.motor_temp_status(None, 60, 68), ("none", None, []))
        t[1] = float("nan"); t[2] = 45.0
        self.assertEqual(cg.motor_temp_status(t, 60, 68)[:2], ("ok", 45.0))

    def test_joint_names_match_scheme_order(self):
        import yaml
        scheme = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "viz",
                              "models", "orcahand_v2", "scheme_orcahand_v2.yaml")
        names = list(yaml.safe_load(open(scheme))["gc_tendons"])
        self.assertEqual(names, cg.HAND_JOINTS)


class RecordingModes(unittest.TestCase):
    def test_discrete_numbering(self):
        self.assertEqual(cg.discrete_numbering(True, 0, 0), (1, 1))     # first ever, from init
        self.assertEqual(cg.discrete_numbering(False, 1, 1), (1, 2))    # continues the chain
        self.assertEqual(cg.discrete_numbering(False, 1, 4), (1, 5))
        self.assertEqual(cg.discrete_numbering(True, 1, 5), (2, 1))     # Move to init -> new chain
        self.assertEqual(cg.discrete_numbering(False, 0, 0), (1, 1))    # no chain yet

    def test_last_chain_step_and_tag(self):
        rows = [{"mode": "continuous", "chain": "", "step": ""},
                {"mode": "discrete", "chain": "1", "step": "1"},
                {"mode": "discrete", "chain": "1", "step": "2"},
                {"mode": "discrete", "chain": "2", "step": "1"},
                {"index": "7"}]                                   # old row without the columns
        self.assertEqual(cg.last_chain_step(rows), (2, 1))
        self.assertEqual(cg.mode_tag(rows[2]), "P&P 1.2")
        self.assertEqual(cg.mode_tag(rows[0]), "cont.")
        self.assertEqual(cg.mode_tag(rows[4]), "")

    def test_old_session_log_is_upgraded_with_backup(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "x_session_log.csv")
            with open(path, "w") as f:
                f.write("index,time,status,file,size_mb,duration_s,dataset,color,operator,note\n"
                        "1,2026-11-30 23:07:21,saved,a.h5,5624.5,60,x,red,,test\n")
            log = cg.SessionLog(d, "x")
            self.assertTrue(os.path.isfile(path + ".bak"))
            self.assertEqual(log.rows[0]["file"], "a.h5")
            log.add(status="saved", file="b.h5", mode="discrete", chain="1", step="1", start="init")
            rows = cg.SessionLog(d, "x").rows                      # re-read: consistent header
            self.assertEqual([r["file"] for r in rows], ["a.h5", "b.h5"])
            self.assertEqual((rows[0]["note"], rows[0]["mode"]), ("test", ""))
            self.assertEqual((rows[1]["mode"], rows[1]["step"]), ("discrete", "1"))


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


class LastDemo(unittest.TestCase):
    def _touch(self, path, mtime):
        open(path, "w").close()
        os.utime(path, (mtime, mtime))

    def test_picks_last_raw_by_name_and_its_processed_file(self):
        with tempfile.TemporaryDirectory() as d:
            raw, proc = os.path.join(d, "raw"), os.path.join(d, "raw_processed_10hz_lzf")
            os.makedirs(raw), os.makedirs(proc)
            for i, name in enumerate(["20261202_100000", "20261202_110000", "20261202_120000"]):
                self._touch(os.path.join(raw, name + ".h5"), 1000 + i)
            # parallel sync: 0000 finished last, so the newest mtime is not the last demo
            for i, t in [(0, 2003), (1, 2001), (2, 2002)]:
                self._touch(os.path.join(proc, f"{i:04d}.h5"), t)
            self.assertEqual(cg.last_demo_file(raw, proc), os.path.join(proc, "0002.h5"))

    def test_raw_recorded_after_sync_is_used(self):
        with tempfile.TemporaryDirectory() as d:
            raw, proc = os.path.join(d, "raw"), os.path.join(d, "proc")
            os.makedirs(raw), os.makedirs(proc)
            self._touch(os.path.join(raw, "20261202_100000.h5"), 1000)
            self._touch(os.path.join(proc, "0000.h5"), 2000)
            self._touch(os.path.join(raw, "20261202_110000.h5"), 3000)   # new demo, not synced yet
            self.assertEqual(cg.last_demo_file(raw, proc), os.path.join(raw, "20261202_110000.h5"))

    def test_only_processed_or_nothing(self):
        with tempfile.TemporaryDirectory() as d:
            raw, proc = os.path.join(d, "raw"), os.path.join(d, "proc")
            os.makedirs(proc)
            self.assertIsNone(cg.last_demo_file(raw, proc))
            self._touch(os.path.join(proc, "0000.h5"), 1000)
            self.assertEqual(cg.last_demo_file(raw, proc), os.path.join(proc, "0000.h5"))


if __name__ == "__main__":
    unittest.main(verbosity=1)
