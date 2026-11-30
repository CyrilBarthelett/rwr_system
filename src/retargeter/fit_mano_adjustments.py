#!/usr/bin/env python3
"""
Fit the MANO adjustments (mano_adjustment_<hand>.yaml) to labelled glove poses.

You record glove poses with experiments/rokoko_recorder.py and say, for each pose, what the
robot hand should do (e.g. "open" = all finger joints 0, "fist" = fingers curled,
"pinch_index" = thumb tip touches index tip). The script then searches the adjustment values
(translation / rotation / scale, for all points and per finger) so that

  * for poses with known joint angles, the adjusted glove fingertips land on the robot's
    fingertips at those angles (computed from the URDF). Those angles are then exactly what
    the retargeter's fingertip losses ask for;
  * for pinch poses, the adjusted thumb tip and finger tip coincide.

Afterwards every pose is run through the real retargeter (offline, nothing is published, the
hand does not move) with the old and the new values, and the results are printed.
By default the fitted values go to a separate file (mano_adjustment_<hand>_fitted.yaml).
With --apply they are written into mano_adjustment_<hand>.yaml itself after you confirm; the old
file is backed up to <ws>/work/retargeter_backups/ first. A running retargeter helper reloads
the file at once, so the real hand then moves with the new values.

Example (poses recorded in this order: 3x open, 3x fist, 3x thumb-index pinch, 1x grasp):
  cd ~/rwr_humble_ws
  pixi run python src/rwr_system/src/retargeter/fit_mano_adjustments.py \\
      src/rwr_system/tests/artifacts/handposes_<date>.json \\
      --labels 0-2:open 3-5:fist 6-8:pinch_index 9:check

Built-in labels (see LABELS below): open, fist, spread, pinch_index, pinch_middle, check.
Define your own with --targets my_targets.yaml, same structure as LABELS.
"""

import argparse
import contextlib
import copy
import io
import json
import os
import subprocess
import sys

import numpy as np
import yaml

FINGERS = ["thumb", "index", "middle", "ring", "pinky"]
LONG_FINGERS = ["index", "middle", "ring", "pinky"]
TIP_IDX = {"thumb": 5, "index": 9, "middle": 13, "ring": 17, "pinky": 21}   # in the 22-point array

# What the robot should do for each label.
#   joints:  expected joint angles in degrees (unlisted joints: 0; only used to place the tips)
#   tips:    fingers whose tips must land on the robot tips at those joint angles
#   contact: pairs of fingers whose (adjusted) tips must touch
#   spread:  {finger: degrees}, abduction away from the middle finger (sign found from the URDF)
LABELS = {
    "open": {"joints": {}, "tips": LONG_FINGERS},
    "fist": {"joints": {f"{f}_{j}": v for f in LONG_FINGERS for j, v in (("mcp", 90.0), ("pip", 95.0))},
             "tips": LONG_FINGERS},
    "spread": {"joints": {}, "spread": {"index": 15.0, "ring": 12.0, "pinky": 20.0},
               "tips": LONG_FINGERS},
    "pinch_index": {"contact": [["thumb", "index"]]},
    "pinch_middle": {"contact": [["thumb", "middle"]]},
    "check": {},
}

# Parameter groups: (yaml key, field, components). "s" = one uniform scale for x, y, z.
GROUPS = {
    "all": [("all", "translation", [0, 1, 2]), ("all", "rotation", [0, 1, 2]),
            ("all", "scale", [0, 1, 2])],
    "fingers": [(f, "rotation", [0, 2]) for f in LONG_FINGERS] + [(f, "scale", "s") for f in LONG_FINGERS],
    "thumb": [("thumb", "translation", [0, 1, 2]), ("thumb", "rotation", [0, 1, 2]),
              ("thumb", "scale", "s")],
}
# typical size of each kind of value (for regularisation and bounds)
SIGMA = {"translation": 0.03, "rotation": 0.3, "scale": 0.2}
BOUNDS = {"translation": (-0.08, 0.08), "rotation": (-1.2, 1.2), "scale": (0.5, 1.6)}
NEUTRAL = {"translation": 0.0, "rotation": 0.0, "scale": 1.0}


# ----------------------------------------------------------------------------------------
def parse_labels(items, n):
    """['0-2:open', '5:fist'] -> {index: label}"""
    out = {}
    for item in items:
        rng, _, label = item.partition(":")
        if not label:
            raise SystemExit(f"--labels entry '{item}' must look like 0-2:open")
        for part in rng.split(","):
            a, _, b = part.partition("-")
            for i in range(int(a), int(b or a) + 1):
                if i >= n:
                    raise SystemExit(f"pose index {i} in '{item}' does not exist (only {n} poses)")
                out[i] = label
    return out


def load_poses(paths):
    poses = []
    for path in paths:
        with open(path) as f:
            data = json.load(f)
        for k, e in enumerate(data):
            p = np.asarray(e[1] if len(e) == 3 else e[0], np.float32)   # recorder: [left, right, t]
            if p.shape[0] == 21:   # older recordings without forearm point
                d = p[0] - p[9]
                p = np.vstack([p[0] + 0.15 * d / np.linalg.norm(d), p]).astype(np.float32)
            if p.shape != (22, 3) or np.allclose(p, 0):
                print(f"warning: {os.path.basename(path)}#{k} has no right-hand data, skipped")
                p = None
            poses.append((f"{os.path.basename(path)}#{k}", p))
    return poses


def build_retargeter(ws, hand, mano, cfg):
    from faive_system.src.retargeter.retargeter import Retargeter
    share = os.path.join(ws, "install", "viz", "share", "viz", "models", hand)
    urdf = subprocess.check_output(["xacro", os.path.join(share, f"{hand}.urdf.xacro"),
                                    "hand_chirality:=right"], text=True)
    with contextlib.redirect_stdout(io.StringIO()):
        return Retargeter(urdf_string=urdf, hand_scheme=os.path.join(share, f"scheme_{hand}.yaml"),
                          mano_adjustments=copy.deepcopy(mano), retargeter_cfg=cfg, device="cpu")


class Fitter:
    def __init__(self, r, mano0, poses, labels, label_defs, groups, reg, w_contact):
        import torch
        from faive_system.src.retargeter.retargeter import transform_from_anchor
        from faive_system.src.retargeter.utils import retarget_utils
        self.torch, self.tfa, self.U = torch, transform_from_anchor, retarget_utils
        self.r, self.mano0, self.reg, self.w_contact = r, mano0, reg, w_contact
        self.names = list(r.tendon_names)
        with contextlib.redirect_stdout(io.StringIO()):   # initialises the FK frame list
            r.retarget(next(p for _, p in poses if p is not None), {})
        self.R, self.c = r.model_rotation, r.model_center
        # glove points in the normalised palm frame (independent of the adjustments)
        self.items = []
        for i, (name, p) in enumerate(poses):
            label = labels.get(i)
            if p is None or label is None:
                continue
            spec = label_defs[label]
            npos, _ = retarget_utils.normalize_points_to_hands_local(p)
            robot_tips = self.robot_tips(self.label_joints(spec)) if spec.get("tips") else None
            self.items.append((i, name, label, spec, np.asarray(npos), robot_tips))
        # parameter layout
        self.layout = []
        for g in groups:
            for key, field, comps in GROUPS[g]:
                for comp in (["s"] if comps == "s" else comps):
                    self.layout.append((key, field, comp))

    # ---- robot side ----
    def joints_vector(self, joints):
        q = np.zeros(len(self.names), np.float32)
        for n, v in joints.items():
            if n not in self.names:
                raise SystemExit(f"unknown joint '{n}' (known: {', '.join(self.names)})")
            q[self.names.index(n)] = v
        return q

    def robot_tips(self, q_deg):
        torch, r = self.torch, self.r
        with torch.no_grad():
            tf = r.chain.forward_kinematics(r.joint_map @ (torch.tensor(q_deg) / (180 / np.pi)),
                                            frame_indices=r.frames_we_care_about)
            return {f: self.tfa(tf, r.finger_to_tip[f], r.anchor_name).transform_points(r.root)
                    .numpy().reshape(3) for f in FINGERS}

    def label_joints(self, spec):
        joints = dict(spec.get("joints", {}))
        for finger, deg in spec.get("spread", {}).items():
            joints[f"{finger}_abd"] = self.outward_sign(finger) * deg
        return self.joints_vector(joints)

    def outward_sign(self, finger):
        """+1 if a positive abduction moves this fingertip away from the middle finger."""
        q = self.joints_vector({})
        base = self.robot_tips(q)
        q[self.names.index(f"{finger}_abd")] = 10.0
        moved = self.robot_tips(q)
        x = lambda p: float((p - self.c.reshape(3)) @ self.R[:, 0])  # noqa: E731
        away = np.sign(x(base[finger]) - x(base["middle"]))
        return 1.0 if np.sign(x(moved[finger]) - x(base[finger])) == away else -1.0

    # ---- glove side ----
    def adjustments(self, theta):
        m = copy.deepcopy(self.mano0)
        for (key, field, comp), v in zip(self.layout, theta):
            entry = m.setdefault(key, {})
            vec = list(entry.get(field, [NEUTRAL[field]] * 3))
            if comp == "s":
                vec = [float(v)] * 3
            else:
                vec[comp] = float(v)
            entry[field] = vec
        return m

    def targets(self, theta_or_mano, npos):
        mano = theta_or_mano if isinstance(theta_or_mano, dict) else self.adjustments(theta_or_mano)
        self.r.mano_adjustments = mano
        return np.asarray(self.r.adjust_mano_fingers(npos.copy())) @ self.R.T + self.c

    def theta0(self):
        th = []
        for key, field, comp in self.layout:
            vec = self.mano0.get(key, {}).get(field, [NEUTRAL[field]] * 3)
            th.append(float(np.mean(vec)) if comp == "s" else float(vec[comp]))
        return np.array(th)

    # ---- objective ----
    def residuals(self, theta):
        res = []
        for _, _, _, spec, npos, rtips in self.items:
            t = self.targets(theta, npos)
            for f in spec.get("tips", []):
                res.extend(t[TIP_IDX[f]] - rtips[f])
            for a, b in spec.get("contact", []):
                res.extend(self.w_contact * (t[TIP_IDX[a]] - t[TIP_IDX[b]]))
        for (key, field, comp), v in zip(self.layout, theta):   # stay close to neutral values
            res.append(self.reg * (v - NEUTRAL[field]) / SIGMA[field])
        return np.asarray(res)

    def bounds(self):
        lo = [BOUNDS[f][0] for _, f, _ in self.layout]
        hi = [BOUNDS[f][1] for _, f, _ in self.layout]
        return lo, hi

    # ---- validation with the real retargeter ----
    def run_retargeter(self, mano, pose, steps):
        r = self.r
        r.mano_adjustments = copy.deepcopy(mano)
        r.clean()   # joints back to 15°, fresh optimizer: same start for every pose
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(steps):
                angles, dbg = r.retarget(pose, {})
        tips = self.robot_tips(np.asarray(angles, np.float32))
        return np.asarray(angles), tips, dbg["normalized_joint_pos"]


def report(fitter, poses, labels, label_defs, mano, steps, title):
    print(f"\n--- {title}: real retargeter, {steps} steps per pose ---")
    total = []
    for i, (name, p) in enumerate(poses):
        if p is None:
            continue
        label = labels.get(i, "check")
        spec = label_defs[label]
        angles, tips, tgt = fitter.run_retargeter(mano, p, steps)
        line = f"  #{i:<3d}{label:13s}"
        if spec.get("tips"):
            q = fitter.label_joints(spec)
            idx = [fitter.names.index(f"{f}_{j}") for f in spec["tips"] for j in ("abd", "mcp", "pip")]
            err = np.abs(angles[idx] - q[idx])
            total.append(err.mean())
            line += f" joint error mean {err.mean():4.0f}° max {err.max():4.0f}°"
        for a, b in spec.get("contact", []):
            d = np.linalg.norm(tips[a] - tips[b])
            line += f" {a}-{b} robot tips {100 * d:4.1f} cm"
        miss = [100 * np.linalg.norm(tips[f] - tgt[TIP_IDX[f]]) for f in FINGERS]
        line += "  tip miss " + "/".join(f"{m:.1f}" for m in miss) + " cm"
        print(line)
        fl = [f"{n}={v:.0f}" for n, v in zip(fitter.names, angles) if not n.startswith("wrist")]
        print("        " + " ".join(fl))
    return float(np.mean(total)) if total else float("nan")


def yaml_text(mano, header_lines):
    def vec(v):
        return "[" + ", ".join(f"{x:.4f}" for x in v) + "]"
    lines = list(header_lines)
    for key in ["all"] + FINGERS:
        if key not in mano:
            continue
        lines.append(f"{key}:")
        for field in ("translation", "rotation", "scale"):
            v = mano[key].get(field, [NEUTRAL[field]] * 3)
            lines.append(f"  {field} : {vec(v)}")
    return "\n".join(lines) + "\n"


def write_atomic(path, text):
    """Write next to the target, then rename: a reader (the helper's hot reload) never sees half a file."""
    tmp = os.path.join(os.path.dirname(path), f".{os.path.basename(path)}.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    yaml.safe_load(open(tmp))   # never install a file that does not parse
    os.replace(tmp, path)


def changed_values(old, new):
    rows = []
    for key in ["all"] + FINGERS:
        for field in ("translation", "rotation", "scale"):
            a = old.get(key, {}).get(field, [NEUTRAL[field]] * 3)
            b = new.get(key, {}).get(field, [NEUTRAL[field]] * 3)
            if not np.allclose(a, b, atol=5e-5):
                rows.append(f"  {key:6s} {field:11s} {np.round(a, 3).tolist()} -> {np.round(b, 3).tolist()}")
    return rows


def apply_to_config(mano_path, mano_old, mano_fit, header, ws, assume_yes):
    import datetime
    import shutil
    rows = changed_values(mano_old, mano_fit)
    if not rows:
        print("\nThe fitted values equal the current ones: nothing to apply.")
        return
    print(f"\nChanges for {mano_path}:")
    print("\n".join(rows))
    if not assume_yes:
        if not sys.stdin.isatty():
            print("Not applied: no terminal to confirm in (pass --yes to apply without asking).")
            return
        ans = input("Write these values? A running retargeter helper uses them immediately and "
                    "the hand moves. [y/N] ").strip().lower()
        if ans not in ("y", "yes"):
            print("Not applied.")
            return
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = os.path.join(ws, "work", "retargeter_backups")
    os.makedirs(backup_dir, exist_ok=True)
    backup = os.path.join(backup_dir, f"{os.path.splitext(os.path.basename(mano_path))[0]}_{stamp}.yaml")
    shutil.copy2(mano_path, backup)
    # keep the file's own leading comments, then note the fit
    with open(mano_path) as f:
        own = [l.rstrip("\n") for l in f if l.startswith("#")]
    own = [l for l in own if not l.startswith("# Last fit:")]
    note = [f"# Last fit: {stamp} by fit_mano_adjustments.py, " + header[2].strip()]
    write_atomic(mano_path, yaml_text(mano_fit, own[:3] + note))
    print(f"Applied. Backup of the previous values: {backup}")
    print(f"Undo with:  cp {backup} {mano_path}")


def main():
    ws_default = os.path.expanduser("~/rwr_humble_ws")
    cfg_dir = os.path.join(ws_default, "src", "rwr_system", "experiments", "cfgs", "retargeter")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("poses", nargs="+", help="JSON file(s) from rokoko_recorder.py (indices count across files)")
    ap.add_argument("--labels", nargs="+", default=[], help="index ranges and labels, e.g. 0-2:open 3-5:fist")
    ap.add_argument("--targets", help="YAML with extra/overriding label definitions")
    ap.add_argument("--hand", default="orcahand_v2")
    ap.add_argument("--ws", default=ws_default)
    ap.add_argument("--mano", default=None, help="start values (default: the current mano_adjustment yaml)")
    ap.add_argument("--cfg", default=None, help="retargeter_cfgs yaml (default: the current one)")
    ap.add_argument("--fit", default="all,fingers,thumb", help="parameter groups: all, fingers, thumb")
    ap.add_argument("--start", choices=["current", "neutral"], default="current",
                    help="start from the current yaml values or from zero/one")
    ap.add_argument("--reg", type=float, default=0.03,
                    help="pull towards neutral values; 0.03 = one typical step costs like 3 cm tip error (0.003 let the scales collapse)")
    ap.add_argument("--w-contact", type=float, default=1.0, help="weight of the pinch contact terms")
    ap.add_argument("--steps", type=int, default=300, help="retargeter steps per pose in the check")
    ap.add_argument("-o", "--output", default=None,
                    help="output yaml (default: mano_adjustment_<hand>_fitted.yaml next to the original)")
    ap.add_argument("--apply", action="store_true",
                    help="write the fitted values into the mano_adjustment yaml itself (after asking; "
                         "a backup goes to <ws>/work/retargeter_backups/)")
    ap.add_argument("--yes", action="store_true", help="with --apply: do not ask")
    a = ap.parse_args()

    from scipy.optimize import least_squares

    mano_path = a.mano or os.path.join(cfg_dir, f"mano_adjustment_{a.hand}.yaml")
    cfg_path = a.cfg or os.path.join(cfg_dir, f"retargeter_cfgs_{a.hand}.yaml")
    out_path = a.output or os.path.join(os.path.dirname(mano_path), f"mano_adjustment_{a.hand}_fitted.yaml")
    with open(mano_path) as f:
        mano_current = yaml.safe_load(f) or {}
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    label_defs = dict(LABELS)
    if a.targets:
        with open(a.targets) as f:
            label_defs.update(yaml.safe_load(f) or {})

    poses = load_poses(a.poses)
    labels = parse_labels(a.labels, len(poses))
    unknown = sorted(set(labels.values()) - set(label_defs))
    if unknown:
        raise SystemExit(f"unknown label(s) {unknown}; known: {', '.join(label_defs)}")
    used = [l for l in labels.values() if label_defs[l].get("tips") or label_defs[l].get("contact")]
    if not used:
        raise SystemExit("no pose has a label with a target (open, fist, spread, pinch_*): nothing to fit")
    print(f"{len(poses)} poses; labelled: " + ", ".join(f"{l} x{list(labels.values()).count(l)}"
                                                         for l in sorted(set(labels.values()))))

    groups = [g.strip() for g in a.fit.split(",") if g.strip()]
    for g in groups:
        if g not in GROUPS:
            raise SystemExit(f"unknown --fit group '{g}' (use: {', '.join(GROUPS)})")
    if not any(label_defs[l].get("contact") for l in labels.values()) and "thumb" in groups:
        print("note: no pinch poses labelled, so the thumb is not fitted")
        groups.remove("thumb")
    mano_start = mano_current if a.start == "current" else {}

    r = build_retargeter(a.ws, a.hand, mano_current, cfg)
    fitter = Fitter(r, mano_start, poses, labels, label_defs, groups, a.reg, a.w_contact)
    th0 = np.clip(fitter.theta0(), *[np.array(b) + s for b, s in zip(fitter.bounds(), (1e-6, -1e-6))])
    cost0 = float(np.sum(fitter.residuals(th0) ** 2))
    sol = least_squares(fitter.residuals, th0, bounds=fitter.bounds(), x_scale="jac")
    mano_fit = fitter.adjustments(sol.x)
    print(f"fit: {len(fitter.layout)} values, {len(fitter.items)} poses; cost {cost0:.5f} -> {2 * sol.cost:.5f}")

    before = report(fitter, poses, labels, label_defs, mano_current, a.steps, "BEFORE (current yaml)")
    after = report(fitter, poses, labels, label_defs, mano_fit, a.steps, "AFTER (fitted)")
    print(f"\nmean joint error on open/fist/spread poses: {before:.1f}° -> {after:.1f}°")

    header = ["Fitted by src/retargeter/fit_mano_adjustments.py from:",
              " ".join(os.path.basename(p) for p in a.poses),
              f"labels: {' '.join(a.labels)}   groups: {','.join(groups)}   reg: {a.reg}   "
              f"joint error {before:.1f} -> {after:.1f} deg",
              "Copy the values you want into mano_adjustment_" + a.hand + ".yaml."]
    if a.apply:
        if not after < before and not np.isnan(before):
            print("\nNot applied: the fit did not reduce the joint error on the labelled poses.")
            return
        apply_to_config(mano_path, mano_current, mano_fit, header, a.ws, a.yes)
        return
    write_atomic(out_path, yaml_text(mano_fit, [f"# {h}" for h in header]))
    print(f"written: {out_path}  (use --apply to write into {os.path.basename(mano_path)} directly)")


if __name__ == "__main__":
    main()
