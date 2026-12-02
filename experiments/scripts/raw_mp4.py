#!/usr/bin/env python3
"""
Pack raw RWR recordings (.h5) into MP4 videos + a small metadata file, and restore them.

Raw files store one HDF5 dataset per message, named by its timestamp in ns, e.g.
    oakd_front_view/color/1795869756757859854   (540, 960, 3) uint8
The camera streams make up almost all of the size (~93 MB/s for two cameras at 30 Hz).

pack     For each raw <name>.h5:
           <out>/<name>__oakd_front_view__color.mp4    (H.264, one per camera stream)
           <out>/<name>__oakd_wrist_view__color.mp4
           <out>/<name>_meta.h5    everything else, unchanged (arm, hand, actions, intrinsics,
                                   all attributes) + the exact frame names/timestamps
         Then decodes the videos again to check the frame count and the image quality (PSNR).
         Original files are never changed or deleted.

restore  Rebuilds <name>.h5 with the original layout from the MP4s and the meta file.
         Images come back very close to, but not bit-identical with, the originals (lossy H.264).

check    Re-checks the frame counts of packed files.

Examples (in the pixi environment, ffmpeg on PATH):
    python raw_mp4.py pack ~/rwr_humble_ws/data/raw/red_s04            # -> .../red_s04_mp4/
    python raw_mp4.py check ~/rwr_humble_ws/data/raw/red_s04_mp4
    python raw_mp4.py restore ~/task_2/data/red_s04_raw_mp4 --out ~/task_2/data/red_s04_raw
"""

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import h5py

META_SUFFIX = "_meta.h5"
# The recorded camera frames are RGB (the topic is labelled bgr8, but the pixels are RGB).
# Packs from before this attribute existed were encoded as if the frames were BGR: their MP4s
# show red and blue swapped, but restore still gives back the original bytes (same order both ways).
CHANNEL_ORDER = "rgb"
PIX_FMT = {"rgb": "rgb24", "bgr": "bgr24"}
NAMES_DS = "_frame_names"          # dataset inside each image group of the meta file
ATTR_PREFIX = "_mp4_"              # attributes added to image groups of the meta file


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------

def need_ffmpeg():
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found. In the workspace run:  pixi add ffmpeg")


def sort_names(names):
    """Frame dataset names in time order (numeric timestamps if possible)."""
    try:
        return sorted(names, key=int)
    except ValueError:
        return sorted(names)


def estimate_fps(names, default=30.0):
    """Nominal frame rate from ns timestamps (only used for playback speed)."""
    try:
        t = np.array(sorted(int(n) for n in names), dtype=np.int64)
    except ValueError:
        return default
    if len(t) < 3:
        return default
    dt = np.median(np.diff(t)) / 1e9
    return float(min(120.0, max(1.0, round(1.0 / dt)))) if dt > 0 else default


def find_image_groups(h5):
    """Groups whose children are all (H, W, 3) uint8 datasets of one shape -> {path: (names, shape)}."""
    groups = []
    h5.visititems(lambda name, obj: groups.append(name) if isinstance(obj, h5py.Group) else None)
    found = {}
    for g in groups:
        grp = h5[g]
        keys = list(grp.keys())
        if not keys:
            continue
        shapes = set()
        ok = True
        for k in keys:
            obj = grp[k]
            if not (isinstance(obj, h5py.Dataset) and len(obj.shape) == 3 and obj.shape[2] == 3
                    and obj.dtype == np.uint8):
                ok = False
                break
            shapes.add(tuple(obj.shape))
        if ok and len(shapes) == 1:
            found[g] = (sort_names(keys), shapes.pop())
    return found


def stream_tag(group_path):
    return group_path.strip("/").replace("/", "__")


def video_path(out_dir, stem, group_path):
    return os.path.join(out_dir, f"{stem}__{stream_tag(group_path)}.mp4")


def copy_attrs(src, dst, skip_prefix=None):
    for k, v in src.attrs.items():
        if skip_prefix and k.startswith(skip_prefix):
            continue
        dst.attrs[k] = v


def parent_of(path):
    return path.rsplit("/", 1)[0] if "/" in path else ""


def copy_non_image(src, dst, image_groups):
    """Copy every group/dataset of src to dst except the frames of the image groups."""
    def inside_image(name):
        return any(name == g or name.startswith(g + "/") for g in image_groups)

    def visit(name, obj):
        if isinstance(obj, h5py.Group):
            if inside_image(name) and name not in image_groups:
                return None
            grp = dst.require_group(name)
            copy_attrs(obj, grp)
        elif not inside_image(name):
            parent = parent_of(name)
            if parent:
                dst.require_group(parent)
            ds = dst.create_dataset(name, data=obj[()])
            copy_attrs(obj, ds)
        return None

    copy_attrs(src, dst)
    src.visititems(visit)


def encode(frames_iter, shape, fps, out_file, crf, preset, order=CHANNEL_ORDER):
    """Pipe raw frames into ffmpeg (H.264). order: channel order of the frames ('rgb' or 'bgr')."""
    h, w, _ = shape
    pix_fmt = "yuv420p" if (h % 2 == 0 and w % 2 == 0) else "yuv444p"
    cmd = ["ffmpeg", "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", PIX_FMT[order], "-s", f"{w}x{h}", "-r", f"{fps:g}", "-i", "-",
           "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", pix_fmt,
           "-movflags", "+faststart", out_file]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = 0
    try:
        for frame in frames_iter:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
            n += 1
    finally:
        proc.stdin.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed while writing {out_file} (exit code {code})")
    return n


def decode(video_file, shape, order=CHANNEL_ORDER):
    """Yield the frames of a video as (H, W, 3) uint8 arrays in the given channel order."""
    h, w, _ = shape
    size = h * w * 3
    cmd = ["ffmpeg", "-loglevel", "error", "-i", video_file,
           "-f", "rawvideo", "-pix_fmt", PIX_FMT[order], "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    try:
        while True:
            buf = proc.stdout.read(size)
            if not buf:
                break
            if len(buf) != size:
                raise RuntimeError(f"{video_file}: truncated frame")
            yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
    finally:
        proc.stdout.close()
        code = proc.wait()
    if code != 0:
        raise RuntimeError(f"ffmpeg failed while reading {video_file} (exit code {code})")


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else float(10 * np.log10(255.0 ** 2 / mse))


def human(nbytes):
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if nbytes < 1024 or unit == "TB":
            return f"{nbytes:.1f} {unit}"
        nbytes /= 1024.0


def input_files(path):
    if os.path.isdir(path):
        return sorted(glob.glob(os.path.join(path, "*.h5")))
    return [path]


# --------------------------------------------------------------------------------------
# pack
# --------------------------------------------------------------------------------------

def pack_file(src_path, out_dir, crf, preset, n_check, force):
    stem = os.path.splitext(os.path.basename(src_path))[0]
    meta_path = os.path.join(out_dir, stem + META_SUFFIX)
    if os.path.exists(meta_path) and not force:
        with h5py.File(meta_path, "r") as m:
            if m.attrs.get(ATTR_PREFIX + "verified", False):
                print(f"  {stem}: already packed and verified (use --force to redo)")
                return {"file": os.path.basename(src_path), "status": "skipped (already packed)"}

    t0 = time.time()
    tmp_meta = meta_path + ".tmp"
    result = {"file": os.path.basename(src_path), "status": "FAILED"}
    with h5py.File(src_path, "r") as src:
        images = find_image_groups(src)
        if not images:
            raise RuntimeError("no camera streams found")
        with h5py.File(tmp_meta, "w") as meta:
            copy_non_image(src, meta, images)
            raw_bytes = 0
            video_bytes = 0
            worst = float("inf")
            for g, (names, shape) in images.items():
                fps = estimate_fps(names)
                vid = video_path(out_dir, stem, g)
                frames = (src[g][n][()] for n in names)
                n_written = encode(frames, shape, fps, vid, crf, preset)

                # check: frame count and quality of a few evenly spaced frames
                check_idx = set(np.linspace(0, len(names) - 1, min(n_check, len(names))).astype(int).tolist())
                n_decoded = 0
                for i, frame in enumerate(decode(vid, shape)):
                    if i in check_idx:
                        worst = min(worst, psnr(src[g][names[i]][()], frame))
                    n_decoded += 1
                if not (n_written == n_decoded == len(names)):
                    raise RuntimeError(f"{g}: frame count mismatch (original {len(names)}, "
                                       f"written {n_written}, decoded {n_decoded})")

                grp = meta.require_group(g)
                grp.create_dataset(NAMES_DS, data=np.array(names, dtype="S"))
                grp.attrs[ATTR_PREFIX + "file"] = os.path.basename(vid)
                grp.attrs[ATTR_PREFIX + "frame_shape"] = np.array(shape, dtype=np.int64)
                grp.attrs[ATTR_PREFIX + "fps"] = fps
                grp.attrs[ATTR_PREFIX + "crf"] = crf
                grp.attrs[ATTR_PREFIX + "channel_order"] = CHANNEL_ORDER
                raw_bytes += len(names) * int(np.prod(shape))
                video_bytes += os.path.getsize(vid)
                print(f"  {stem}: {g}  {len(names)} frames @ {fps:g} fps -> "
                      f"{os.path.basename(vid)} ({human(os.path.getsize(vid))})")
            meta.attrs[ATTR_PREFIX + "verified"] = True
            meta.attrs[ATTR_PREFIX + "source_file"] = os.path.basename(src_path)
            meta.attrs[ATTR_PREFIX + "min_psnr_db"] = worst
    os.replace(tmp_meta, meta_path)
    meta_bytes = os.path.getsize(meta_path)
    result.update(status="ok", frames_checked=n_check, min_psnr_db=f"{worst:.1f}",
                  original_size=human(os.path.getsize(src_path)),
                  packed_size=human(video_bytes + meta_bytes),
                  ratio=f"{os.path.getsize(src_path) / max(1, video_bytes + meta_bytes):.0f}x",
                  seconds=f"{time.time() - t0:.0f}")
    print(f"  {stem}: OK  {result['original_size']} -> {result['packed_size']} "
          f"({result['ratio']} smaller), worst checked frame PSNR {worst:.1f} dB")
    return result


def cmd_pack(args):
    need_ffmpeg()
    files = input_files(args.input)
    if not files:
        sys.exit(f"no .h5 files in {args.input}")
    base = args.input.rstrip("/")
    out_dir = args.out or ((base + "_mp4") if os.path.isdir(base) else os.path.dirname(base) or ".")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Packing {len(files)} file(s) into {out_dir}")
    rows = []
    for f in files:
        try:
            rows.append(pack_file(f, out_dir, args.crf, args.preset, args.check_frames, args.force))
        except Exception as e:  # keep going with the other files
            print(f"  {os.path.basename(f)}: FAILED: {e}")
            rows.append({"file": os.path.basename(f), "status": f"FAILED: {e}"})
            for leftover in glob.glob(os.path.join(out_dir, os.path.splitext(os.path.basename(f))[0] + "*.tmp")):
                os.remove(leftover)

    report = os.path.join(out_dir, "pack_report.csv")
    fields = ["file", "status", "original_size", "packed_size", "ratio", "min_psnr_db",
              "frames_checked", "seconds"]
    new = not os.path.exists(report)
    with open(report, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)

    ok = [r["file"] for r in rows if r["status"] in ("ok", "skipped (already packed)")]
    bad = [r["file"] for r in rows if r["status"].startswith("FAILED")]
    print(f"\n{len(ok)} packed and verified, {len(bad)} failed. Report: {report}")
    if bad:
        print("Do NOT delete these originals: " + ", ".join(bad))
    if ok:
        print("Verified. Copy the folder to the instance, check the copy, and only then delete "
              "these originals yourselves:\n  " + "\n  ".join(ok))
    return 1 if bad else 0


# --------------------------------------------------------------------------------------
# restore / check
# --------------------------------------------------------------------------------------

def image_groups_in_meta(meta):
    groups = []
    meta.visititems(lambda name, obj: groups.append(name)
                    if isinstance(obj, h5py.Group) and (ATTR_PREFIX + "file") in obj.attrs else None)
    return groups


def restore_file(meta_path, out_dir, force):
    stem = os.path.basename(meta_path)[: -len(META_SUFFIX)]
    in_dir = os.path.dirname(meta_path)
    out_path = os.path.join(out_dir, stem + ".h5")
    if os.path.exists(out_path) and not force:
        print(f"  {stem}: {out_path} exists (use --force to overwrite)")
        return True
    tmp = out_path + ".tmp"
    with h5py.File(meta_path, "r") as meta, h5py.File(tmp, "w") as dst:
        groups = image_groups_in_meta(meta)

        def visit(name, obj):
            if name.split("/")[-1] == NAMES_DS and parent_of(name) in groups:
                return None
            if isinstance(obj, h5py.Group):
                copy_attrs(obj, dst.require_group(name), skip_prefix=ATTR_PREFIX)
            else:
                parent = parent_of(name)
                if parent:
                    dst.require_group(parent)
                copy_attrs(obj, dst.create_dataset(name, data=obj[()]))
            return None

        copy_attrs(meta, dst, skip_prefix=ATTR_PREFIX)
        meta.visititems(visit)
        for g in groups:
            grp = meta[g]
            names = [n.decode() if isinstance(n, bytes) else str(n) for n in grp[NAMES_DS][()]]
            shape = tuple(int(v) for v in grp.attrs[ATTR_PREFIX + "frame_shape"])
            vid = os.path.join(in_dir, str(grp.attrs[ATTR_PREFIX + "file"]))
            # old packs have no channel_order: they were written as bgr24 and must be read back the same way
            order = str(grp.attrs.get(ATTR_PREFIX + "channel_order", "bgr"))
            out_grp = dst.require_group(g)
            n = 0
            for name, frame in zip(names, decode(vid, shape, order)):
                out_grp.create_dataset(name, data=frame)
                n += 1
            if n != len(names):
                raise RuntimeError(f"{g}: video has {n} frames, expected {len(names)}")
            print(f"  {stem}: {g}  {n} frames restored")
    os.replace(tmp, out_path)
    print(f"  {stem}: restored -> {out_path}")
    return True


def cmd_restore(args):
    need_ffmpeg()
    metas = sorted(glob.glob(os.path.join(args.input, "*" + META_SUFFIX)))
    if not metas:
        sys.exit(f"no *{META_SUFFIX} files in {args.input}")
    base = args.input.rstrip("/")
    out_dir = args.out or (base[:-4] + "_restored" if base.endswith("_mp4") else base + "_restored")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Restoring {len(metas)} file(s) into {out_dir}")
    failed = 0
    for m in metas:
        try:
            restore_file(m, out_dir, args.force)
        except Exception as e:
            failed += 1
            print(f"  {os.path.basename(m)}: FAILED: {e}")
    return 1 if failed else 0


def cmd_check(args):
    need_ffmpeg()
    metas = sorted(glob.glob(os.path.join(args.input, "*" + META_SUFFIX)))
    if not metas:
        sys.exit(f"no *{META_SUFFIX} files in {args.input}")
    failed = 0
    for m in metas:
        stem = os.path.basename(m)[: -len(META_SUFFIX)]
        with h5py.File(m, "r") as meta:
            for g in image_groups_in_meta(meta):
                grp = meta[g]
                expected = len(grp[NAMES_DS][()])
                shape = tuple(int(v) for v in grp.attrs[ATTR_PREFIX + "frame_shape"])
                vid = os.path.join(args.input, str(grp.attrs[ATTR_PREFIX + "file"]))
                try:
                    n = sum(1 for _ in decode(vid, shape)) if os.path.exists(vid) else -1
                except Exception:
                    n = -1
                status = "ok" if n == expected else ("MISSING" if n < 0 else "MISMATCH")
                failed += status != "ok"
                print(f"  {stem}: {g}  {n}/{expected} frames  {status}")
    print("all ok" if not failed else f"{failed} problem(s)")
    return 1 if failed else 0


def main(argv=None):
    p = argparse.ArgumentParser(description="Pack raw RWR .h5 recordings into MP4 + metadata, and back.")
    sub = p.add_subparsers(dest="cmd", required=True)
    pk = sub.add_parser("pack", help="raw .h5 -> MP4 per camera + _meta.h5")
    pk.add_argument("input", help="raw folder (all *.h5) or one .h5 file")
    pk.add_argument("--out", help="output folder (default: <raw folder>_mp4)")
    pk.add_argument("--crf", type=int, default=18, help="H.264 quality, lower = better/larger (default 18)")
    pk.add_argument("--preset", default="veryfast", help="x264 speed preset (default veryfast)")
    pk.add_argument("--check-frames", type=int, default=5, help="frames per stream compared for PSNR")
    pk.add_argument("--force", action="store_true", help="redo files that are already packed")
    rs = sub.add_parser("restore", help="MP4 + _meta.h5 -> raw .h5")
    rs.add_argument("input", help="folder with *_meta.h5 and the MP4s")
    rs.add_argument("--out", help="output folder (default: <name>_restored)")
    rs.add_argument("--force", action="store_true", help="overwrite existing restored files")
    ck = sub.add_parser("check", help="verify frame counts of a packed folder (e.g. after copying)")
    ck.add_argument("input", help="folder with *_meta.h5 and the MP4s")
    args = p.parse_args(argv)
    return {"pack": cmd_pack, "restore": cmd_restore, "check": cmd_check}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
