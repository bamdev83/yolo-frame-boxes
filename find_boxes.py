# SPDX-License-Identifier: AGPL-3.0-only
"""Find people in some frames of a video with YOLO26, and write a plain list of boxes. See README.md.

    .venv/bin/python find_boxes.py --video VIDEO --frames FRAMES.json --out BOXES.json --model yolo26m
"""
import argparse
import hashlib
import json
import math
import os
import sys
import threading
from pathlib import Path

import offline

HERE = Path(__file__).resolve().parent
PICTURES = "public-volleyball-pictures"      # in the home folder; see teach.py
TAUGHT = "taught"
TAUGHT_FOLDER = ("runs", "yolo", "taught")   # inside the picture folder, so it is deleted with the pictures
DEFAULT_CUTOFF = 0.25                        # the maker's own default
PERSON = 0                                   # "person" in the published models


class Stop(Exception):
    """Something the user can fix or should know. `code` becomes the exit code (README.md)."""

    def __init__(self, text, code=2):
        super().__init__(text)
        self.code = code


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_models(path=HERE / "models.json"):
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        assert data["format"] == "model_fingerprints" and data["version"] == 1
        return data["models"]
    except (OSError, ValueError, KeyError, AssertionError, TypeError):
        raise Stop("models.json can't be read.", 3) from None


def model_file(name, models, home=None):
    """(path, entry), once the file's fingerprint is the one in models.json."""
    entry = models.get(name)
    if entry is None:
        raise Stop("models.json has no model with that name.", 3)
    folder = HERE / "models"
    if name == TAUGHT:
        pictures = (home or Path.home()) / PICTURES
        if (pictures / "refused.json").exists():
            raise Stop("The taught model is off for good: someone saw signs of children in its pictures.", 6)
        folder = pictures.joinpath(*TAUGHT_FOLDER)
    path = folder / entry["file"]
    if not path.is_file():
        raise Stop("The model file isn't there yet. See README.md.", 3)
    if sha256_of(path) != entry["sha256"]:
        raise Stop("The model file isn't the one in models.json. Nothing was run.", 3)
    return path, entry


def read_frames(path):
    """[(frame number, time in seconds)], in order. The file: {"format": "frame_list", "version": 1, "frames": ...}."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = [(n, float(t)) for n, t in data["frames"]]
        good = set(data) == {"format", "version", "frames"} and data["format"] == "frame_list" and data["version"] == 1
    except (OSError, ValueError, KeyError, TypeError):
        raise Stop("The frame list can't be read.") from None
    if not good or any(type(n) is not int or n < 0 or not math.isfinite(t) or t < 0 for n, t in rows) \
            or any(b[0] <= a[0] or b[1] <= a[1] for a, b in zip(rows, rows[1:])):
        raise Stop("The frame list isn't in the form this script reads.")
    return rows


def frames_of(video, rows):
    """Yields (time, picture) for each row. Counts frames from the first one, because jumping can land on another."""
    import cv2
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise Stop("The video can't be opened.", 4)
    try:
        at = 0
        for number, t in rows:
            while at < number:
                if not cap.grab():
                    raise Stop("The video ends before the last frame asked for.", 4)
                at += 1
            ok, picture = cap.read()
            if not ok:
                raise Stop("A frame of the video can't be read.", 4)
            at += 1
            yield t, picture
    finally:
        cap.release()


def pick_device(asked):
    """"auto" is Apple's graphics chip when there is one."""
    if asked == "auto":
        from torch.backends import mps
        if mps.is_available():
            return "mps"
    return "cpu"


def one_frame(result, labels):
    """The boxes of one frame as plain values, corners as fractions of the picture. labels: None for people only."""
    out = []
    for (x1, y1, x2, y2), certainty, kind in zip(result.boxes.xyxyn.tolist(), result.boxes.conf.tolist(),
                                                 result.boxes.cls.tolist()):
        x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        out.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "certainty": min(max(certainty, 0.0), 1.0),
                    "label": None if labels is None else labels[int(kind)]})
    return out


def find(video, rows, name, cutoff, device, home=None):
    """The box list. Every picture is dropped as soon as it has been looked at."""
    path, entry = model_file(name, read_models(), home)
    model = offline.load_yolo()(str(path), task="detect")
    labels = entry.get("labels")
    names = [model.names[k] for k in sorted(model.names)]
    if (labels is None and names[PERSON] != "person") or (labels is not None and names != labels):
        raise Stop("The model file has other labels than models.json says.", 3)
    device = pick_device(device)
    frames = []
    for t, picture in frames_of(video, rows):
        got = model.predict(picture, conf=cutoff, classes=[PERSON] if labels is None else None, device=device,
                            save=False, verbose=False)[0]
        frames.append({"t": t, "boxes": one_frame(got, labels)})
    return {"format": "box_list", "version": 1, "model": name, "model_sha256": entry["sha256"], "cutoff": cutoff,
            "labels": labels, "network_attempts_blocked": offline.attempts(), "frames": frames}


def write_private(path, value):
    """A new file that only this user can read."""
    path = Path(path)
    path.unlink(missing_ok=True)
    path.touch(mode=0o600, exist_ok=False)
    path.write_text(json.dumps(value))


def stop_with_parent(paths):
    """The program that started this one holds our input open. When it ends, even by being killed, our input closes:
    delete both lists and end too. Read straight from the system: a wait on sys.stdin crashes Python as it ends."""
    def wait():
        while os.read(0, 1):
            pass
        for p in paths:
            Path(p).unlink(missing_ok=True)
        os._exit(7)
    threading.Thread(target=wait, daemon=True).start()


def main(argv=None):
    p = argparse.ArgumentParser(description="Find people in some frames of a video, and write a plain list of boxes.")
    p.add_argument("--video", required=True)
    p.add_argument("--frames", required=True, help="the frame list to read (README.md)")
    p.add_argument("--out", required=True, help="the box list to write")
    p.add_argument("--model", required=True, choices=("yolo26m", "yolo26l", TAUGHT))
    p.add_argument("--cutoff", type=float, default=DEFAULT_CUTOFF, help="leave out boxes less certain than this")
    p.add_argument("--device", choices=("auto", "cpu"), default="auto")
    p.add_argument("--stop-with-parent", action="store_true", help="for a program that starts this one: end when "
                   "standard input closes")
    a = p.parse_args(argv)
    if a.stop_with_parent:
        stop_with_parent((a.out, a.frames))
    return exit_code(look, a)


def look(a):
    if not 0.01 <= a.cutoff <= 0.99:
        raise Stop("--cutoff must be 0.01 to 0.99.")
    offline.block()
    made = find(a.video, read_frames(a.frames), a.model, a.cutoff, a.device)
    write_private(a.out, made)
    print(f"Frames: {len(made['frames'])}. Boxes: {sum(len(f['boxes']) for f in made['frames'])}. "
          f"Network attempts blocked: {made['network_attempts_blocked']}.")
    return 0


def exit_code(job, *given):
    """Do the job. If it fails, say why in one line; for a surprise only the kind of error, since its text could name
    somebody's file."""
    try:
        return job(*given)
    except Exception as problem:
        expected = isinstance(problem, Stop)
        why = str(problem) if expected else f"surprise of kind {type(problem).__name__}"
        sys.stderr.write(f"Stopped: {why}\n")
        return problem.code if expected else 1


if __name__ == "__main__":
    raise SystemExit(main())
