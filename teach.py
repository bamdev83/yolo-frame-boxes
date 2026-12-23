# SPDX-License-Identifier: AGPL-3.0-only
"""Teach YOLO26 medium on one set of public volleyball pictures. See README.md.

    .venv/bin/python teach.py speed --settings SETTINGS.json
    .venv/bin/python teach.py try 1 --settings SETTINGS.json
    .venv/bin/python teach.py finish 1

The pictures always come from ~/public-volleyball-pictures/split/; no option changes that. Whatever this makes goes in
runs/yolo/ beside them, so removing the picture folder removes the taught model as well. Only counts, times and scores
are printed.
"""
import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

import offline
from find_boxes import (
    PICTURES,
    TAUGHT,
    TAUGHT_FOLDER,
    Stop,
    exit_code,
    model_file,
    pick_device,
    read_models,
    sha256_of,
)

BASE = "yolo26m"
TAUGHT_FILE = "yolo26m-taught.pt"
COCO_NAME = "_annotations.coco.json"
SCORE_COLUMN = "metrics/mAP50-95(B)"
WORST_CASE_HOURS = 20                    # two nights


def load(path, name):
    if not path.is_file():
        raise Stop(f"{name} isn't there.")
    try:
        return json.loads(path.read_bytes())
    except ValueError:
        raise Stop(f"{name} is damaged.") from None


class PictureSet:
    """The split pictures, opened only when all the rules in README.md ("Teach") hold."""

    def __init__(self, home):
        self.root = home / PICTURES
        self.folder = self.root / "split"
        self.made = self.root / "runs" / "yolo"
        for place in (self.root, self.folder, self.made.parent, self.made, self.root.joinpath(*TAUGHT_FOLDER)):
            if place.is_symlink():
                raise Stop("The picture folder is a link to another place. Only the real folder is accepted.")
        if (self.root / "refused.json").exists():
            raise Stop("This set is refused for good: someone saw signs of children in it.", 6)
        index = load(self.folder / "split.json", "The split's index (split.json)")
        try:
            self._take(index)
        except (KeyError, TypeError, AttributeError, AssertionError):
            raise Stop("The split's index (split.json) isn't in the form described in README.md.") from None
        self._someone_looked()
        self._same_files()
        self.sha256 = sha256_of(self.folder / "split.json")

    def _take(self, index):
        assert (index["format"], index["version"]) == ("public_picture_split", 1)
        self.labels, self.covers, self.download = index["labels"], index["covers"], index["zip_sha256"]
        assert self.labels and self.covers in ("acting", "everyone")
        self.expected = {}
        for side in ("train", "valid"):
            self.expected[f"{side}/{COCO_NAME}"] = index["label_files"][side]
        side_of = {}
        self.to_teach = 0
        for row in index["pictures"]:
            side = {"teach": "train", "check": "valid"}[row["part"]]
            assert row["file"].startswith(side + "/")
            if side_of.setdefault(row["match"], side) != side:
                raise Stop("The same match is used for teaching and for checking, so the score would mean nothing.")
            self.expected[row["file"]] = row["sha256"]
            self.to_teach += side == "train"

    def _someone_looked(self):
        note = self.root / "looked.json"
        said = load(note, "The note about the sample (looked.json)") if note.exists() else {}
        if said.get("signs_of_children") is not False or said.get("zip_sha256") != self.download:
            raise Stop("First a person has to look at a sample of this download and note that no children are in it.")

    def _same_files(self):
        """Each file on disk is crossed off the list. One that isn't on it, or differs, stops the run."""
        missing = dict(self.expected)
        for here, folders, files in os.walk(self.folder):
            for name in folders + files:
                path = Path(here, name)
                if path.is_symlink():
                    raise Stop("There is a link inside the split. Only real files are accepted.")
                if name in files and path != self.folder / "split.json":
                    wanted = missing.pop(str(path.relative_to(self.folder)), None)
                    if wanted is None or sha256_of(path) != wanted:
                        raise Stop("The split holds a file that is new or changed since it was made.")
        if missing:
            raise Stop("The split lacks a file from its index.")

    def in_yolo_form(self, dest, every=1):
        """Write the folders YOLO reads: images/ and labels/ for each part, and data.yaml. `every`: take one picture in
        that many. The pictures are copied, because YOLO repairs a damaged one in place. Returns how many teach."""
        if dest.exists():
            shutil.rmtree(dest)
        teaching = 0
        for side in ("train", "valid"):
            coco = load(self.folder / side / COCO_NAME, "A label file")
            pictures, texts = dest / "images" / side, dest / "labels" / side
            pictures.mkdir(parents=True)
            texts.mkdir(parents=True)
            try:
                number = {c["id"]: self.labels.index(c["name"]) for c in coco["categories"]}
                boxes = {}
                for a in coco["annotations"]:
                    boxes.setdefault(a["image_id"], []).append((number[a["category_id"]], a["bbox"]))
                for image in sorted(coco["images"], key=lambda i: i["file_name"])[::every]:
                    name = Path(image["file_name"]).name
                    shutil.copyfile(self.folder / side / name, pictures / name)
                    rows = [yolo_row(kind, box, image["width"], image["height"])
                            for kind, box in boxes.get(image["id"], [])]
                    (texts / name).with_suffix(".txt").write_text("\n".join(rows))
                    teaching += side == "train"
            except (KeyError, TypeError, ValueError, ZeroDivisionError):
                raise Stop("A label file isn't in COCO form, or has a label the index doesn't.") from None
        (dest / "data.yaml").write_text(json.dumps({       # JSON is valid YAML
            "path": str(dest), "train": "images/train", "val": "images/valid", "names": dict(enumerate(self.labels))}))
        return teaching


def yolo_row(kind, box, width, height):
    """COCO has the top left corner in pixels; YOLO wants the middle, as a fraction of the picture."""
    left, top, w, h = box
    values = ((left + w / 2) / width, (top + h / 2) / height, w / width, h / height)
    return " ".join([str(kind), *(f"{v:.6f}" for v in values)])


def read_settings(path):
    """{"passes": 12, "tries": [1.0, 0.5, 2.0]}. Each try multiplies the learning rate YOLO picks."""
    given = load(Path(path), "The settings file")
    try:
        passes, tries = given["passes"], given["tries"]
        numbers = [t for t in tries if type(t) in (int, float) and 0 < t <= 10]
        if type(passes) is int and 0 < passes <= 200 and tries and numbers == tries:
            return passes, tries
    except (KeyError, TypeError):
        pass
    raise Stop("The settings file must hold `passes` (1 to 200) and `tries` (a list of numbers from 0 to 10).")


def learn(base, pictures_yaml, into, *, passes, rate, device):
    """Let YOLO teach itself. Only one thing is ours: `rate` scales the learning rate it would have used."""
    YOLO = offline.load_yolo()
    from ultralytics.models.yolo.detect import DetectionTrainer

    class ScaledTrainer(DetectionTrainer):
        def build_optimizer(self, *args, **kwargs):
            # YOLO works out the rate from the number of pictures, so it is known only once this has been built.
            optimizer = super().build_optimizer(*args, **kwargs)
            for g in optimizer.param_groups:
                g["lr"] = g["lr"] * rate
            return optimizer

    model = YOLO(str(base), task="detect")
    model.train(trainer=ScaledTrainer, data=str(pictures_yaml), project=str(into.parent), name=into.name, exist_ok=True,
                epochs=passes, device=device, plots=False, verbose=False,
                workers=0)               # no second process, because the network block covers only this one


def top_score(results):
    """The highest mAP 50-95 in YOLO's own table, one row per pass. YOLO keeps the model of that pass."""
    try:
        head, *rows = csv.reader(results.read_text().splitlines())
        column = [h.strip() for h in head].index(SCORE_COLUMN)
        top = max(float(row[column]) for row in rows)
    except (OSError, ValueError, IndexError):
        top = -1.0
    if not 0 <= top <= 1:                # also when it isn't a number
        raise Stop("YOLO finished without giving a score.")
    return top


def time_one_pass(pictures, one_in, base, device, learn, clock):
    """(pictures, seconds) for one pass over every `one_in`-th picture. Leaves nothing behind."""
    place = pictures.made / "timing"
    try:
        count = pictures.in_yolo_form(place, every=one_in)
        start = clock()
        learn(base, place / "data.yaml", place / "model", passes=1, rate=1.0, device=device)
        return count, clock() - start
    finally:
        shutil.rmtree(place, ignore_errors=True)


def speed(a, home, learn=learn, clock=time.monotonic):
    """Two short passes, the second over about three times as many pictures. The extra pictures' extra time is the time
    per picture; what is left of the first pass's time is start-up."""
    pictures = PictureSet(home)
    passes, tries = read_settings(a.settings)
    given = model_file(BASE, read_models())[0], pick_device("auto"), learn, clock
    sparse = max(2, pictures.to_teach // 50)
    measured = [time_one_pass(pictures, one_in, *given) for one_in in (sparse, max(1, sparse // 3))]
    hours = len(tries) * hours_for(measured, pictures.to_teach * passes)
    print(f"Expect {hours:.1f} hours for all {len(tries)} tries together.")
    if hours > WORST_CASE_HOURS:
        print(f"TOO LONG: the most allowed is {WORST_CASE_HOURS} hours (two nights). Don't start the tries.")
        return 3
    print("OK: two nights are enough.")
    return 0


def hours_for(measured, looks):
    """Hours for one try that looks at `looks` pictures in all, from two (pictures, seconds) measurements."""
    (few, short), (many, long) = measured
    if few >= many or short >= long:
        raise Stop("The larger sample wasn't slower, so no time can be worked out. Try again with nothing else open.")
    per_picture = (long - short) / (many - few)
    start_up = max(0.0, short - few * per_picture)
    return (start_up + looks * per_picture) / 3600


def one_try(a, home, learn=learn, clock=time.monotonic):
    pictures = PictureSet(home)
    passes, tries = read_settings(a.settings)
    if a.number not in range(1, len(tries) + 1):
        raise Stop(f"The settings file has tries 1 to {len(tries)}.")
    same = {"split_sha256": pictures.sha256, "settings_sha256": sha256_of(a.settings)}
    for done in pictures.made.glob("try-*/record.json"):
        if done.parent.name == f"try-{a.number}":
            raise Stop("That try is finished. A second go would let the luckiest one win.")
        if not same.items() <= load(done, "The record of another try").items():
            raise Stop("Another try had a different split or settings file. Scores only compare when both are alike.")
    base, _ = model_file(BASE, read_models())
    device, rate = pick_device("auto"), tries[a.number - 1]
    out, copies = pictures.made / f"try-{a.number}", pictures.made / "pictures"
    if out.exists():                     # left by a try that was stopped halfway
        shutil.rmtree(out)
    try:
        pictures.in_yolo_form(copies)
        began = clock()
        learn(base, copies / "data.yaml", out, passes=passes, rate=rate, device=device)
        took = clock() - began
    finally:
        shutil.rmtree(copies, ignore_errors=True)
    score = top_score(out / "results.csv")
    (out / "record.json").write_text(json.dumps({
        "format": "yolo_teach_run", "version": 1, "try": a.number, "passes": passes, "rate": rate,
        "device": device, "minutes": round(took / 60), "score": score, "base": BASE,
        "network_attempts_blocked": offline.attempts(), **same}))
    print(f"Score of try {a.number}: {score:.3f}. Higher is better, 1 is perfect. "
          f"Network attempts blocked: {offline.attempts()} (0 is right).")
    return 0


def finish(a, home):
    """Put one try's model where find_boxes.py looks for it, and print what models.json needs to know."""
    pictures = PictureSet(home)
    out = pictures.made / f"try-{a.number}"
    if load(out / "record.json", "That try's record").get("split_sha256") != pictures.sha256:
        raise Stop("The split was made again after that try, so its model doesn't belong to these pictures.")
    model = out / "weights" / "best.pt"
    if not model.is_file():
        raise Stop("That try left no model.")
    known = offline.load_yolo()(str(model), task="detect").names
    if known != dict(enumerate(pictures.labels)):
        raise Stop("The model knows other labels than the split has.", 3)
    kept = pictures.root.joinpath(*TAUGHT_FOLDER, TAUGHT_FILE)
    os.makedirs(kept.parent, exist_ok=True)
    shutil.copyfile(model, kept)
    print("Kept. The part to add under \"models\" in models.json:")
    print(json.dumps({TAUGHT: {"covers": pictures.covers, "labels": pictures.labels, "file": kept.name,
                               "sha256": sha256_of(kept)}}, indent=1))
    return 0


def main(argv=None, home=None, **for_tests):
    p = argparse.ArgumentParser(description="Teach YOLO26 medium on one set of public volleyball pictures.")
    steps = p.add_subparsers(required=True)
    for name, job, about in (("speed", speed, "say how long all the tries would take"),
                             ("try", one_try, "do one try of the settings file"),
                             ("finish", finish, "keep one try's model for find_boxes.py")):
        step = steps.add_parser(name, help=about)
        step.set_defaults(job=job)
        if job is not speed:
            step.add_argument("number", type=int)
        if job is not finish:
            step.add_argument("--settings", required=True, help="passes and tries (README.md)")
    a = p.parse_args(argv)
    offline.block()
    return exit_code(lambda: a.job(a, (home or Path.home()).resolve(), **for_tests))


if __name__ == "__main__":
    raise SystemExit(main())
