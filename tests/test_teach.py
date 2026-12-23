# SPDX-License-Identifier: AGPL-3.0-only
"""Made-up data only: drawn rectangles, and a stand-in for the teaching itself (one short real run at the end)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import find_boxes as fb  # noqa: E402
import teach  # noqa: E402

LABELS = ["hit", "set"]
DOWNLOAD = "a" * 64
SETTINGS = {"passes": 2, "tries": [1.0, 0.5]}


def left_edge(n):
    return 8 * n % 100


def draw_pictures(root):
    """Twelve pictures to teach on and four to check on, all grey with one coloured block, as README.md describes."""
    from PIL import Image
    index = dict(format="public_picture_split", version=1, zip_sha256=DOWNLOAD, covers="acting", labels=LABELS,
                 label_files={}, pictures=[])
    for side, purpose, match, last in (("valid", "check", 2, 4), ("train", "teach", 1, 12)):
        place, numbers = root / "split" / side, range(1, last + 1)
        os.makedirs(place)
        for n in numbers:
            canvas = Image.new("RGB", (160, 96), "grey")
            canvas.paste("blue" if n % 2 else "red", (left_edge(n), 30, left_edge(n) + 30, 80))
            canvas.save(place / f"{n:06d}.jpg")
        index["pictures"] += [dict(match=match, part=purpose, sha256=fb.sha256_of(p), file=f"{side}/{p.name}")
                              for p in sorted(place.glob("*.jpg"))]
        labels = place / teach.COCO_NAME
        labels.write_text(json.dumps(dict(
            images=[dict(id=n, width=160, height=96, file_name=f"{n:06d}.jpg") for n in numbers],
            annotations=[dict(image_id=n, bbox=[left_edge(n), 30, 30, 50], category_id=n % 2, id=n) for n in numbers],
            categories=[dict(id=0, name="hit"), dict(id=1, name="set")])))
        index["label_files"][side] = fb.sha256_of(labels)
    (root / "split" / "split.json").write_text(json.dumps(index))
    (root / "looked.json").write_text(json.dumps(dict(signs_of_children=False, zip_sha256=DOWNLOAD)))


def stand_in(base, pictures_yaml, out, *, passes, rate, device):
    stand_in.calls.append((passes, rate, len(list((pictures_yaml.parent / "images" / "train").iterdir()))))
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "weights" / "best.pt").write_bytes(b"made up")
    (out / "results.csv").write_text(f"epoch,{teach.SCORE_COLUMN}\n1,0.25\n2,0.5\n3,0.4\n")


class Teach(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.home = Path(self.temp.name).resolve()
        self.root = self.home / fb.PICTURES
        self.root.mkdir()
        draw_pictures(self.root)
        self.settings = self.home / "settings.json"
        self.settings.write_text(json.dumps(SETTINGS))
        stand_in.calls = []
        patch = mock.patch.object(teach, "model_file", lambda name, models: (Path("base.pt"), {}))
        patch.start()
        self.addCleanup(patch.stop)

    def go(self, *argv, **parts):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = teach.main([str(a) for a in argv], self.home, **parts)
        return code, out.getvalue() + err.getvalue()

    def run_try(self, n=1):
        return self.go("try", n, "--settings", self.settings, learn=stand_in)

    def speed(self, *times):
        times = iter(times)
        return self.go("speed", "--settings", self.settings, learn=stand_in, clock=lambda: next(times))

    def test_a_try_uses_the_settings_and_leaves_no_copy_of_the_pictures(self):
        code, said = self.run_try(2)
        self.assertEqual(code, 0, said)
        self.assertIn("0.500", said)
        self.assertEqual(stand_in.calls, [(2, 0.5, 12)])
        record = json.loads((self.root / "runs/yolo/try-2/record.json").read_text())
        self.assertEqual((record["score"], record["rate"], record["passes"]), (0.5, 0.5, 2))
        self.assertEqual(record["split_sha256"], fb.sha256_of(self.root / "split/split.json"))
        self.assertEqual(record["settings_sha256"], fb.sha256_of(self.settings))
        self.assertEqual([p.name for p in (self.root / "runs/yolo").iterdir()], ["try-2"])
        self.assertNotEqual(self.run_try(2)[0], 0)                 # each try once
        self.settings.write_text(json.dumps({**SETTINGS, "passes": 3}))
        self.assertIn("different split or settings", self.run_try(1)[1])

    def test_only_the_real_public_picture_folder_is_used(self):
        (self.root / "runs/yolo/taught").mkdir(parents=True)
        for place in (*(self.root / p for p in ("split", "runs", "runs/yolo", "runs/yolo/taught")), self.root):
            place.rename(self.home / "elsewhere")
            os.symlink(self.home / "elsewhere", place)
            code, said = self.run_try()
            self.assertEqual(code, 2)
            self.assertIn("link to another place", said)
            place.unlink()
            (self.home / "elsewhere").rename(place)
        os.symlink(self.settings, self.root / "split/train/000099.jpg")
        self.assertIn("link inside", self.run_try()[1])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            teach.main(["try", "1", "--settings", "s.json", "--pictures", str(self.home)], self.home)
        self.assertEqual(stand_in.calls, [])

    def test_signs_of_children_stop_everything(self):
        (self.root / "refused.json").write_text("{}")
        self.assertEqual(self.run_try()[0], 6)
        self.assertEqual(self.speed()[0], 6)
        self.assertEqual(self.go("finish", 1)[0], 6)
        self.assertEqual(stand_in.calls, [])

    def test_somebody_must_have_looked_at_these_very_pictures(self):
        looked = self.root / "looked.json"
        for record in ({"zip_sha256": "b" * 64, "signs_of_children": False}, {"zip_sha256": "a" * 64}, None):
            looked.unlink()
            if record:
                looked.write_text(json.dumps(record))
            self.assertIn("a person has to look", self.run_try()[1])
            looked.touch()
        self.assertEqual(stand_in.calls, [])

    def test_a_changed_or_stray_picture_or_a_shared_match_is_refused(self):
        picture = self.root / "split/train/000001.jpg"
        before = picture.read_bytes()
        picture.write_bytes(before + b"x")
        self.assertIn("new or changed", self.run_try()[1])
        picture.write_bytes(before)
        (self.root / "split/train/stray.jpg").write_bytes(before)
        self.assertIn("new or changed", self.run_try()[1])
        (self.root / "split/train/stray.jpg").unlink()
        picture.unlink()
        self.assertIn("lacks a file", self.run_try()[1])
        picture.write_bytes(before)
        path = self.root / "split/split.json"
        split = json.loads(path.read_text())
        split["pictures"][0]["match"] = 1       # one to check on
        path.write_text(json.dumps(split))
        self.assertIn("for teaching and for checking", self.run_try()[1])
        self.assertEqual(stand_in.calls, [])

    def test_the_speed_check_measures_two_samples(self):
        code, said = self.speed(0, 100, 100, 220)
        self.assertEqual((code, stand_in.calls), (0, [(1, 1.0, 6), (1, 1.0, 12)]), said)
        self.assertEqual(self.speed(0, 100, 100, 100000)[0], 3)
        self.assertIn("wasn't slower", self.speed(0, 100, 100, 150)[1])
        self.assertEqual(list((self.root / "runs/yolo").iterdir()), [])
        # 40 pictures in 90 s and 120 in 170 s: 1 s each, and 50 s to start
        self.assertAlmostEqual(teach.hours_for([(40, 90), (120, 170)], 12000), 12050 / 3600)

    def test_labels_are_written_in_yolos_form(self):
        self.assertEqual(teach.yolo_row(1, (10, 20, 30, 40), 100, 200), "1 0.250000 0.200000 0.300000 0.200000")
        pictures = teach.PictureSet(self.home)
        self.assertEqual(pictures.in_yolo_form(self.home / "laid"), 12)
        self.assertEqual((self.home / "laid/labels/train/000001.txt").read_text(),
                         "1 0.143750 0.572917 0.187500 0.520833")
        self.assertEqual(pictures.in_yolo_form(self.home / "laid", every=3), 4)
        self.assertEqual(len(list((self.home / "laid/images/train").iterdir())), 4)

    def test_a_run_without_a_score_isnt_kept(self):
        table = self.home / "results.csv"
        for text in ("", "epoch\n1\n", f"{teach.SCORE_COLUMN}\n", f"{teach.SCORE_COLUMN}\nnan\n"):
            table.write_text(text)
            with self.assertRaises(fb.Stop):
                teach.top_score(table)

    def test_bad_settings_are_refused(self):
        for bad in ({"passes": 0, "tries": [1]}, {"passes": 1, "tries": []},
                    {"passes": 1, "tries": [0]}, {"passes": True, "tries": [1]}, []):
            self.settings.write_text(json.dumps(bad))
            self.assertEqual(self.run_try()[0], 2, bad)


class RealRun(unittest.TestCase):
    """A very small real run: an untrained model, 12 drawn pictures, one pass."""

    def test_teach_finish_and_find(self):
        import offline
        from tests.test_find_boxes import made_up
        with tempfile.TemporaryDirectory() as d:
            home = Path(d).resolve()
            root = home / fb.PICTURES
            root.mkdir()
            draw_pictures(root)
            settings = home / "settings.json"
            settings.write_text(json.dumps({"passes": 1, "tries": [1.0, 0.5]}))
            base = made_up() / "people.pt"
            rates = []
            real = teach.learn

            def small(*args, **kw):
                offline.load_yolo()
                from ultralytics.models.yolo.detect import DetectionTrainer
                build = DetectionTrainer.build_optimizer

                def spy(self, *a, **k):
                    made = build(self, *a, **k)
                    rates.append((made, [g["lr"] for g in made.param_groups]))
                    return made
                with mock.patch.object(DetectionTrainer, "build_optimizer", spy):
                    return real(*args, **kw)
            out = io.StringIO()
            with mock.patch.object(teach, "model_file", lambda *a: (base, {})), \
                    mock.patch.object(teach, "pick_device", lambda asked: "cpu"), contextlib.redirect_stdout(out):
                self.assertEqual(teach.main(["try", "2", "--settings", str(settings)], home, learn=small), 0)
                self.assertEqual(teach.main(["finish", "2"], home), 0)
            made, before = rates[0]
            self.assertEqual([g["initial_lr"] for g in made.param_groups], [x * 0.5 for x in before])
            said = out.getvalue()
            self.assertIn("blocked: 0", said)
            entry = json.loads(said[said.index("{"):])["taught"]
            self.assertEqual((entry["labels"], entry["covers"]), (LABELS, "acting"))
            path, _ = fb.model_file("taught", {"taught": entry}, home)
            self.assertTrue(path.is_relative_to(root))


if __name__ == "__main__":
    unittest.main()
