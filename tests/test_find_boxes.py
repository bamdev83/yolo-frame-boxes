# SPDX-License-Identifier: AGPL-3.0-only
"""Made-up data only: drawn pictures, and an untrained model built here."""
import contextlib
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import find_boxes as fb  # noqa: E402
import offline  # noqa: E402

_made = {}


def start(code, *args, **kw):
    """Another Python. The block may already be on in this one, so that name is let through for this moment."""
    with mock.patch.object(offline, "FETCHERS", ()):
        return subprocess.Popen([sys.executable, "-c", code, *map(str, args)], cwd=HERE, text=True, **kw)


def run(code):
    return start(code, stdout=subprocess.PIPE, stderr=subprocess.PIPE).communicate(timeout=300)


def made_up():
    """A folder with a 12-frame drawn video and untrained models, made once for all tests."""
    if not _made:
        _made["keep"] = tempfile.TemporaryDirectory()
        folder = Path(_made["keep"].name)
        import cv2
        import numpy as np
        out = cv2.VideoWriter(str(folder / "drawn.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 192))
        for k in range(12):
            picture = np.full((192, 320, 3), 20 * k, np.uint8)
            out.write(picture)
        out.release()
        YOLO = offline.load_yolo()
        from ultralytics.nn.tasks import DetectionModel
        for name, labels in (("people", None), ("taught", ["hit", "set"])):
            model = YOLO("yolo26n.yaml", task="detect")
            if labels:
                model.model = DetectionModel("yolo26n.yaml", nc=2, verbose=False)
                model.model.names = dict(enumerate(labels))
            else:
                model.model.names = {0: "person", **{k: f"other{k}" for k in range(1, 80)}}
            model.save(str(folder / f"{name}.pt"))
        _made["folder"] = folder
    return _made["folder"]


def quiet(argv):
    err, out = io.StringIO(), io.StringIO()
    with contextlib.redirect_stderr(err), contextlib.redirect_stdout(out):
        code = fb.main([str(a) for a in argv])
    return code, out.getvalue() + err.getvalue()


class Offline(unittest.TestCase):
    def test_every_way_out_is_blocked_and_counted(self):
        said, problems = run("""
import os, socket, subprocess, sys, urllib.request, offline
offline.block(); offline.block()
u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
ways = [lambda: socket.create_connection(("192.0.2.1", 80), 1), lambda: socket.getaddrinfo("example.test", 80),
        lambda: socket.gethostbyname("example.test"), lambda: u.sendto(b"x", ("192.0.2.1", 9)),
        lambda: socket.socket().connect_ex(("192.0.2.1", 80)),
        lambda: urllib.request.urlopen("http://192.0.2.1/", timeout=1),
        lambda: subprocess.run(["python3", "-m", "pip", "install", "x"]), lambda: subprocess.run("curl x", shell=True),
        lambda: os.system("cd /; curl x"), lambda: os.posix_spawn("/usr/bin/curl", ["curl", "x"], {}),
        lambda: subprocess.run([sys.executable, "-c", "1"]), lambda: os.execv("/usr/bin/curl", ["curl", "x"])]
for way in ways:
    before = offline.attempts()
    try:
        way()
    except OSError:
        pass
    assert offline.attempts() > before, ways.index(way)
subprocess.run(["true"], check=True); assert os.system("true") == 0
ours, other = socket.socketpair(); ours.send(b"hello"); assert other.recv(9) == b"hello"
print("ok")
""")
        self.assertEqual(said.strip(), "ok", problems)

    def test_usage_reporting_is_off_once_yolo_is_loaded(self):
        said, problems = run("""
import offline
offline.load_yolo()
from ultralytics import settings
from ultralytics.utils import AUTOINSTALL, ONLINE, SAFE_LOAD
from ultralytics.utils.events import events
print(settings["sync"], events.enabled, ONLINE, AUTOINSTALL, SAFE_LOAD, offline.attempts())
""")
        self.assertEqual(said.split(), ["False", "False", "False", "False", "True", "0"], problems)


class FrameList(unittest.TestCase):
    def test_only_the_exact_form_is_read(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "f.json"
            good = {"format": "frame_list", "version": 1, "frames": [[0, 0.0], [3, 0.1]]}
            path.write_text(json.dumps(good))
            self.assertEqual(fb.read_frames(path), [(0, 0.0), (3, 0.1)])
            for change in ({"extra": 1}, {"version": 2}, {"frames": [[3, 0.1], [0, 0.0]]},
                           {"frames": [[0, 0.1], [1, 0.1]]},
                           {"frames": [[-1, 0.0]]}, {"frames": [[True, 0.0]]}, {"frames": [[0, float("nan")]]},
                           {"frames": [[0]]}, {"frames": None}):
                path.write_text(json.dumps({**good, **change}))
                with self.assertRaises(fb.Stop, msg=str(change)):
                    fb.read_frames(path)


class Run(unittest.TestCase):
    def setUp(self):
        self.made = made_up()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.d = Path(self.temp.name)
        self.frames, self.out = self.d / "frames.json", self.d / "boxes.json"
        self.frames.write_text(json.dumps({"format": "frame_list", "version": 1,
                                           "frames": [[2, 0.2], [3, 0.3], [11, 1.1]]}))
        self.home = self.d / "home"
        folder = (self.home / fb.PICTURES).joinpath(*fb.TAUGHT_FOLDER)
        folder.mkdir(parents=True)
        (folder / "taught.pt").write_bytes((self.made / "taught.pt").read_bytes())
        (self.d / "models").mkdir()
        (self.d / "models" / "people.pt").write_bytes((self.made / "people.pt").read_bytes())
        self.models = {"yolo26m": {"file": "people.pt", "sha256": fb.sha256_of(self.made / "people.pt")},
                       "taught": {"file": "taught.pt", "sha256": fb.sha256_of(folder / "taught.pt"),
                                  "labels": ["hit", "set"], "covers": "acting"}}
        for patch in (mock.patch.object(fb, "HERE", self.d), mock.patch.object(fb, "read_models", lambda: self.models),
                      mock.patch.dict(os.environ, HOME=str(self.home))):
            patch.start()
            self.addCleanup(patch.stop)

    def argv(self, model="yolo26m", *more):
        return ["--video", self.made / "drawn.avi", "--frames", self.frames, "--out", self.out, "--model", model,
                "--device", "cpu", *more]

    def test_a_list_has_the_asked_frames_and_only_the_listed_fields(self):
        for model, labels in (("yolo26m", None), ("taught", ["hit", "set"])):
            code, said = quiet(self.argv(model, "--cutoff", "0.01"))
            self.assertEqual(code, 0, said)
            made = json.loads(self.out.read_text())
            self.assertEqual(set(made), {"format", "version", "model", "model_sha256", "cutoff", "labels",
                                         "network_attempts_blocked", "frames"})
            self.assertEqual([f["t"] for f in made["frames"]], [0.2, 0.3, 1.1])
            self.assertEqual((made["model"], made["labels"], made["network_attempts_blocked"]), (model, labels, 0))
            for f in made["frames"]:
                self.assertEqual(set(f), {"t", "boxes"})
                for b in f["boxes"]:
                    self.assertEqual(set(b), {"x1", "y1", "x2", "y2", "certainty", "label"})
                    self.assertIn(b["label"], labels or [None])
            self.assertEqual(self.out.stat().st_mode & 0o777, 0o600)
            self.assertNotIn("drawn", said)

    def test_one_result_becomes_plain_boxes(self):
        import torch
        boxes = types.SimpleNamespace(xyxyn=torch.tensor([[-0.1, 0.2, 0.5, 1.2]]), conf=torch.tensor([0.75]),
                                      cls=torch.tensor([1.0]))
        self.assertEqual(fb.one_frame(mock.Mock(boxes=boxes), ["hit", "set"]),
                         [{"x1": 0.0, "y1": 0.20000000298023224, "x2": 0.5, "y2": 1.0, "certainty": 0.75,
                           "label": "set"}])
        self.assertIsNone(fb.one_frame(mock.Mock(boxes=boxes), None)[0]["label"])

    def test_the_frames_read_are_the_ones_asked_for(self):
        got = [(t, round(float(p.mean()) / 20)) for t, p in fb.frames_of(self.made / "drawn.avi", [(2, 0.2), (7, 0.7)])]
        self.assertEqual(got, [(0.2, 2), (0.7, 7)])

    def test_it_stops_on_a_changed_model_a_missing_frame_and_a_bad_video(self):
        self.models["yolo26m"]["sha256"] = "0" * 64
        self.assertEqual(quiet(self.argv())[0], 3)
        self.models["yolo26m"]["sha256"] = fb.sha256_of(self.made / "people.pt")
        self.frames.write_text(json.dumps({"format": "frame_list", "version": 1, "frames": [[50, 5.0]]}))
        self.assertEqual(quiet(self.argv())[0], 4)
        argv = self.argv()
        argv[1] = self.d / "secret-name.avi"
        code, said = quiet(argv)
        self.assertEqual(code, 4)
        self.assertNotIn("secret-name", said)
        self.assertEqual(quiet(self.argv("yolo26m", "--cutoff", "1"))[0], 2)
        self.assertFalse(self.out.exists())

    def test_the_taught_model_is_never_used_after_signs_of_children(self):
        (self.home / fb.PICTURES / "refused.json").write_text("{}")
        self.assertEqual(quiet(self.argv("taught"))[0], 6)
        self.assertFalse(self.out.exists())

    def test_a_model_file_that_would_run_code_is_refused(self):
        import torch

        class Bad:
            def __reduce__(self):
                return (os.mkdir, (str(Path(tempfile.gettempdir()) / "ran-code"),))
        path = self.d / "models" / "people.pt"
        torch.save({"model": Bad()}, path)
        self.models["yolo26m"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertNotEqual(quiet(self.argv())[0], 0)
        self.assertFalse((Path(tempfile.gettempdir()) / "ran-code").exists())

    def test_it_ends_and_deletes_both_lists_when_its_parent_ends(self):
        self.out.write_text("half a list")
        code = ("import sys, time, find_boxes as fb\n"
                "fb.stop_with_parent(sys.argv[1:])\ntime.sleep(60)\n")
        child = start(code, self.out, self.frames, stdin=subprocess.PIPE)
        self.assertIsNone(child.poll())
        child.stdin.close()                             # what the system does when the parent is killed
        self.assertEqual(child.wait(30), 7)
        self.assertFalse(self.out.exists() or self.frames.exists())

    def test_a_run_ends_normally_while_the_program_that_started_it_is_still_there(self):
        code = ("import sys, time, find_boxes as fb\n"
                "fb.stop_with_parent(sys.argv[1:])\ntime.sleep(1)\n")       # the wait has begun
        child = start(code, self.out, self.frames, stdin=subprocess.PIPE)
        self.addCleanup(child.stdin.close)
        self.assertEqual(child.wait(30), 0)
        self.assertTrue(self.frames.exists())


class Files(unittest.TestCase):
    def test_every_published_model_has_an_address_and_a_fingerprint(self):
        models = fb.read_models()
        self.assertEqual(set(models) - {"taught"}, {"yolo26m", "yolo26l"})
        for name, m in models.items():
            self.assertRegex(m["sha256"], "^[0-9a-f]{64}$")
            if name != "taught":
                self.assertTrue(m["url"].startswith("https://github.com/ultralytics/assets/releases/download/"))

    def test_the_lock_has_a_hash_for_every_package(self):
        lock = (HERE / "requirements.txt").read_text()
        packages = [x for x in lock.splitlines() if "==" in x and not x.lstrip().startswith("#")]
        self.assertTrue(packages and all(x.endswith("\\") for x in packages))
        self.assertGreaterEqual(lock.count("--hash=sha256:"), len(packages))
        self.assertNotIn("ultralytics-platform==", lock)


if __name__ == "__main__":
    unittest.main()
