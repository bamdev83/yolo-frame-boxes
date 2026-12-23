# yolo-frame-boxes

Two small scripts around [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics). One finds people in chosen
frames of a video and writes a plain list of boxes. The other teaches the medium model on one public set of volleyball
pictures. For testing, on one computer, offline.

Licence: AGPL-3.0 ([LICENSE](LICENSE)). YOLO26 and its published model files are by Ultralytics, also AGPL-3.0. This
project isn't connected to Ultralytics.

## Set up

On an Apple computer with an Apple chip, macOS 15 or later, and Python 3.12. This part needs the internet.

1. `python3.12 -m venv .venv`
2. `.venv/bin/pip install --require-hashes --no-deps --only-binary :all: -r requirements.txt`: the list already holds every package needed
3. `mkdir -p models`
4. `curl -L -o models/yolo26m.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26m.pt`
5. `curl -L -o models/yolo26l.pt https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26l.pt`
6. `.venv/bin/python -m unittest discover tests`: the last line says "OK".

Every run checks its model file against `models.json` first. Those fingerprints were worked out from the files at the
addresses above on Dec 23, 2026.

## Find boxes

`.venv/bin/python find_boxes.py --video VIDEO --frames FRAMES.json --out BOXES.json --model yolo26m`

- `--model`: `yolo26m`, `yolo26l`, or `taught` (once `models.json` has it)
- `--cutoff`: leave out boxes less certain than this (default 0.25, the maker's own)
- `--device cpu`: don't use the graphics chip
- `--stop-with-parent`: for a program that starts this one. When that program ends, both lists are deleted.

The frame list, with each frame's number in the video (from 0) and its time in seconds:

```json
{"format": "frame_list", "version": 1, "frames": [[0, 0.0], [30, 1.001]]}
```

The box list. Corners are fractions of the picture, from the top left. `label` is null for the published models, which
report people only.

```json
{"format": "box_list", "version": 1, "model": "yolo26m", "model_sha256": "...", "cutoff": 0.25, "labels": null,
 "network_attempts_blocked": 0,
 "frames": [{"t": 0.0, "boxes": [{"x1": 0.1, "y1": 0.2, "x2": 0.2, "y2": 0.6, "certainty": 0.9, "label": null}]}]}
```

It saves no picture, and never prints a file name. Exit codes: 0 done, 2 a wrong input, 3 the model file, 4 the video,
6 refused, 7 the program that started it ended, 1 anything else.

## Teach

The pictures are in `~/public-volleyball-pictures/`, already split. No other folder is accepted.

- `split/split.json`: `format` "public_picture_split", `version` 1, `labels`, `covers` ("acting" when the boxes are only
  around whoever plays the ball, or "everyone"), `zip_sha256`, `pictures` (each `file`, `sha256`, `part`, `match`) and `label_files`
- `split/train/` and `split/valid/`: the pictures, each with a COCO label file `_annotations.coco.json`
- `looked.json`: a person looked at a sample and saw no children. Without it, nothing is taught.
- `refused.json`: signs of children were seen. If it exists, nothing is taught and the taught model isn't used.

The settings file holds `passes` and `tries`, for example `{"passes": 12, "tries": [1.0, 0.5, 2.0]}`. Each try
multiplies the learning rate YOLO picks by itself. Everything else is the maker's default.

1. `.venv/bin/python teach.py speed --settings SETTINGS.json`: how long all the tries would take
2. `.venv/bin/python teach.py try 1 --settings SETTINGS.json`, then 2 and 3: a score for each
3. `.venv/bin/python teach.py finish N`, with the best one: prints the entry to add to `models.json`

Everything it makes is in `~/public-volleyball-pictures/runs/yolo/`. Deleting the picture folder deletes it all.

Picture credit: "volleyball-action-recognition" by vbanalyzer, Roboflow Universe, 2025,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
https://universe.roboflow.com/vbanalyzer/volleyball-action-recognition-k6tqv. No picture from it is in this project.

## Offline

`offline.py` blocks the network before YOLO loads, and counts every attempt. YOLO's usage reporting is off
(`sync=False`), and so is its habit of installing missing packages. Model files load with `weights_only=True`, so they
can't run code. The block covers Python code, and the usual ways to start pip, curl or a second Python. What happens
inside compiled code stays out of its sight.
