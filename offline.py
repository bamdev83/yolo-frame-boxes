# SPDX-License-Identifier: AGPL-3.0-only
"""Keeps a run offline, and loads YOLO only after that is so.

`block()` adds an audit hook: Python calls it before every connection, host-name lookup and network send. The hook
counts the attempt and stops it. It can't be taken off again, so it holds until the process ends. Starting pip, uv,
curl, wget or a second Python counts as an attempt too. What happens inside compiled code stays out of its sight.

`load_yolo()` turns the block on first, sets the maker's own offline switches, imports the package, and turns its
usage reporting off (`sync=False`). It stops if reporting is still on.
"""
import os
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SWITCHES = {
    "YOLO_OFFLINE": "True",
    "YOLO_AUTOINSTALL": "False",         # never install a package during a run
    "YOLO_VERBOSE": "False",
    "ULTRALYTICS_SAFE_LOAD": "True",     # a model file can hold numbers and known parts, never code to run
    "HF_HUB_OFFLINE": "1",
}
NETWORK_EVENTS = {"socket.connect", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyaddr",
                  "socket.getnameinfo", "socket.sendto", "socket.sendmsg"}
STARTS = {"subprocess.Popen": 1, "os.posix_spawn": 1, "os.exec": 1, "os.system": 0}    # where the command is
FETCHERS = ("pip", "uv", "curl", "wget", "python")


class Blocked(OSError):
    pass


class _Block:
    on = False
    attempts = 0


def _hook(event, args):
    if event in NETWORK_EVENTS:
        sock = args[0] if args else None
        if isinstance(sock, socket.socket) and sock.family == getattr(socket, "AF_UNIX", None):
            return                       # stays on this computer
    elif event in STARTS:
        command = args[STARTS[event]]
        parts = [args[0], *(command if isinstance(command, (list, tuple)) else [command])]
        words = " ".join(os.fsdecode(w) for w in parts if isinstance(w, (str, bytes, os.PathLike))).split()
        if not any(os.path.basename(w).startswith(FETCHERS) for w in words):
            return
    else:
        return
    _Block.attempts += 1
    raise Blocked("This run is offline.")


def block():
    if not _Block.on:
        sys.addaudithook(_hook)
        _Block.on = True


def attempts():
    return _Block.attempts


def load_yolo():
    """The YOLO class, with the network blocked and usage reporting off."""
    block()
    config = HERE / ".yolo-config"       # not the user's own settings folder
    config.mkdir(exist_ok=True)
    os.environ.update(SWITCHES, YOLO_CONFIG_DIR=str(config))
    from ultralytics import YOLO, settings
    from ultralytics.utils import LOGGER
    from ultralytics.utils.events import events
    settings.update({"sync": False})
    events.enabled = False
    LOGGER.setLevel("ERROR")             # its messages name local files
    if settings["sync"] is not False or events.enabled:
        raise RuntimeError("Usage reporting is on.")
    return YOLO
