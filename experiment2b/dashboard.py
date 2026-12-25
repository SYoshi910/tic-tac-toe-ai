"""Read-only local dashboard. Run python -m experiment2b.dashboard runs/2b-full."""
import argparse
import csv
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
from urllib.parse import parse_qs, urlsplit

from .game import Game
from .minimax import solver
from .network import Network
from .split import FILE, load

WEB = Path(__file__).with_name("web")
POOLS = ("training", "validation")


def read_metrics(path):
    # Windows must allow the trainer to replace metrics.csv while we read it.
    if os.name != "nt":
        return path.read_text(encoding="utf-8")
    import ctypes
    import msvcrt
    from ctypes import wintypes
    open_file = ctypes.WinDLL("kernel32", use_last_error=True).CreateFileW
    open_file.argtypes = (wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                          ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p)
    open_file.restype = wintypes.HANDLE
    handle = open_file(str(path), 0x80000000, 7, None, 3, 0, None)
    if handle == ctypes.c_void_p(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    with os.fdopen(msvcrt.open_osfhandle(handle, os.O_RDONLY), encoding="utf-8") as f:
        return f.read()


@lru_cache(maxsize=8)
def network(path):
    return Network.load(path)


@lru_cache(maxsize=8)
def optimal(config):
    return solver(config)


class Dashboard:
    def __init__(self, root):
        self.root = root
        self.settings = json.loads((root / "settings.json").read_text(encoding="utf-8"))
        if self.settings["split_sha256"] != hashlib.sha256(FILE.read_bytes()).hexdigest():
            raise ValueError("Run and local split do not match")
        self.members = {"".join(map(str, c)): name for c, name in load().items() if name in POOLS}

    def checkpoints(self):
        return sorted(int(p.name[-6:]) for p in self.root.glob("checkpoint_" + "[0-9]" * 6)
                      if all((p / f).is_file() for f in ("A.npz", "B.npz", "state.json")))

    def summary(self):
        path = self.root / "metrics.csv"
        candidates = list(self.root.glob("metrics-*.csv"))
        if path.exists():
            candidates.append(path)
        text = read_metrics(max(candidates, key=lambda p: p.stat().st_mtime_ns)) if candidates else ""
        rows = []
        for row in csv.DictReader(text.splitlines()):
            if row["dataset"] in POOLS:
                rows.append({k: v if k in ("model", "mode", "dataset", "condition")
                             else float(v) if v else None for k, v in row.items()})
        return dict(rows=rows, checkpoints=self.checkpoints(), settings=self.settings,
                    run=self.root.name, initial=max(c for c in self.members if c.endswith("0")))

    def position(self, config, model, step, moves="", sample=""):
        if sample:
            if sample not in POOLS:
                raise ValueError("Invalid pool")
            config = random.choice([c for c, pool in self.members.items() if pool == sample])
        if config not in self.members:
            raise ValueError("Enable at least one line" if config[:8] == "00000000"
                             else "Test configuration locked")
        if model not in ("A", "B") or step not in self.checkpoints():
            raise ValueError("Checkpoint unavailable")
        game = Game(tuple(map(int, config)))
        for cell in moves:
            if cell not in "012345678" or not game.play(*divmod(int(cell), 3)):
                raise ValueError("Illegal move history")
        scores, best, pick = {}, [], None
        if game.result is None:
            net = network(self.root / f"checkpoint_{step:06d}" / f"{model}.npz")
            values = optimal(game.config)(game.board, game.turn)
            best = [i for i in values if values[i] == max(values.values())]
            for i in values:
                board = game.board.copy()
                board.flat[i] = game.turn
                scores[i] = net.predict(net.state(board, game.turn, game.config))
            pick = random.choice([i for i, s in scores.items() if s == max(scores.values())])
        return dict(config=config, dataset=self.members[config], scores=scores, pick=pick,
                    best=best, board=game.board.flatten().tolist(), turn=game.turn,
                    result=game.result, lines=game.lines)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlsplit(self.path)
        try:
            if self.headers.get("Host", "").split(":")[0] not in ("localhost", "127.0.0.1"):
                return self.send_error(403)
            if url.path in ("/", "/app.js", "/style.css"):
                name, mime = {"/": ("index.html", "text/html"),
                              "/app.js": ("app.js", "text/javascript"),
                              "/style.css": ("style.css", "text/css")}[url.path]
                return self.reply((WEB / name).read_bytes(), mime)
            if url.path == "/summary":
                data = self.server.app.summary()
            elif url.path == "/position":
                q = dict((k, v[0]) for k, v in parse_qs(url.query).items())
                data = self.server.app.position(q["config"], q["model"], int(q["step"]),
                                                q.get("moves", ""), q.get("sample", ""))
            else:
                return self.send_error(404)
            self.reply(json.dumps(data, allow_nan=False).encode())
        except (KeyError, ValueError, OSError, FloatingPointError) as error:
            self.reply(json.dumps({"error": str(error)}).encode(), status=400)

    def reply(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    app = Dashboard(args.run)
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.app = app
        print(f"Dashboard at http://127.0.0.1:{args.port}/  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
