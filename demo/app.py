"""The earlier, simpler demo. Run: python -m demo.app

Everything shown is computed live on this computer.
"""
import base64
import functools
import io
import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
from PIL import Image

from part2_priority import codec
from shared import config
from part1_find_water import ground
from part4_compare import jpeg_baseline
from part3_protocol import protocol
from shared.load_data import find_pairs, load_pair, read_label, to_codes
from shared.metrics import count_pixels, scores
from part2_priority.priority import importance

PORT = 8123
# land, correct water, false alarm, missed water, unlabelled
COLOURS = np.array([[232, 230, 224], [26, 98, 163], [224, 150, 30],
                    [190, 38, 62], [176, 176, 172]], "uint8")


@functools.lru_cache
def catalogue():
    pairs = {}
    for split in ("test", "bolivia"):
        for name, radar, label in find_pairs(config.REAL_DIR / split):
            pairs[name] = (radar, label)
    if not pairs:
        for name, radar, label in find_pairs(config.PRACTICE_DIR):
            pairs[name] = (radar, label)
    return pairs


@functools.lru_cache(maxsize=64)
def scene(name):
    vv, vh, label = load_pair(*catalogue()[name])
    label = np.where(np.isfinite(vv) & np.isfinite(vh), label, -1)
    return to_codes(vv, vh), label


@functools.lru_cache
def scene_list():
    """Every image with the share of water in its true map."""
    out = []
    for name, (_, label_path) in catalogue().items():
        label = read_label(label_path)
        known = max((label >= 0).sum(), 1)
        out.append([name, round(100 * float((label == 1).sum() / known))])
    return out


def png(array):
    f = io.BytesIO()
    Image.fromarray(array.astype("uint8")).save(f, "PNG")
    return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode()


def grey(image):
    # float first: 8-bit numbers would wrap round and turn black into white
    return png(np.clip((image[0].astype("float32") - 40) * 1.28, 0, 255))


def heat(values, top=None):
    """Dark = unimportant, bright yellow = important."""
    v = np.sqrt(values / (top or max(values.max(), 1e-9)))[..., None]
    stops = np.array([[24, 38, 58], [40, 98, 128], [244, 200, 66]], float)
    low = stops[0] + (stops[1] - stops[0]) * np.minimum(v * 2, 1)
    out = low + (stops[2] - stops[1]) * np.maximum(v * 2 - 1, 0)
    return png(codec.enlarge(out.transpose(2, 0, 1), 8).transpose(1, 2, 0))


def compare_map(water, label):
    kind = np.zeros(label.shape, int)
    kind[water & (label == 1)] = 1
    kind[water & (label == 0)] = 2
    kind[~water & (label == 1)] = 3
    kind[label == -1] = 4
    return png(COLOURS[kind])


def overview(name):
    codes, label = scene(name)
    layers = codec.encode(codes)
    damage, _ = importance(codes, layers)
    best = ground.water_map(codes.astype("float32"),
                            np.full((config.GRID, config.GRID), codec.LEVELS - 1))
    return {"radar": grey(codes), "heat": heat(damage[0]),
            "truth": compare_map(label == 1, label),
            "ceiling": scores(count_pixels(best, label))["iou"]}


def run(name, method, budget, snr, seed):
    codes, label = scene(name)
    rng = np.random.default_rng(seed)
    if method == "jpeg":
        image, used, mode, ok = jpeg_baseline.send(codes, budget, snr, rng)
        levels = np.full((config.GRID, config.GRID), codec.LEVELS - 1)
        flow, sharp = [(mode, bool(a)) for a in ok], None
    else:
        r = protocol.send(codes, method, budget, snr, rng)
        image, levels, used = r.image, r.level_map, r.symbols
        flow = r.flow
        sharp = np.bincount(levels.astype(int).ravel(), minlength=codec.LEVELS).tolist()
    water = ground.water_map(image, levels)
    s = scores(count_pixels(water, label))
    return {"image": grey(image), "map": compare_map(water, label),
            "levels": None if sharp is None else heat(levels.astype(float) ** 2, (codec.LEVELS - 1) ** 2),
            "sharp": sharp, "used": int(used), "flow": flow,
            **{k: None if v != v else round(v, 4) for k, v in s.items()}}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                return self.reply((config.ROOT / "demo" / "demo.html").read_bytes(),
                                  "text/html; charset=utf-8")
            if url.path == "/api/scenes":
                data = scene_list()
            elif url.path == "/api/scene":
                data = overview(q["name"])
            elif url.path == "/api/run":
                snr = None if q["snr"] == "perfect" else float(q["snr"])
                data = run(q["name"], q["method"], int(q["budget"]), snr,
                           int(q["seed"]))
            else:
                return self.reply(b"Not found", "text/plain", 404)
            self.reply(json.dumps(data).encode(), "application/json")
        except (KeyError, ValueError) as error:
            self.reply(json.dumps({"error": str(error)}).encode(),
                       "application/json", 400)

    def reply(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    if not catalogue():
        raise SystemExit("No images found. Run python download_data.py first.")
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    address = f"http://127.0.0.1:{PORT}"
    print(f"Demo running at {address}\nKeep this window open. Close it to stop.")
    threading.Timer(1, webbrowser.open, [address]).start()
    server.serve_forever()
