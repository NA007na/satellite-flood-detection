"""The pipeline dashboard. Run:

    python -m demo.pipeline

It calls the existing detector, codec, priority, protocol, channel and U-Net.
Values marked "Computed now" come from those calls while you watch. Values
marked "Stored test result" are read from results/*.csv.
"""
import argparse
import functools
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

from demo import trace
from demo.app import compare_map, grey, png, scene, scene_list
from part1_find_water import ground
from part1_find_water.detect_water import detect_water
from part2_priority import codec
from part2_priority.priority import importance
from part3_protocol import channel, protocol
from part4_compare import experiment, summarize
from shared import config
from shared.load_data import codes_to_db
from shared.metrics import count_pixels, scores

PORT = 8124
BUDGETS = experiment.BUDGETS
SHOWN_METHODS = {
    "priority": "Ours: adaptive quality, adaptive modulation",
    "priority_16qam": "Adaptive quality, 16-QAM only",
    "priority_qpsk": "Adaptive quality, QPSK only",
    "equal": "Uniform quality, adaptive modulation",
    "equal_16qam": "Base paper's rule: uniform quality, 16-QAM",
}


def clean(x):
    """NaN is not valid JSON. It means 'cannot be scored' here."""
    return None if x != x else round(float(x), 4)


def score(water, label):
    return {k: clean(v) for k, v in scores(count_pixels(water, label)).items()}


def psnr(image, codes):
    error = float(((image - codes.astype("float32")) ** 2).mean())
    return round(float(10 * np.log10(255 ** 2 / max(error, 1e-9))), 2)


def water_png(water):
    return png(np.array([[232, 230, 224], [26, 98, 163]], "uint8")[water.astype(int)])


@functools.lru_cache
def info():
    table = {}
    for name, (snr, loss) in channel._loss_table().items():
        table[name] = [[float(a), float(b)] for a, b in zip(snr, loss)]
    rng = np.random.default_rng(0)
    power = channel.fading_power(200000, rng)
    counts, edges = np.histogram(10 * np.log10(power), bins=np.arange(-30, 11, 1.0))
    return {
        "methods": SHOWN_METHODS, "budgets": BUDGETS, "sizes": config.SIZES,
        "k": config.RICIAN_K, "grid": config.GRID, "patch": config.PATCH,
        "payload": config.PAYLOAD_BITS, "header": config.HEADER_BITS,
        "rate": config.CODE_RATE, "texture_weight": config.TEXTURE_WEIGHT,
        "source_values": config.IMAGE ** 2 * 2,
        "modes": {m: {"bits": b, "copies": c, "symbols": channel.symbols_per_packet(m)}
                  for m, (b, c) in channel.MODES.items()},
        "loss_table": table,
        "fading": {"start": float(edges[0]), "share": (counts / len(power)).tolist(),
                   "below_minus_10": clean((power < 0.1).mean())},
    }


@functools.lru_cache(maxsize=32)
def parts(name):
    """Everything about an image that does not depend on the radio link."""
    codes, label = scene(name)
    layers = codec.encode(codes)
    damage, water = importance(codes, layers)
    texture = importance(codes, layers, "texture")[0] * config.TEXTURE_WEIGHT
    texture[-1] = damage[-1]                    # full detail: texture only
    _, threshold = detect_water(codes_to_db(codes[0]))
    return codes, label, layers, damage, damage - texture, water, threshold


def at_level(layers, level, received=None):
    """The image if nothing above this level is used."""
    got = (np.ones((codec.LEVELS, config.GRID, config.GRID), bool)
           if received is None else received.copy())
    got[level + 1:] = False
    return codec.decode(layers, got)


@functools.lru_cache(maxsize=16)
def scene_view(name):
    codes, label, layers, damage, changed, water, threshold = parts(name)
    bits = codec.unit_bits(layers).sum((1, 2))
    levels = []
    for level in range(codec.LEVELS):
        image, _ = at_level(layers, level)
        levels.append({"image": grey(image), "bits": int(bits[:level + 1].sum()),
                       "psnr": psnr(image, codes)})
    full = np.full((config.GRID, config.GRID), codec.LEVELS - 1)
    best = ground.water_map(codes.astype("float32"), full)
    return {
        "name": name, "vv": grey(codes), "vh": grey(codes[1:]),
        "truth": compare_map(label == 1, label), "onboard": water_png(water),
        "threshold": round(threshold, 2), "onboard_score": score(water, label),
        "importance": np.round(damage[0], 1).tolist(),
        "changed": np.rint(changed[0]).astype(int).tolist(),
        "texture_share": clean(1 - float(changed[0].sum() / max(damage[0].sum(), 1e-9))),
        "levels": levels, "best_map": compare_map(best, label),
        "best": score(best, label),
        "all_land": clean(float((label == 0).sum() / max((label >= 0).sum(), 1))),
        "water_percent": clean(100 * float((label == 1).sum()
                                           / max((label >= 0).sum(), 1))),
    }


def patch_view(name, number):
    """One patch at all six levels, with the decision the detector would make."""
    codes, _, layers, damage, changed, water, threshold = parts(name)
    row, col = divmod(number, config.GRID)
    s = config.PATCH
    cut = np.s_[row * s:(row + 1) * s, col * s:(col + 1) * s]
    unit = codec.unit_bits(layers)[:, row, col]
    out = []
    for level in range(codec.LEVELS):
        image, _ = at_level(layers, level)
        seen = codes_to_db(image[0]) < threshold
        out.append({"image": grey(image[0][cut][None]), "water": water_png(seen[cut]),
                    "changed": int(round(float(changed[level, row, col]))),
                    "score": round(float(damage[level, row, col]), 1),
                    "bits": int(unit[level])})
    rank = int((damage[0] > damage[0, row, col]).sum()) + 1
    return {"levels": out, "row": row, "col": col, "rank": rank,
            "original": grey(codes[0][cut][None]), "reference": water_png(water[cut])}


def run_view(name, method, budget, snr, seed):
    codes, label, *_ = parts(name)
    clock = [time.perf_counter()]

    def lap():
        clock.append(time.perf_counter())
        return round(1000 * (clock[-1] - clock[-2]))

    result, t = trace.send_recorded(codes, method, budget, snr, seed)
    times = {"send": lap()}
    water = ground.water_map(result.image, result.level_map)
    times["unet"] = lap()
    steps = []
    for level in range(codec.LEVELS):
        image, level_map = at_level(t["layers"], level, t["received"])
        steps.append({"image": grey(image), "psnr": psnr(image, codes),
                      "iou": score(ground.water_map(image, level_map), label)["iou"]})
    uniform = trace.send(codes, "equal", budget, snr, seed)
    adaptive = trace.send(codes, "priority", budget, snr, seed)
    expected = {} if snr is None else {
        m: round(channel.average_loss(m, snr, config.RICIAN_K), 4)
        for m in channel.MODES}
    return {
        "method": method, "snr": snr, "seed": seed, "times": times,
        "packets": t["packets"], "bits": t["bits"], "expected_loss": expected,
        "sent_map": result.sent_map.astype(int).tolist(),
        "level_map": result.level_map.astype(int).tolist(),
        "base_ok": t["received"][0].tolist(),
        "control_ok": all(p["arrived"] for p in t["packets"] if p["kind"] == "control"),
        "uniform_sent": uniform.sent_map.astype(int).tolist(),
        "pair_symbols": [adaptive.symbols, uniform.symbols],
        "adaptive_sent": adaptive.sent_map.astype(int).tolist(),
        "steps": steps, "final": grey(result.image),
        "psnr": psnr(result.image, codes), "map": compare_map(water, label),
        "score": score(water, label),
    }


def quick_score(name, method, budget, snr, seed):
    codes, label, *_ = parts(name)
    r = trace.send(codes, method, budget, snr, seed)
    s = score(ground.water_map(r.image, r.level_map), label)
    modes = {}
    for _, mode, n, _ in r.packets:
        modes[mode] = modes.get(mode, 0) + n
    return {"iou": s["iou"], "accuracy": s["accuracy"], "psnr": psnr(r.image, codes),
            "symbols": r.symbols, "packets": sum(p[2] for p in r.packets),
            "lost": sum(p[3] for p in r.packets), "modes": modes}


@functools.lru_cache
def stored():
    """The final test run, read from disk. Nothing is recomputed but averages."""
    out = {"noisy": [], "perfect": []}
    for kind in out:
        data = summarize.read(f"{kind}_link.csv")
        for (split, method, budget, snr), (names, _) in data.items():
            r = summarize.ranges(data, (split, method, budget, snr))
            out[kind].append({"split": split, "method": method, "budget": budget,
                              "snr": snr, "images": len(names), "iou": clean(r["iou"]),
                              "range": [clean(v) for v in r["range"]],
                              "accuracy": clean(r["accuracy"])})
    out["seeds"], out["noisy_budget"] = experiment.SEEDS, experiment.NOISY_BUDGET
    return out


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == "/":
                page = (config.ROOT / "demo" / "pipeline.html").read_bytes()
                return self.reply(page, "text/html; charset=utf-8")
            data = self.answer(url.path, q)
            if data is None:
                return self.reply(b"Not found", "text/plain", 404)
            self.reply(json.dumps(data, allow_nan=False).encode(), "application/json")
        except (KeyError, ValueError, OSError) as error:
            self.reply(json.dumps({"error": str(error)}).encode(),
                       "application/json", 400)

    def answer(self, path, q):
        if path == "/api/info":
            return info()
        if path == "/api/scenes":
            return scene_list()
        if path == "/api/scene":
            return scene_view(q["name"])
        if path == "/api/patch":
            number = int(q["patch"])
            if not 0 <= number < config.GRID ** 2:
                raise ValueError("Patch number must be 0 to 255")
            return patch_view(q["name"], number)
        if path == "/api/stored":
            return stored()
        if path in ("/api/run", "/api/score"):
            if q["method"] not in SHOWN_METHODS:
                raise ValueError("Unknown method")
            snr = None if q["snr"] == "perfect" else float(q["snr"])
            view = run_view if path == "/api/run" else quick_score
            return view(q["name"], q["method"], int(q["budget"]), snr, int(q["seed"]))
        return None

    def reply(self, body, kind, code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except ConnectionError:          # the page moved on before this arrived
            pass

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if not scene_list():
        raise SystemExit(f"No test images found in {config.REAL_DIR}")
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(f"Port {args.port} is busy. The dashboard may already be "
                         "running: close its other window and try again.") from None
    address = f"http://127.0.0.1:{args.port}"
    print(f"Dashboard running at {address}\nKeep this window open. Close it to stop.",
          flush=True)
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [address]).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
