"""Watch one real run of the protocol and write down what happened inside.

Nothing is re-implemented here. protocol.send() runs exactly as it does in the
experiments. For the length of one call, a few of the functions it uses are
wrapped so that their real inputs and outputs are also recorded.
tests/test_trace.py checks that a recorded run gives the same result as an
unrecorded one.
"""
import threading
from contextlib import contextmanager

import numpy as np

from part2_priority import codec
from part3_protocol import channel, protocol
from shared import config

# The wrappers below are shared by the whole program, so only one image is
# sent at a time.
LOCK = threading.Lock()
STURDY_FIRST = ("QPSK x2", "QPSK", "16-QAM")


@contextmanager
def _recording(log):
    saved = [(channel, "packets_arrive"), (channel, "fading_power"),
             (channel, "loss_given_power"), (protocol, "map_bits"),
             (protocol, "detail_order"), (protocol, "packet_layout"),
             (codec, "unit_bits"), (codec, "decode")]
    real = {name: getattr(module, name) for module, name in saved}
    inside = []                        # the packets_arrive call now running

    def packets_arrive(mode, count, snr_db, rng, k=None):
        call = {"mode": mode, "count": count}
        inside.append(call)
        call["arrived"] = real["packets_arrive"](mode, count, snr_db, rng, k)
        inside.pop()
        log.setdefault("calls", []).append(call)
        return call["arrived"]

    def fading_power(shape, rng, k=None):
        power = real["fading_power"](shape, rng, k)
        if inside:
            inside[-1]["copies"] = power
        return power

    def loss_given_power(mode, snr_db, power):
        loss = real["loss_given_power"](mode, snr_db, power)
        if inside:
            inside[-1].update(power=power, loss=loss)
        return loss

    def keep(name):
        def wrapper(*args, **kwargs):
            out = real[name](*args, **kwargs)
            log[name] = out
            log[name + "_in"] = args
            return out
        return wrapper

    wrappers = {"packets_arrive": packets_arrive, "fading_power": fading_power,
                "loss_given_power": loss_given_power}
    try:
        for module, name in saved:
            setattr(module, name, wrappers.get(name) or keep(name))
        yield
    finally:
        for module, name in saved:
            setattr(module, name, real[name])


def send(codes, method, budget, snr_db, seed, k=None):
    """protocol.send() with its usual result."""
    with LOCK:
        return protocol.send(codes, method, budget, snr_db,
                             np.random.default_rng(seed), k)


def send_recorded(codes, method, budget, snr_db, seed, k=None):
    """protocol.send(), plus a dictionary of what happened inside."""
    log = {}
    with LOCK, _recording(log):
        result = protocol.send(codes, method, budget, snr_db,
                               np.random.default_rng(seed), k)
    layers, received = log["decode_in"]
    return result, {
        "layers": layers, "received": received,
        "packets": _packets(result, log, snr_db),
        "bits": _bit_counts(result, log, budget),
    }


def _packets(result, log, snr_db):
    """One row per packet, in order of importance."""
    if snr_db is None:                 # no channel was used at all
        rows = [{"kind": kind, "mode": mode, "arrived": True}
                for kind, mode, count, _ in result.packets for _ in range(count)]
        return rows
    calls = [c for c in log["calls"] if c["count"]]
    kinds = [p[0] for p in result.packets if p[2]]
    pairs = list(zip(kinds, calls, strict=True))
    # The protocol draws the channel for its detail packets fast mode first;
    # its most important detail is in the sturdiest mode.
    pairs.sort(key=lambda p: (("control", "base", "detail").index(p[0]),
                              STURDY_FIRST.index(p[1]["mode"])
                              if p[0] == "detail" else 0))
    rows = []
    for kind, c in pairs:
        for i in range(c["count"]):
            rows.append({
                "kind": kind, "mode": c["mode"], "arrived": bool(c["arrived"][i]),
                "fading_db": [_db(v) for v in c["copies"][i]],
                "snr_now": round(snr_db + _db(c["power"][i]), 2),
                "loss_chance": round(float(c["loss"][i]), 4)})
    return rows


def _db(power):
    return round(float(10 * np.log10(max(power, 1e-12))), 2)


def _bit_counts(result, log, budget):
    """Where every transmitted bit and symbol went."""
    payload, header = config.PAYLOAD_BITS, config.HEADER_BITS
    count = {}
    for kind, _, n, _ in result.packets:
        count[kind] = count.get(kind, 0) + n
    patches, levels, _, _ = log["detail_order"]
    _, last, _ = log["packet_layout"]
    size = log["packet_layout_in"][0]
    in_time = last < count.get("detail", 0)
    useful = {"control": log.get("map_bits", 0) if count.get("control") else 0,
              "base": protocol.BASE_BITS_ALL, "detail": int(size[in_time].sum())}
    packets = sum(count.values())
    ldpc_in = packets * (payload + header)
    ldpc_out = int(ldpc_in / config.CODE_RATE)
    on_air = int(sum(n * (payload + header) / config.CODE_RATE * channel.MODES[m][1]
                     for _, m, n, _ in result.packets))
    per_level = np.bincount(levels[in_time], size[in_time], codec.LEVELS)
    per_level[0] = protocol.BASE_BITS_ALL
    return {
        "packets": packets, "packets_by_kind": count, "useful": useful,
        "useful_total": sum(useful.values()),
        "unused_payload": packets * payload - sum(useful.values()),
        "header": packets * header, "ldpc_in": ldpc_in, "ldpc_out": ldpc_out,
        "parity": ldpc_out - ldpc_in, "repeated": on_air - ldpc_out,
        "on_air": on_air, "symbols": result.symbols, "budget": budget,
        "per_level": [int(v) for v in per_level],
        "all_levels": [int(v) for v in log["unit_bits"].sum((1, 2))],
        "ldpc_block": [payload + header, int((payload + header) / config.CODE_RATE)],
    }
