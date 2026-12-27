"""Part 3: the priority protocol, and the simpler methods it must beat.

One image is sent as:
  1. CONTROL packets - which patches are coming, and how sharply
  2. BASE packets    - a tiny blurry version of the whole image
  3. DETAIL packets  - sharper patches, most important first, until the
                       symbol budget is used up
"""
from dataclasses import dataclass, field

import numpy as np

from part3_protocol import channel
from part2_priority import codec
from shared import config
from part2_priority.priority import base_value, importance, sending_order, unit_values

PATCHES = config.GRID ** 2

BASE_BITS_ALL = PATCHES * 2 * config.SIZES[0] ** 2 * config.BASE_BITS

# method: (order in which detail is sent, how the modulation is chosen)
METHODS = {
    "priority": ("flood", "adaptive"),       # ours
    "priority_16qam": ("flood", "16-QAM"),   # ours without extra protection
    "priority_qpsk": ("flood", "QPSK"),
    "texture": ("texture", "adaptive"),      # priority without flood knowledge
    "random": ("random", "adaptive"),
    "equal": ("equal", "adaptive"),          # equal share + our protection
    "equal_16qam": ("equal", "16-QAM"),      # the base paper's allocation rule
}


@dataclass
class Result:
    image: np.ndarray                 # what the ground rebuilt (0-255)
    level_map: np.ndarray             # sharpness that arrived, per patch
    sent_map: np.ndarray              # sharpness that was sent, per patch
    symbols: int                      # radio symbols used
    packets: list = field(default_factory=list)  # (kind, mode, sent, lost)
    flow: list = field(default_factory=list)     # (mode, arrived?) per packet


def detail_order(codes, layers, bits, kind, rng):
    """Return (patches, levels, values) in sending order, and the base value."""
    if kind in ("flood", "texture"):
        order = sending_order(importance(codes, layers, kind)[0], bits)
        return *order, base_value(codes, layers, kind)
    if kind == "random":
        # Same mix of sharp and blurry patches as ours, in random places.
        # This shows whether choosing the RIGHT patches matters.
        patches, levels, values = sending_order(importance(codes, layers)[0], bits)
        return (rng.permutation(PATCHES)[patches], levels, values,
                base_value(codes, layers))
    # "equal": one level at a time, everywhere. It does not know what matters,
    # but may use plain image error to choose a modulation, to be fair to it.
    # Patches are spread evenly, so a part-finished level is not one corner.
    order = np.arange(PATCHES) * 101 % PATCHES
    patches = np.tile(order, codec.LEVELS - 1)
    levels = np.repeat(np.arange(1, codec.LEVELS), PATCHES)
    values = unit_values(importance(codes, layers, "texture")[0])
    return patches, levels, values[levels, patches], base_value(
        codes, layers, "texture")


def map_bits(sent_levels):
    """Size of the control message that lists every patch's sharpness.

    The most common sharpness costs 1 bit, the next 2, and so on. 10 extra
    bits say which is which.
    """
    counts = np.sort(np.bincount(sent_levels, minlength=codec.LEVELS))[::-1]
    return 10 + int((counts * np.minimum(np.arange(1, 7), 5)).sum())


def choose_modes(packet_value, symbols_left, snr_db, k, rule):
    """Pick a modulation for every detail packet.

    The first packets are the most important. "adaptive" tries every split
    (first a packets QPSK x2, next b QPSK, the rest 16-QAM) and keeps the one
    expected to deliver the most value at this SNR.
    """
    cost = {m: channel.symbols_per_packet(m) for m in channel.MODES}
    if rule != "adaptive":
        return [rule] * min(len(packet_value), int(symbols_left // cost[rule])), 0
    if snr_db is None:                         # perfect link: use the fastest
        n = int(symbols_left // cost["16-QAM"])
        return ["16-QAM"] * min(n, len(packet_value)), 0
    win = {m: 1 - channel.average_loss(m, float(snr_db), k) for m in cost}
    total = np.concatenate([[0], np.cumsum(packet_value)])
    n, best, choice = len(packet_value), -1.0, (0, 0, 0)
    step = max(1, n // 60)
    for a in range(0, n + 1, step):
        left_a = symbols_left - a * cost["QPSK x2"]
        if left_a < 0:
            break
        for b in range(0, n - a + 1, step):
            left = left_a - b * cost["QPSK"]
            if left < 0:
                break
            c = min(n - a - b, int(left // cost["16-QAM"]))
            value = (win["QPSK x2"] * total[a]
                     + win["QPSK"] * (total[a + b] - total[a])
                     + win["16-QAM"] * (total[a + b + c] - total[a + b]))
            if value > best:
                best, choice = value, (a, b, c)
    a, b, c = choice
    return ["QPSK x2"] * a + ["QPSK"] * b + ["16-QAM"] * c, best


def make_packets(sizes):
    """Put units into packets in order. Returns the packet number of each."""
    ends = np.cumsum(sizes)
    return (ends - 1) // config.PAYLOAD_BITS      # large units may span packets


def packet_layout(size, value):
    """Cut the units, in order, into packets. Large units span several."""
    edge = np.cumsum(size)
    last = (edge - 1) // config.PAYLOAD_BITS
    first = (edge - size) // config.PAYLOAD_BITS
    share = value / (last - first + 1)
    total = np.zeros(last[-1] + 2)             # spread each unit's value over
    np.add.at(total, first, share)             # the packets that carry it
    np.add.at(total, last + 1, -share)
    return first, last, np.maximum(np.cumsum(total)[:-1], 0)


def send(codes, method, budget, snr_db=None, rng=None, k=None):
    """Send one image. budget = radio symbols allowed. snr_db=None: no loss."""
    rng = rng or np.random.default_rng()
    k = config.RICIAN_K if k is None else k
    kind, rule = METHODS[method]
    layers = codec.encode(codes)
    bits = codec.unit_bits(layers).reshape(codec.LEVELS, PATCHES)
    patches, levels, value, v_base = detail_order(codes, layers, bits, kind, rng)
    size = bits[levels, patches]
    first, last, packet_value = packet_layout(size, value)

    # "equal" follows a fixed rule the ground already knows, so it needs no
    # map. Ours does, and it pays for it out of the same budget.
    n_base = int(np.ceil(BASE_BITS_ALL / config.PAYLOAD_BITS))
    n_control = 0
    if kind != "equal":
        most = budget // channel.symbols_per_packet("16-QAM") - n_base
        reach = np.zeros(PATCHES, int)
        np.maximum.at(reach, patches[last < most], levels[last < most])
        n_control = int(np.ceil(map_bits(reach) / config.PAYLOAD_BITS))

    # --- choose the modulation of the first packets, then of the rest -------
    if rule != "adaptive":
        options = [rule]
    else:
        options = ["16-QAM"] if snr_db is None else list(channel.MODES)
    best = None
    for mode in options:
        used = (n_control + n_base) * channel.symbols_per_packet(mode)
        if used > budget:
            continue
        modes, expected = choose_modes(packet_value, budget - used, snr_db, k, rule)
        if rule == "adaptive" and snr_db is not None:
            win = 1 - channel.average_loss(mode, float(snr_db), k)
            expected = win * v_base + win ** n_control * expected
        if best is None or expected > best[0]:
            best = expected, mode, used, modes
    if best is None:
        raise ValueError("This radio budget is too small for even a blurry image")
    _, strong, used, modes = best

    def deliver(mode, count):
        if snr_db is None:
            return np.ones(count, bool)
        return channel.packets_arrive(mode, count, snr_db, rng, k)

    # --- control and base ---------------------------------------------------
    control = deliver(strong, n_control)
    base = deliver(strong, n_base)
    log = [("control", strong, n_control, int((~control).sum()))] if n_control else []
    log.append(("base", strong, n_base, int((~base).sum())))
    received = np.zeros((codec.LEVELS, PATCHES), bool)
    sent = np.zeros((codec.LEVELS, PATCHES), bool)
    sent[0] = True
    flow = [(strong, bool(ok)) for ok in (*control, *base)]
    # neighbouring patches travel in different base packets
    received[0] = base[(np.arange(PATCHES) * 101 % PATCHES) * n_base // PATCHES]

    # --- detail, most important first -----------------------------------------
    arrived = np.zeros(last[-1] + 1, bool)
    for mode in channel.MODES:
        where = np.array([i for i, m in enumerate(modes) if m == mode], int)
        if len(where):
            arrived[where] = deliver(mode, len(where))
            flow += [(mode, bool(ok)) for ok in arrived[where]]
            used += len(where) * channel.symbols_per_packet(mode)
            log.append(("detail", mode, len(where), int((~arrived[where]).sum())))
    in_time = last < len(modes)
    lost_before = np.concatenate([[0], np.cumsum(~arrived)])
    whole = in_time & (lost_before[last + 1] == lost_before[first])
    sent[levels[in_time], patches[in_time]] = True
    if control.all():              # without the map, details mean nothing
        received[levels[whole], patches[whole]] = True

    shape = (codec.LEVELS, config.GRID, config.GRID)
    image, level_map = codec.decode(layers, received.reshape(shape))
    sent_map = np.cumprod(sent, axis=0).sum(0).reshape(shape[1:]) - 1
    return Result(image, level_map, sent_map, used, log, flow)
