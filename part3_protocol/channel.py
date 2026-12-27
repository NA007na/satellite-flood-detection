"""The simulated satellite link.

Each packet meets its own fading (Rician, as in the base paper) plus noise.
Whether it survives is looked up from model/ldpc_packet_loss.csv, which was
measured by simulating a real rate-1/2 LDPC code (model/ldpc_simulation.c).
"""
import csv
import functools

import numpy as np

from shared import config

# name: (bits carried per symbol by the modulation, number of copies sent)
MODES = {
    "16-QAM": (4, 1),          # fast, fragile
    "QPSK": (2, 1),            # half the speed, sturdier
    "QPSK x2": (2, 2),         # sent twice, sturdiest
}


def symbols_per_packet(mode):
    bits, copies = MODES[mode]
    coded = (config.PAYLOAD_BITS + config.HEADER_BITS) / config.CODE_RATE
    return int(np.ceil(coded / bits)) * copies


@functools.lru_cache
def _loss_table():
    table = {"16QAM": ([], []), "QPSK": ([], [])}
    with open(config.MODEL_DIR / "ldpc_packet_loss.csv") as f:
        for row in csv.DictReader(f):
            table[row["modulation"]][0].append(float(row["snr_db"]))
            table[row["modulation"]][1].append(float(row["loss_rate"]))
    return {k: (np.array(a), np.array(b)) for k, (a, b) in table.items()}


def fading_power(shape, rng, k=None):
    """|h|^2 of a Rician channel with average power 1."""
    k = config.RICIAN_K if k is None else k
    scatter = (rng.normal(size=shape) + 1j * rng.normal(size=shape)) / np.sqrt(2)
    return np.abs(np.sqrt(k / (k + 1)) + np.sqrt(1 / (k + 1)) * scatter) ** 2


def loss_given_power(mode, snr_db, power):
    """Chance of losing a packet, given its fading."""
    bits, _ = MODES[mode]
    snr, loss = _loss_table()["16QAM" if bits == 4 else "QPSK"]
    now = snr_db + 10 * np.log10(np.maximum(power, 1e-12))
    return np.interp(now, snr, loss, left=1.0, right=0.0)


def packets_arrive(mode, count, snr_db, rng, k=None):
    """True for every packet that arrives. Copies are added together."""
    power = fading_power((count, MODES[mode][1]), rng, k).sum(1)
    return rng.random(count) >= loss_given_power(mode, snr_db, power)


@functools.lru_cache(maxsize=4096)
def average_loss(mode, snr_db, k):
    """Average loss the satellite expects, knowing only the average SNR."""
    rng = np.random.default_rng(0)
    power = fading_power((40000, MODES[mode][1]), rng, k).sum(1)
    return float(loss_given_power(mode, snr_db, power).mean())
