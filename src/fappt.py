"""FAPPT - Flood-Aware Priority Packet Transport (application layer over UDP).

Sender side (satellite):
  1. Tile priority      : flood fraction + boundary complexity (from the semantic encoding).
  2. Adaptive compression: per-tile layer level chosen greedily under the pass byte budget
                           (budget = rate x window x (1 - expected loss) x margin).
  3. Priority classes   : P0 alerts (L0 of flooded tiles)  > P1 coarse masks (L1 flooded)
                          > P2 no-flood heartbeats (L0 dry tiles) > P3 boundary detail (L2).
  4. Packetisation      : records aggregated into packets <= MTU, highest class first.
  5. Selective ARQ      : after each round the ground NACKs lost packets; only P0-P2 packets
                          are retransmitted (max `max_rounds`), never past the pass deadline.
Baselines: 'semantic_fifo' (all layers, tile order, no priority/adaptation/ARQ) and
'raw' (raw float32 SAR tiles, FIFO, no ARQ; ground station runs the model).

The channel is pluggable: anything with run_rounds(jobs) -> per-packet (delivered, rx_time).
"""
import struct
from dataclasses import dataclass, field

import numpy as np

HDR_FMT = '<BBHIH'          # magic, class, scene, seq, n_records   (10 B) + 2 B crc placeholder
HDR = struct.calcsize(HDR_FMT) + 2
REC_FMT = '<HBH'             # tile index, layer, length          (5 B)
REC = struct.calcsize(REC_FMT)
MTU_PAYLOAD = 1200           # app payload per UDP packet
UDP_IP_OVERHEAD = 28         # bytes added below the app (IPv4 20 + UDP 8); PPP adds 2 in ns-3
FLOOD_TILE_FRAC = 0.01       # tile counts as 'flooded' if >= 1% predicted water
LAYER_ID = {'L0': 0, 'L1': 1, 'L2': 2}


@dataclass
class Packet:
    pid: int
    cls: int
    size: int                 # app payload bytes (what the UDP socket sends)
    payload: bytes = b''
    records: list = field(default_factory=list)   # (tile, layer)


def tile_priority(enc):
    return enc['frac'] + 0.5 * enc['n_mixed'] / 256.0


def choose_levels(encs, budget_bytes):
    """Greedy adaptive compression. Level 0 = L0 only, 1 = +L1, 2 = +L2.
    Every tile gets L0; flooded tiles are upgraded in priority order while the budget lasts."""
    n = len(encs)
    level = np.zeros(n, int)
    used = sum(len(e['L0']) + REC for e in encs)
    flooded = [i for i in range(n) if encs[i]['frac'] >= FLOOD_TILE_FRAC]
    minor = [i for i in range(n) if 0 < encs[i]['frac'] < FLOOD_TILE_FRAC]   # a few wet pixels only
    order = (sorted(flooded, key=lambda i: -tile_priority(encs[i])) +
             sorted(minor, key=lambda i: -tile_priority(encs[i])))          # leftover budget only
    for lvl, key in ((1, 'L1'), (2, 'L2')):          # first give every flooded tile L1, then L2
        for i in order:
            cost = len(encs[i][key]) + REC
            if len(encs[i][key]) == 0 and key == 'L2':
                level[i] = 2
                continue
            if used + cost * 1.1 <= budget_bytes:     # 10% headroom for packet headers
                used += cost
                level[i] = lvl
    return level


def _class_of(enc, layer):
    flooded = enc['frac'] >= FLOOD_TILE_FRAC
    if layer == 'L0':
        return 0 if flooded else 2
    return 1 if (layer == 'L1' and flooded) else 3


def packetize(items, scene_id=0, start_pid=0):
    """items: list of (cls, tile, layer, bytes) already in send order -> list[Packet]."""
    pkts, cur, cur_cls, size = [], [], None, HDR
    pid = start_pid

    def flush():
        nonlocal cur, size, pid
        if not cur:
            return
        body = b''.join(struct.pack(REC_FMT, t, LAYER_ID[l], len(b)) + b for _, t, l, b in cur)
        hdr = struct.pack(HDR_FMT, 0xF1, cur[0][0], scene_id, pid, len(cur)) + b'\0\0'
        pkts.append(Packet(pid, cur[0][0], len(hdr) + len(body), hdr + body, [(t, l) for _, t, l, _ in cur]))
        pid += 1
        cur, size = [], HDR

    for it in items:
        need = REC + len(it[3])
        if cur and (it[0] != cur_cls or size + need > MTU_PAYLOAD):
            flush()
        cur_cls = it[0]
        if need + HDR > MTU_PAYLOAD:          # oversized record: fragment-free fallback, own packet
            flush()
            cur, size = [it], HDR + need
            flush()
            continue
        cur.append(it)
        size += need
    flush()
    return pkts


def parse_packet(payload):
    magic, cls, scene, seq, n = struct.unpack(HDR_FMT, payload[:10])
    off, recs = HDR, []
    for _ in range(n):
        t, l, ln = struct.unpack(REC_FMT, payload[off:off + REC])
        off += REC
        recs.append((t, ['L0', 'L1', 'L2'][l], payload[off:off + ln]))
        off += ln
    return recs


def build_fappt(encs, budget_bytes):
    level = choose_levels(encs, budget_bytes)
    pr = np.array([tile_priority(e) for e in encs])
    items = []
    for i, e in enumerate(encs):
        layers = ['L0'] + (['L1'] if level[i] >= 1 else []) + (['L2'] if level[i] >= 2 and e['L2'] else [])
        for l in layers:
            items.append((_class_of(e, l), i, l, e[l]))
    items.sort(key=lambda it: (it[0], -pr[it[1]], it[1]))
    return packetize(items), level


def build_semantic_fifo(encs):
    items = []
    for i, e in enumerate(encs):
        for l in ('L0', 'L1', 'L2'):
            if e[l]:
                items.append((_class_of(e, l), i, l, e[l]))
    # FIFO: tile order, one packet per tile (no cross-class aggregation benefit)
    pkts, pid = [], 0
    for i in range(len(encs)):
        recs = [it for it in items if it[1] == i]
        body = b''.join(struct.pack(REC_FMT, t, LAYER_ID[l], len(b)) + b for _, t, l, b in recs)
        p = Packet(pid, 0, HDR + len(body), struct.pack(HDR_FMT, 0xF1, 0, 0, pid, len(recs)) + b'\0\0' + body,
                   [(t, l) for _, t, l, _ in recs])
        pkts.append(p)
        pid += 1
    return pkts


def build_raw(n_tiles, tile_bytes=2 * 128 * 128 * 4):
    pkts, pid = [], 0
    per = MTU_PAYLOAD - HDR
    for i in range(n_tiles):
        rem = tile_bytes
        while rem > 0:
            s = min(per, rem)
            pkts.append(Packet(pid, 0, HDR + s, b'', [(i, 'raw')]))
            pid += 1
            rem -= s
    return pkts


def schedule(pkts, start, rate_bps, deadline):
    """Back-to-back send times at the link rate; drop what cannot start before the deadline."""
    out, t = [], start
    for p in pkts:
        if t >= deadline:
            break
        out.append((p, t))
        t += (p.size + UDP_IP_OVERHEAD + 2) * 8 / rate_bps
    return out, t


class Session:
    """One protocol transfer over one link; advanced round by round (so many sessions can be
    batched into a single ns-3 invocation per round)."""

    def __init__(self, kind, encs, link, max_rounds=3):
        self.kind, self.link = kind, link
        rate, loss, deadline = link['rate_bps'], link['loss'], link['deadline_s']
        self.levels = None
        if kind == 'fappt':
            budget = rate * deadline / 8 * (1 - loss) * 0.85
            self.packets, self.levels = build_fappt(encs, budget)
            self.max_rounds = max_rounds
        elif kind == 'semantic_fifo':
            self.packets, self.max_rounds = build_semantic_fifo(encs), 1
        elif kind == 'raw':
            self.packets, self.max_rounds = build_raw(len(encs)), 1
        else:
            raise ValueError(kind)
        self.delivered, self.start, self.pending, self.rounds = {}, 0.0, self.packets, []
        self.done = False
        self._sched = None
        self.pkt_log = []   # (round, pid, cls, size, send_t, received, rx_t, before_deadline)

    def next_schedule(self):
        if self.done or len(self.rounds) >= self.max_rounds or not self.pending:
            self.done = True
            return None
        sched, self._t_end = schedule(self.pending, self.start, self.link['rate_bps'], self.link['deadline_s'])
        if not sched:
            self.done = True
            return None
        self._sched = sched
        return sched

    def ingest(self, results):
        dl = self.link['deadline_s']
        rnd = len(self.rounds)
        for (p, ts), (ok, rx) in zip(self._sched, results):
            self.pkt_log.append((rnd, p.pid, p.cls, p.size, ts, bool(ok), rx if ok else float('nan'),
                                 bool(ok and rx <= dl)))
            if ok and rx <= dl:
                self.delivered[p.pid] = rx
        lost = [p for p, _ in self._sched if p.pid not in self.delivered]
        self.rounds.append(dict(round=len(self.rounds), sent=len(self._sched), lost=len(lost),
                                bytes=sum(p.size for p, _ in self._sched),
                                t_start=self.start, t_end=self._t_end))
        self.pending = [p for p in lost if p.cls <= 2] if self.kind == 'fappt' else []  # selective ARQ
        self.start = self._t_end + 2 * self.link['delay_s']   # NACK returns after last packet + RTT


def run_sessions(sessions, channel):
    """Advance all sessions round by round; one channel batch call per round."""
    r = 0
    while True:
        jobs = []
        for k, s in enumerate(sessions):
            sc = s.next_schedule()
            if sc is not None:
                jobs.append((k, sc))
        if not jobs:
            break
        res = channel.run_batch([(f'j{k}', sc, sessions[k].link) for k, sc in jobs], round_idx=r)
        for (k, _), rr in zip(jobs, res):
            sessions[k].ingest(rr)
        r += 1
    return sessions
