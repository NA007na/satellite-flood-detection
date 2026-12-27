"""Stage 4: end-to-end semantic-communication experiment.

For each test scene (one STURM test event): on-board model probs -> semantic encoder ->
{FAPPT | semantic FIFO | raw SAR} packets -> channel (ns-3 in VM, or python model) ->
ground decoder -> reconstructed flood map -> metrics.

  python src/simulate.py --backend python      # fast analytic link model
  python src/simulate.py --backend ns3         # same schedules through ns-3 (needs FAPPT_NS3_USER)

Writes outputs/results/sweep_<backend>.csv and outputs/results/semantic_stats.json
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, RESULTS  # noqa: E402
from fappt import FLOOD_TILE_FRAC, Session, parse_packet, run_sessions  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from semantic import decode_tile, encode_tile  # noqa: E402

SCENES = ['EMSR629', 'EMSR265', 'EMSR502', 'EMSR324']
RATES = [16e3, 64e3, 256e3, 1e6]
DELAYS = {'LEO': 0.02, 'GEO': 0.27}
LOSSES = [0.0, 0.02, 0.05, 0.10, 0.20]
DEADLINE = 30.0          # seconds of usable downlink per pass (scenario assumption)
PROTOCOLS = ['fappt', 'semantic_fifo', 'raw']


def load_scene(event, prob, gt, meta):
    idx = meta.index[meta.event == event].values
    return idx, prob[idx].astype(np.float32) / 255.0, gt[idx]


def ground_reconstruct(sess, encs, onboard):
    """Rebuild per-tile masks from what was actually delivered."""
    n = len(encs)
    if sess.kind == 'raw':
        frag = {}
        for p in sess.packets:
            t = p.records[0][0]
            frag.setdefault(t, []).append(p.pid)
        rec = np.zeros((n, 128, 128), bool)
        alert_t = {}
        for t, pids in frag.items():
            if all(pid in sess.delivered for pid in pids):
                rec[t] = onboard[t]                       # ground runs the same model on the raw tile
                alert_t[t] = max(sess.delivered[pid] for pid in pids)
        return rec, alert_t, {t: 'raw' for t in alert_t}
    layers = {}
    alert_t = {}
    for p in sess.packets:
        if p.pid not in sess.delivered:
            continue
        for t, l, b in parse_packet(p.payload):
            layers.setdefault(t, {})[l] = b
            if l == 'L0':
                alert_t[t] = sess.delivered[p.pid]
    rec = np.zeros((n, 128, 128), bool)
    lvl = {}
    for t, d in layers.items():
        l2 = d.get('L2')
        if 'L1' in d and l2 is None and encs[t]['L2'] == b'' and sess.kind != 'raw':
            l2 = b''                                    # no mixed blocks: L1 is already exact
        rec[t], _, lvl[t] = decode_tile(d.get('L0'), d.get('L1'), l2 if 'L1' in d else None)
    return rec, alert_t, lvl


def session_metrics(sess, encs, onboard, gt, rec, alert_t, lvl):
    flooded = [i for i, e in enumerate(encs) if e['frac'] >= FLOOD_TILE_FRAC]
    covered = [i for i in flooded if i in alert_t]
    pid_size = {p.pid: p.size for p in sess.packets}
    m_on = scores(*confusion(rec, onboard))
    m_gt = scores(*confusion(rec, gt))
    times = sorted(alert_t[i] for i in covered)
    return dict(
        packets_total=len(sess.packets), packets_sent=int(sum(r['sent'] for r in sess.rounds)),
        bytes_sent=int(sum(r['bytes'] for r in sess.rounds)), packets_delivered=len(sess.delivered),
        bytes_delivered=int(sum(pid_size[p] for p in sess.delivered)),
        rounds=len(sess.rounds), retx_packets=int(sum(r['sent'] for r in sess.rounds[1:])),
        flooded_tiles=len(flooded), alert_coverage=len(covered) / max(1, len(flooded)),
        t_alert_50=times[len(times) // 2] if times else np.nan,
        t_alert_all=times[-1] if len(covered) == len(flooded) and times else np.nan,
        tiles_full_detail=int(sum(1 for v in lvl.values() if v in ('L2', 'raw'))),
        iou_vs_onboard=m_on['iou'], f1_vs_onboard=m_on['f1'], iou_vs_gt=m_gt['iou'], f1_vs_gt=m_gt['f1'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', default='python', choices=['python', 'ns3'])
    ap.add_argument('--prob', default=str(CACHE / 'test_prob.npy'), help='on-board model probabilities (uint8)')
    ap.add_argument('--out-dir', default=str(RESULTS), help='where results are written')
    a = ap.parse_args()
    if a.backend == 'python':
        from channel import PythonLink
        channel = PythonLink()
    else:
        from ns3_bridge import NS3Link
        channel = NS3Link()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prob = np.load(a.prob)
    print('probabilities:', a.prob, '-> results in', out_dir, flush=True)
    gt_all = np.load(CACHE / 'test_y.npy') > 0
    meta = pd.read_csv(CACHE / 'test_meta.csv')

    # ---- semantic encoding of every scene (on-board)
    scenes, sem = {}, {}
    for ev in SCENES:
        idx, p, g = load_scene(ev, prob, gt_all, meta)
        t0 = time.time()
        encs = [encode_tile(pi) for pi in p]
        enc_ms = 1000 * (time.time() - t0) / len(encs)
        onboard = np.stack([e['mask'] for e in encs])
        scenes[ev] = (idx, encs, onboard, g)
        b = {k: int(sum(len(e[k]) for e in encs)) for k in ('L0', 'L1', 'L2')}
        lv = {}
        for name, use in (('L0', ()), ('L0+L1', ('L1',)), ('L0+L1+L2', ('L1', 'L2'))):
            rec = np.stack([decode_tile(e['L0'], e['L1'] if 'L1' in use else None,
                                        e['L2'] if 'L2' in use else None)[0] for e in encs])
            lv[name] = dict(iou_vs_onboard=scores(*confusion(rec, onboard))['iou'],
                            iou_vs_gt=scores(*confusion(rec, g))['iou'])
        sem[ev] = dict(tiles=len(encs), flooded_tiles=int(sum(e['frac'] >= FLOOD_TILE_FRAC for e in encs)),
                       raw_bytes=len(encs) * 2 * 128 * 128 * 4, layer_bytes=b,
                       semantic_bytes=sum(b.values()),
                       compression_ratio=len(encs) * 2 * 128 * 128 * 4 / max(1, sum(b.values())),
                       encode_ms_per_tile=enc_ms, levels=lv,
                       onboard_iou_vs_gt=scores(*confusion(onboard, g))['iou'])
    (out_dir / 'semantic_stats.json').write_text(json.dumps(sem, indent=2))
    print(json.dumps({k: {kk: v[kk] for kk in ('tiles', 'semantic_bytes', 'compression_ratio')} for k, v in sem.items()}))

    # ---- protocol sweep
    combos = list(itertools.product(SCENES, RATES, DELAYS.items(), LOSSES, PROTOCOLS))
    sessions, keys = [], []
    for ev, rate, (orbit, delay), loss, proto in combos:
        link = dict(rate_bps=rate, delay_s=delay, loss=loss, deadline_s=DEADLINE)
        sessions.append(Session(proto, scenes[ev][1], link))
        keys.append(dict(scene=ev, rate_kbps=rate / 1e3, orbit=orbit, delay_s=delay, loss=loss, protocol=proto))
    t0 = time.time()
    run_sessions(sessions, channel)
    print(f'{len(sessions)} sessions via {channel.name} in {time.time() - t0:.1f}s', flush=True)
    if a.backend == 'ns3':
        from ns3_bridge import ns3_dir, ssh
        info = dict(ns3_dir=ns3_dir(), ns3_version=ssh(f'cat {ns3_dir()}/VERSION').strip(),
                    program='scratch/fappt-sat.cc', binary='build/scratch/ns3.45-fappt-sat-default',
                    ns3_batch_calls=channel.calls, wall_seconds=round(channel.sim_seconds, 1),
                    sessions=len(sessions), finished=time.strftime('%Y-%m-%d %H:%M:%S'),
                    model='PointToPoint sat->ground, DataRate/Delay per job, RateErrorModel (packet) on ground '
                          'NetDevice, UDP 9000, DropTail 100000p')
        (out_dir / 'ns3_run_info.json').write_text(json.dumps(info, indent=2))
    rows = []
    for k, s in zip(keys, sessions):
        idx, encs, onboard, g = scenes[k['scene']]
        rec, alert_t, lvl = ground_reconstruct(s, encs, onboard)
        rows.append({**k, **session_metrics(s, encs, onboard, g, rec, alert_t, lvl), 'backend': channel.name})
    plog = []
    for sid, (k, s) in enumerate(zip(keys, sessions)):
        for rnd, pid, cls, size, ts, ok, rx, ontime in s.pkt_log:
            plog.append((sid, k['scene'], k['rate_kbps'], k['orbit'], k['loss'], k['protocol'], rnd, pid, cls, size,
                         ts, ok, rx, ontime))
    pl = pd.DataFrame(plog, columns=['session', 'scene', 'rate_kbps', 'orbit', 'loss', 'protocol', 'round', 'pid',
                                     'cls', 'bytes', 'send_t', 'received', 'rx_t', 'before_deadline'])
    pl['backend'] = channel.name
    pl.to_csv(out_dir / f'packets_{a.backend}.csv.gz', index=False, compression='gzip')
    print('packet log rows', len(pl), flush=True)
    df = pd.DataFrame(rows)
    out = out_dir / f'sweep_{a.backend}.csv'
    df.to_csv(out, index=False)
    print('wrote', out, len(df))
    summ = df.groupby(['protocol', 'rate_kbps', 'loss'])[['alert_coverage', 'iou_vs_onboard', 'iou_vs_gt']].mean()
    print(summ.round(3).to_string())


if __name__ == '__main__':
    main()
