"""Generate outputs/results/final/STATUS.md from measured result files only."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import RESULTS  # noqa: E402

FINAL = RESULTS / 'final'
TE = RESULTS / 'test_eval_lag7'
NAMES = {'liteunet_lag7': 'LiteUNet filtered (FROZEN)', 'liteunet': 'LiteUNet original', 'threshold': 'Threshold band1<0.23'}


def main():
    te = json.loads((TE / 'test_eval.json').read_text())
    fr = json.loads((FINAL / 'FROZEN_DETECTOR.json').read_text())
    sem = json.loads((FINAL / 'semantic_stats.json').read_text())
    info = json.loads((FINAL / 'ns3_run_info.json').read_text())
    sw = pd.read_csv(FINAL / 'sweep_ns3.csv')
    pe = pd.read_csv(TE / 'per_event.csv')
    assert set(sw.backend) == {'ns-3'}
    L = ['# Final status (frozen detector: liteunet_lag7)', '',
         f"Checkpoint `{fr['checkpoint']}` sha256 `{fr['checkpoint_sha256'][:16]}…`, {fr['params']:,} params, "
         f"p ≥ {fr['decision_threshold_prob']}. Selected on validation IoU; test evaluated once.", '',
         '## Detection — one-time test evaluation (3,400 tiles, 10 events)', '',
         '| detector | IoU | precision | recall | F1 | macro-event IoU | val IoU |', '|---|---|---|---|---|---|---|']
    vc = json.loads((RESULTS / 'val_comparison.json').read_text())['results']
    for k in ('liteunet_lag7', 'liteunet', 'threshold'):
        o = te['overall'][k]
        v = vc[k if k != 'threshold' else 'threshold_band1']['val_iou']
        L.append(f"| {NAMES[k]} | {o['iou']:.3f} | {o['precision']:.3f} | {o['recall']:.3f} | {o['f1']:.3f} | "
                 f"{te['macro_event_iou'][k]:.3f} | {v:.3f} |")
    L += ['', '| label-gap group | tiles | filtered | original | threshold |', '|---|---|---|---|---|']
    for g, v in te['lag_groups'].items():
        L.append(f"| {g} ({', '.join(v['events']) if len(v['events']) < 3 else str(len(v['events'])) + ' events'}) | "
                 f"{v['tiles']} | {v['liteunet_lag7']['iou']:.3f} | {v['liteunet']['iou']:.3f} | {v['threshold']['iou']:.3f} |")
    wins = int((pe.liteunet_lag7_iou > pe.threshold_iou).sum())
    L += ['', f"Filtered LiteUNet beats the threshold on {wins}/{len(pe)} test events; inference "
              f"{te['models']['liteunet_lag7']['ms_per_tile']:.2f} ms/tile ({te['checks']['gpu']}).", '',
          '## Semantic codec (frozen detector masks)', '',
          '| scene | tiles | raw MB | semantic kB | ratio | IoU L0+L1 | IoU full | on-board IoU vs GT |',
          '|---|---|---|---|---|---|---|---|']
    for k, v in sem.items():
        L.append(f"| {k} | {v['tiles']} | {v['raw_bytes'] / 1e6:.1f} | {v['semantic_bytes'] / 1e3:.1f} | "
                 f"{v['compression_ratio']:.0f}× | {v['levels']['L0+L1']['iou_vs_onboard']:.3f} | "
                 f"{v['levels']['L0+L1+L2']['iou_vs_onboard']:.3f} | {v['onboard_iou_vs_gt']:.3f} |")
    L += ['', f"## Transmission — ns-{info['ns3_version']} ({info['sessions']} sessions, {info['ns3_batch_calls']} "
              f"batched runs, {info['finished']})", '', 'Mean over 4 scenes and both orbits; 30 s pass window.', '',
          '| rate kbps | loss | alerts FAPPT | alerts FIFO | alerts raw | IoU-onboard FAPPT | FIFO | raw | IoU-GT FAPPT | FIFO |',
          '|---|---|---|---|---|---|---|---|---|---|']
    g = sw.groupby(['rate_kbps', 'loss', 'protocol'])[['alert_coverage', 'iou_vs_onboard', 'iou_vs_gt']].mean().unstack('protocol')
    for (r, l), row in g.iterrows():
        L.append(f"| {r:g} | {l:.2f} | {row[('alert_coverage', 'fappt')]:.3f} | {row[('alert_coverage', 'semantic_fifo')]:.3f} | "
                 f"{row[('alert_coverage', 'raw')]:.3f} | {row[('iou_vs_onboard', 'fappt')]:.3f} | "
                 f"{row[('iou_vs_onboard', 'semantic_fifo')]:.3f} | {row[('iou_vs_onboard', 'raw')]:.3f} | "
                 f"{row[('iou_vs_gt', 'fappt')]:.3f} | {row[('iou_vs_gt', 'semantic_fifo')]:.3f} |")
    w = sw[sw.protocol == 'fappt'].sort_values('alert_coverage').iloc[0]
    L += ['', '## Limitations', '',
          f"- Frozen detector is below the threshold baseline on pooled test IoU ({te['overall']['liteunet_lag7']['iou']:.3f} vs "
          f"{te['overall']['threshold']['iou']:.3f}); higher precision and macro-event IoU; recall is the weakness.",
          f"- FAPPT worst ns-3 session: alert coverage {w.alert_coverage:.3f} ({w.scene}, {w.rate_kbps:g} kbps, {w.orbit}, "
          f"loss {w.loss}) — an aggregated P0 packet lost in all ARQ rounds. Not fixed.",
          '- Link parameters are scenario assumptions; i.i.d. packet loss (ns-3 RateErrorModel), no burst/fading model; '
          'ARQ rounds are separate ns-3 runs started at t_end + RTT.',
          '- STURM mask legend (codes 1–5) unverified; binary water target follows the official code.',
          '- Single seed per model; no hyper-parameter search.']
    (FINAL / 'STATUS.md').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
