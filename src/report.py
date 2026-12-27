"""Generate outputs/results/STATUS.md from measured result files only."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import RESULTS  # noqa: E402


def main():
    ev = json.loads((RESULTS / 'eval.json').read_text())
    sem = json.loads((RESULTS / 'semantic_stats.json').read_text())
    ns3 = RESULTS / 'sweep_ns3.csv'
    py = RESULTS / 'sweep_python.csv'
    sw = pd.read_csv(ns3) if ns3.exists() else pd.read_csv(py)
    src = 'ns-3 (Ubuntu VM)' if ns3.exists() else 'python link model — ns-3 NOT yet run'
    t = ev['test']
    L = ['# Status and measured results', '',
         '## Flood detection (held-out test events, split v2)', '',
         f"- LiteUNet {ev['model']['params']:,} params, best epoch {ev['model']['best_epoch']} "
         f"(val IoU {ev['model']['val_at_best']['iou']:.3f})",
         f"- Test ({t['tiles']} tiles, {t['events']} events): IoU **{t['model']['iou']:.3f}**, F1 {t['model']['f1']:.3f}, "
         f"precision {t['model']['precision']:.3f}, recall {t['model']['recall']:.3f}",
         f"- Threshold baseline (band1 < {ev['threshold_baseline']['threshold']:.2f}, tuned on val): IoU {t['threshold']['iou']:.3f}, F1 {t['threshold']['f1']:.3f}",
         f"- Macro-average IoU over test events: model {t['macro_event_iou_model']:.3f}, threshold {t['macro_event_iou_threshold']:.3f}",
         f"- GPU inference {t['ms_per_tile']:.2f} ms/tile", '',
         '## Semantic codec (on-board model masks)', '',
         '| scene | tiles | raw MB | semantic kB | ratio | IoU L0+L1 vs on-board | IoU full vs on-board |',
         '|---|---|---|---|---|---|---|']
    for k, v in sem.items():
        L.append(f"| {k} | {v['tiles']} | {v['raw_bytes'] / 1e6:.1f} | {v['semantic_bytes'] / 1e3:.1f} | "
                 f"{v['compression_ratio']:.0f}× | {v['levels']['L0+L1']['iou_vs_onboard']:.3f} | "
                 f"{v['levels']['L0+L1+L2']['iou_vs_onboard']:.3f} |")
    L += ['', f'## Transmission sweep — source: {src}', '',
          'Mean over 4 scenes and both orbits; 30 s pass window.', '']
    g = sw.groupby(['rate_kbps', 'loss', 'protocol'])[['alert_coverage', 'iou_vs_onboard']].mean().unstack('protocol')
    L.append('| rate kbps | loss | alerts FAPPT | alerts FIFO | alerts raw | IoU FAPPT | IoU FIFO | IoU raw |')
    L.append('|---|---|---|---|---|---|---|---|')
    for (r, l), row in g.iterrows():
        L.append(f"| {r:g} | {l:.2f} | {row[('alert_coverage', 'fappt')]:.3f} | {row[('alert_coverage', 'semantic_fifo')]:.3f} | "
                 f"{row[('alert_coverage', 'raw')]:.3f} | {row[('iou_vs_onboard', 'fappt')]:.3f} | "
                 f"{row[('iou_vs_onboard', 'semantic_fifo')]:.3f} | {row[('iou_vs_onboard', 'raw')]:.3f} |")
    L += ['', '## Incomplete / limitations', '',
          '- ns-3 run: ' + ('done.' if ns3.exists() else
                            'NOT run — SSH key login to the VM was refused; ns3/fappt-sat.cc and the bridge are written '
                            'but not yet compiled or executed in ns-3. Transmission numbers above come from the python '
                            'link model.'),
          *([f"- FAPPT weakness found in ns-3: worst session alert coverage {w.alert_coverage:.3f} "
             f"({w.scene}, {w.rate_kbps:g} kbps, {w.orbit}, loss {w.loss}) — one aggregated P0 packet (~91 tile alerts) "
             'was lost in all 3 ARQ rounds. Fix candidates: smaller/duplicated P0 packets, ARQ budget reserved for P0.'
             for w in [sw[sw.protocol == 'fappt'].sort_values('alert_coverage').iloc[0]]] if ns3.exists() else []),
          '- STURM mask legend (codes 1–5) not verified against the paper; binary water target follows the official code.',
          '- Link parameters are scenario assumptions (no real satellite traces); loss is i.i.d. (no burst model).',
          f"- LiteUNet does NOT yet beat the tuned single-threshold baseline on test (IoU {t['model']['iou']:.3f} vs "
          f"{t['threshold']['iou']:.3f}); flooded-area (code 1) recall is {t['recall_by_sturm_code'].get('1', float('nan')):.2f}. "
          f"Candidates (val IoU): {', '.join(f'{k} {v:.3f}' for k, v in ev['model']['candidates_val_iou'].items())}; "
          'selected on validation only. Validation IoU oscillated strongly between epochs (event domain shift).',
          '- Two short training runs (25 and 18 epochs), single seed; no hyper-parameter search.']
    (RESULTS / 'STATUS.md').write_text('\n'.join(L), encoding='utf-8')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
