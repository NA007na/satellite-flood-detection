"""FAPPT flood semantic-communication dashboard (final, frozen detector).

Run:  streamlit run dashboard/app.py
Shows only numbers produced by the scripts in src/:
  detection  : outputs/results/test_eval_lag7/   (one-time test evaluation: threshold, original, filtered)
  pipeline   : outputs/results/final/            (frozen liteunet_lag7 -> codec -> FAPPT -> ns-3)
The 'live' tab runs the python link model in the browser session and says so; all sweep / packet-level
transmission results come from ns-3 (outputs/results/final/sweep_ns3.csv, packets_ns3.csv.gz).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from channel import PythonLink  # noqa: E402
from config import CACHE, RESULTS  # noqa: E402
from fappt import FLOOD_TILE_FRAC, Session, run_sessions  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from semantic import encode_tile  # noqa: E402
from simulate import DELAYS, SCENES, ground_reconstruct  # noqa: E402

FINAL = RESULTS / 'final'
TE = RESULTS / 'test_eval_lag7'

st.set_page_config(page_title='FAPPT · SAR flood semantic comms', layout='wide')

PROTO_COLOR = {'fappt': '#257de0', 'semantic_fifo': '#f47230', 'raw': '#00b894'}
PROTO_NAME = {'fappt': 'FAPPT (priority + adaptive + selective ARQ)', 'semantic_fifo': 'Semantic FIFO (no priority)',
              'raw': 'Raw SAR tiles (FIFO)'}
DET_NAME = {'liteunet_lag7': 'LiteUNet filtered (|gap|<7 d) — FROZEN', 'liteunet': 'LiteUNet original',
            'threshold': 'Threshold band1 < 0.23'}
DET_COLOR = {DET_NAME['liteunet_lag7']: '#257de0', DET_NAME['liteunet']: '#f47230', DET_NAME['threshold']: '#00b894'}
DET_ORDER = ['liteunet_lag7', 'liteunet', 'threshold']
WATER = np.array([37, 125, 224], np.uint8)
DRY = np.array([239, 239, 239], np.uint8)
ERR = {'tp': (37, 125, 224), 'fp': (236, 70, 71), 'fn': (244, 114, 48), 'tn': (239, 239, 239)}


# ------------------------------------------------------------------ data
@st.cache_data
def load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


@st.cache_data
def load_csv(path):
    p = Path(path)
    return pd.read_csv(p) if p.exists() else None


@st.cache_data
def load_packets(path):
    return pd.read_csv(path)


@st.cache_resource
def load_test():
    return dict(x=np.load(CACHE / 'test_x.npy', mmap_mode='r'), y=np.load(CACHE / 'test_y.npy', mmap_mode='r'),
                meta=pd.read_csv(CACHE / 'test_meta.csv'),
                prob_lag7=np.load(TE / 'test_prob_liteunet_lag7.npy', mmap_mode='r'),
                prob_orig=np.load(TE / 'test_prob_liteunet.npy', mmap_mode='r'))


@st.cache_resource
def scene_data(ev):
    """On-board pipeline input = FROZEN detector probabilities (saved during the one-time test evaluation)."""
    T = load_test()
    idx = T['meta'].index[T['meta'].event == ev].values
    p = T['prob_lag7'][idx].astype(np.float32) / 255
    encs = [encode_tile(pi) for pi in p]
    onboard = np.stack([e['mask'] for e in encs])
    return idx, encs, onboard, (np.asarray(T['y'][idx]) > 0)


def mosaic_layout(ev, max_px=900):
    meta = load_test()['meta']
    m = meta[meta.event == ev].reset_index(drop=True)
    epsg = m.epsg.mode()[0]
    sel = m.index[m.epsg == epsg].values
    col = ((m.x0[sel] - m.x0[sel].min()) / 1280).round().astype(int).values
    row = ((m.y0[sel].max() - m.y0[sel]) / 1280).round().astype(int).values
    ncols, nrows = col.max() + 1, row.max() + 1
    s = max(8, min(64, int(max_px / max(ncols, nrows))))
    s = 128 // (128 // s)
    return sel, row, col, nrows, ncols, s


def mosaic(ev, tiles_rgb):
    sel, row, col, nrows, ncols, s = mosaic_layout(ev)
    f = 128 // s
    img = np.full((nrows * s, ncols * s, 3), 255, np.uint8)
    for k, i in enumerate(sel):
        img[row[k] * s:(row[k] + 1) * s, col[k] * s:(col[k] + 1) * s] = tiles_rgb[i][::f, ::f]
    return img


def mask_rgb(m):
    return np.where(m[..., None], WATER, DRY).astype(np.uint8)


def err_rgb(pred, gt):
    out = np.zeros(pred.shape + (3,), np.uint8)
    for k, cond in (('tp', pred & gt), ('fp', pred & ~gt), ('fn', ~pred & gt), ('tn', ~pred & ~gt)):
        out[cond] = ERR[k]
    return out


def sar_rgb(x):
    v = np.clip((x - (-0.31)) / (0.54 + 0.31), 0, 1)
    return np.repeat((v * 255).astype(np.uint8)[..., None], 3, -1)


def show_img(img, caption):
    st.image(img, caption=caption, width='stretch', clamp=True)


def fmt_pct(v):
    return f'{100 * v:.1f}%'


# ------------------------------------------------------------------ header
st.title('Semantic Communication for Satellite-Based Flood Detection (SAR)')
st.caption('STURM-Flood Sentinel-1 · frozen LiteUNet (filtered) on-board segmentation · layered semantic codec · '
           'FAPPT transport · ns-3.45 satellite link (Ubuntu VM)')

te = load_json(TE / 'test_eval.json')
frozen = load_json(FINAL / 'FROZEN_DETECTOR.json')
valc = load_json(RESULTS / 'val_comparison.json')
sem = load_json(FINAL / 'semantic_stats.json')
sw_ns3 = load_csv(FINAL / 'sweep_ns3.csv')
sw_py = load_csv(FINAL / 'sweep_python.csv')

if te is None or frozen is None or sem is None or sw_ns3 is None:
    st.error('Final results missing in outputs/results/final or outputs/results/test_eval_lag7.')
    st.stop()

ov = te['overall']
c = st.columns(5)
c[0].metric('Frozen detector · test IoU', f"{ov['liteunet_lag7']['iou']:.3f}",
            f"{ov['liteunet_lag7']['iou'] - ov['threshold']['iou']:+.3f} vs threshold")
c[1].metric('Frozen detector · test precision / recall',
            f"{ov['liteunet_lag7']['precision']:.3f} / {ov['liteunet_lag7']['recall']:.3f}")
c[2].metric('Model size', f"{frozen['params'] / 1e6:.2f} M params", f"{frozen['test_one_time_evaluation']['ms_per_tile']:.2f} ms/tile")
tot_raw = sum(v['raw_bytes'] for v in sem.values())
tot_sem = sum(v['semantic_bytes'] for v in sem.values())
c[3].metric('Semantic compression', f'{tot_raw / tot_sem:,.0f}×', 'lossless vs on-board mask')
c[4].metric('Transmission results', 'ns-3.45', f"{len(sw_ns3)} sessions")

tabs = st.tabs(['1 · Flood detection', '2 · Semantic codec', '3 · Live transmission', '4 · ns-3 results',
                '5 · Status'])

# ------------------------------------------------------------------ tab 1
with tabs[0]:
    st.info('Three detectors, evaluated ONCE on the same 3,400 held-out test tiles (10 events). '
            '**Frozen for the pipeline: LiteUNet filtered** — chosen on validation IoU, not on test.')
    l, r = st.columns([1, 1])
    with l:
        st.subheader('Overall (test)')
        tab = pd.DataFrame({DET_NAME[k]: [ov[k]['iou'], ov[k]['precision'], ov[k]['recall'], ov[k]['f1'],
                                          te['macro_event_iou'][k],
                                          valc['results'][k if k != 'threshold' else 'threshold_band1']['val_iou']]
                            for k in DET_ORDER},
                           index=['Test IoU', 'Test precision', 'Test recall', 'Test F1', 'Test macro-event IoU',
                                  'Validation IoU (selection)'])
        st.dataframe(tab.style.format('{:.3f}'), width='stretch')
        st.caption(f"Params: LiteUNet {te['models']['liteunet']['params']:,} (both) · threshold 0. "
                   f"GPU inference: original {te['models']['liteunet']['ms_per_tile']:.2f} ms/tile, filtered "
                   f"{te['models']['liteunet_lag7']['ms_per_tile']:.2f} ms/tile ({te['checks']['gpu']}).")
        st.subheader('By label gap (floodmap vs SAR date)')
        lg = load_csv(TE / 'lag_groups.csv')
        lg['detector'] = lg.method.map(DET_NAME)
        lg['group'] = lg.group.map({'gap_lt_7d': 'gap < 7 days', 'gap_ge_7d': 'gap ≥ 7 days (EMSR265 only)'})
        st.dataframe(lg.pivot_table(index='detector', columns='group', values='iou').round(3), width='stretch')
    with r:
        pe = load_csv(TE / 'per_event.csv')
        d = pe.melt(id_vars=['event', 'country', 'tiles'], value_vars=[f'{k}_iou' for k in DET_ORDER],
                    var_name='method', value_name='IoU')
        d['method'] = d.method.str.replace('_iou', '', regex=False).map(DET_NAME)
        d['label'] = d.event + ' · ' + d.country + ' (' + d.tiles.astype(str) + ')'
        fig = px.bar(d, x='label', y='IoU', color='method', barmode='group', color_discrete_map=DET_COLOR,
                     category_orders={'method': [DET_NAME[k] for k in DET_ORDER]})
        fig.update_traces(marker_line_color='white', marker_line_width=1)
        fig.update_layout(height=420, xaxis_title=None, yaxis_range=[0, 1], legend_title=None, legend_orientation='h',
                          legend_y=1.12, margin=dict(t=60, b=10), title='Test IoU per event (tiles)')
        st.plotly_chart(fig, width='stretch')
    fig = go.Figure()
    for k, col in (('liteunet_lag7', '#257de0'), ('liteunet', '#f47230')):
        tl = load_csv(RESULTS / f'train_log_{k}.csv')
        if tl is not None:
            fig.add_scatter(x=tl.epoch, y=tl.val_iou, name=f'{DET_NAME[k]} · val IoU', line=dict(color=col, width=2))
    fig.add_hline(y=valc['results']['threshold_band1']['val_iou'], line=dict(color='#00b894', dash='dot'),
                  annotation_text='threshold val IoU')
    fig.update_layout(height=280, title='Validation IoU per epoch (checkpoint = best epoch)', yaxis_range=[0.3, 0.8],
                      xaxis_title='epoch', legend_title=None, margin=dict(t=40, b=10))
    st.plotly_chart(fig, width='stretch')

    st.subheader('Tile viewer (test)')
    T = load_test()
    meta = T['meta']
    ev_sel = st.selectbox('Event', sorted(meta.event.unique()), key='tv_ev')
    ids = meta.index[meta.event == ev_sel].values
    k = st.slider('Tile', 0, len(ids) - 1, 0)
    i = ids[k]
    g = np.asarray(T['y'][i]) > 0
    preds = {'threshold': np.asarray(T['x'][i, 1], np.float32) < 0.23,
             'liteunet': np.asarray(T['prob_orig'][i]) >= 128,
             'liteunet_lag7': np.asarray(T['prob_lag7'][i]) >= 128}
    cc = st.columns(5)
    with cc[0]:
        show_img(sar_rgb(np.asarray(T['x'][i, 1], np.float32)), f'SAR band1 · {meta.tile_id[i]}')
    with cc[1]:
        show_img(mask_rgb(g), f'Ground truth (water {g.mean():.1%})')
    for col_, kk in zip(cc[2:], ('threshold', 'liteunet', 'liteunet_lag7')):
        with col_:
            s = scores(*confusion(preds[kk], g))
            show_img(err_rgb(preds[kk], g), f"{DET_NAME[kk]} · IoU {s['iou']:.2f}")
    st.caption('Error maps: blue = correct water, red = false water, orange = missed water, grey = correct dry.')

# ------------------------------------------------------------------ tab 2
with tabs[1]:
    st.subheader('Layered semantic representation of the FROZEN detector output (per 128×128 tile = 1.28 km)')
    st.markdown('- **L0 alert** (8 B): flood %, flood bounding box, mean confidence, #flooded blocks\n'
                '- **L1 coarse** (32 B): 16×16 block-majority mask (80 m cells)\n'
                '- **L2 detail** (zlib): full-res bits of *boundary* blocks only → with L1 a lossless copy '
                'of the on-board mask\n- Raw SAR tile for comparison: 131,072 B (2 bands × float32)')
    rows = []
    for ev, v in sem.items():
        rows.append(dict(scene=ev, tiles=v['tiles'], flooded_tiles=v['flooded_tiles'], raw_MB=v['raw_bytes'] / 1e6,
                         L0_kB=v['layer_bytes']['L0'] / 1e3, L1_kB=v['layer_bytes']['L1'] / 1e3,
                         L2_kB=v['layer_bytes']['L2'] / 1e3, semantic_kB=v['semantic_bytes'] / 1e3,
                         ratio=v['compression_ratio'],
                         IoU_L0L1_vs_onboard=v['levels']['L0+L1']['iou_vs_onboard'],
                         IoU_full_vs_onboard=v['levels']['L0+L1+L2']['iou_vs_onboard'],
                         onboard_IoU_vs_GT=v['onboard_iou_vs_gt'], encode_ms_tile=v['encode_ms_per_tile']))
    sd = pd.DataFrame(rows)
    st.dataframe(sd.style.format({c_: '{:.3f}' for c_ in sd.columns if c_ not in ('scene', 'tiles', 'flooded_tiles')}
                                 | {'ratio': '{:,.0f}×'}), width='stretch')
    lb = sd.melt(id_vars='scene', value_vars=['L0_kB', 'L1_kB', 'L2_kB'], var_name='layer', value_name='kB')
    fig = px.bar(lb, x='scene', y='kB', color='layer', color_discrete_sequence=['#257de0', '#f47230', '#00b894'])
    fig.update_traces(marker_line_color='white', marker_line_width=2)
    fig.update_layout(height=320, title='Bytes per layer per scene (all tiles)', legend_title=None, margin=dict(t=40))
    st.plotly_chart(fig, width='stretch')

# ------------------------------------------------------------------ tab 3
with tabs[2]:
    st.subheader('Live pass simulation (interactive)')
    st.warning('This tab recomputes a pass in your browser session with the **python link model** '
               '(serialisation + propagation delay + i.i.d. loss) so you can move the sliders. '
               'It is NOT an ns-3 result — ns-3 results are in tab 4.')
    cc = st.columns(5)
    ev = cc[0].selectbox('Scene (test event)', SCENES)
    rate = cc[1].select_slider('Downlink rate (kbps)', [8, 16, 32, 64, 128, 256, 512, 1000], 32)
    orbit = cc[2].radio('Orbit', list(DELAYS), horizontal=True)
    loss = cc[3].slider('Packet loss', 0.0, 0.4, 0.05, 0.01)
    window = cc[4].slider('Pass window (s)', 5, 120, 30, 5)
    idx, encs, onboard, gt = scene_data(ev)
    link = dict(rate_bps=rate * 1e3, delay_s=DELAYS[orbit], loss=loss, deadline_s=float(window))
    sess = [Session(p, encs, link) for p in ('fappt', 'semantic_fifo', 'raw')]
    run_sessions(sess, PythonLink(seed=7))
    res = {}
    for s_ in sess:
        rec, alert_t, lvl = ground_reconstruct(s_, encs, onboard)
        flooded = [i_ for i_, e in enumerate(encs) if e['frac'] >= FLOOD_TILE_FRAC]
        res[s_.kind] = dict(rec=rec, alert=alert_t, lvl=lvl, s=s_,
                            cov=sum(i_ in alert_t for i_ in flooded) / max(1, len(flooded)),
                            iou_on=scores(*confusion(rec, onboard))['iou'], iou_gt=scores(*confusion(rec, gt))['iou'])
    mc = st.columns(3)
    for col_, k_ in zip(mc, ('fappt', 'semantic_fifo', 'raw')):
        r_ = res[k_]
        col_.markdown(f"**{PROTO_NAME[k_]}**")
        col_.metric('Flood alerts delivered', fmt_pct(r_['cov']))
        col_.metric('Map IoU vs on-board mask', f"{r_['iou_on']:.3f}")
        col_.metric('Map IoU vs ground truth', f"{r_['iou_gt']:.3f}")
        col_.caption(f"{sum(rr['sent'] for rr in r_['s'].rounds)} pkts sent in {len(r_['s'].rounds)} round(s), "
                     f"{len(r_['s'].delivered)} delivered · {sum(rr['bytes'] for rr in r_['s'].rounds) / 1e3:.1f} kB on air")
    st.markdown('**Reconstructed flood maps at the ground station** (largest same-projection block of the event)')
    ic = st.columns(5)
    with ic[0]:
        show_img(mosaic(ev, np.stack([mask_rgb(m_) for m_ in gt])), 'Ground truth')
    with ic[1]:
        show_img(mosaic(ev, np.stack([mask_rgb(m_) for m_ in onboard])), 'On-board: LiteUNet filtered (frozen)')
    for col_, k_ in zip(ic[2:], ('fappt', 'semantic_fifo', 'raw')):
        with col_:
            show_img(mosaic(ev, np.stack([mask_rgb(m_) for m_ in res[k_]['rec']])), PROTO_NAME[k_])
    f = res['fappt']
    lv = pd.Series(list(f['lvl'].values())).value_counts().rename_axis('decoded level').reset_index(name='tiles')
    l_, r_ = st.columns([1, 2])
    l_.markdown('**FAPPT decoded level per tile**')
    l_.dataframe(lv, width='stretch', hide_index=True)
    if f['s'].levels is not None:
        l_.caption(f"Adaptive plan: L0-only {int((f['s'].levels == 0).sum())}, +L1 {int((f['s'].levels == 1).sum())}, "
                   f"+L2 {int((f['s'].levels == 2).sum())} tiles (budget-driven)")
    tl_rows = []
    for k_ in ('fappt', 'semantic_fifo'):
        for p in res[k_]['s'].packets:
            if p.pid in res[k_]['s'].delivered:
                tl_rows.append(dict(protocol=PROTO_NAME[k_], t=res[k_]['s'].delivered[p.pid], bytes=p.size))
    if tl_rows:
        td = pd.DataFrame(tl_rows).sort_values('t')
        td['cum_kB'] = td.groupby('protocol').bytes.cumsum() / 1e3
        fig = px.line(td, x='t', y='cum_kB', color='protocol',
                      color_discrete_map={PROTO_NAME['fappt']: '#257de0', PROTO_NAME['semantic_fifo']: '#f47230'})
        fig.update_traces(line_width=2)
        fig.update_layout(height=300, title='Delivered payload over the pass (python link model)',
                          xaxis_title='time (s)', yaxis_title='kB delivered', legend_title=None, margin=dict(t=40),
                          hovermode='x unified')
        r_.plotly_chart(fig, width='stretch')

# ------------------------------------------------------------------ tab 4
with tabs[3]:
    info = load_json(FINAL / 'ns3_run_info.json')
    st.subheader('ns-3.45 channel sweep (frozen detector)')
    if info:
        st.caption(f"ns-{info['ns3_version']} · {info['program']} · binary {info['binary']} · {info['sessions']} sessions "
                   f"in {info['ns3_batch_calls']} batched ns-3 runs ({info['wall_seconds']} s, finished {info['finished']}) · "
                   f"{info['model']}")
    sweep = sw_ns3
    cc = st.columns(3)
    metric = cc[0].selectbox('Metric', ['alert_coverage', 'iou_vs_onboard', 'iou_vs_gt', 't_alert_50',
                                        'bytes_sent', 'retx_packets'])
    orb = cc[1].radio('Orbit ', sorted(sweep.orbit.unique()), horizontal=True)
    scs = cc[2].multiselect('Scenes', sorted(sweep.scene.unique()), sorted(sweep.scene.unique()))
    d = sweep[(sweep.orbit == orb) & sweep.scene.isin(scs)]
    g = d.groupby(['protocol', 'rate_kbps', 'loss'], as_index=False)[metric].mean()
    g['protocol_name'] = g.protocol.map(PROTO_NAME)
    g['rate'] = g.rate_kbps.map(lambda v: f'{v:g} kbps')
    fig = px.line(g, x='loss', y=metric, color='protocol_name', facet_col='rate', markers=True,
                  color_discrete_map={PROTO_NAME[k]: v for k, v in PROTO_COLOR.items()},
                  category_orders={'rate': [f'{v:g} kbps' for v in sorted(g.rate_kbps.unique())]})
    fig.update_traces(line_width=2, marker_size=8)
    fig.update_layout(height=380, legend_title=None, legend_orientation='h', legend_y=-0.25, margin=dict(t=40))
    fig.for_each_annotation(lambda a: a.update(text=a.text.split('=')[-1]))
    st.plotly_chart(fig, width='stretch')
    st.caption(f'ns-3 results · mean over selected scenes · pass window 30 s · {len(d)} sessions. '
               'alert_coverage = share of flooded tiles whose L0 alert (or full raw tile) arrived before the deadline; '
               'iou_vs_onboard = fidelity of the received map to the on-board (frozen) model mask; '
               'iou_vs_gt = received map vs ground truth.')
    with st.expander('Table (ns-3)'):
        st.dataframe(g.pivot_table(index=['rate_kbps', 'loss'], columns='protocol', values=metric).round(4),
                     width='stretch')
    if sw_py is not None:
        with st.expander('Cross-check: ns-3 vs python link model (same packet schedules)'):
            j = sw_ns3.merge(sw_py, on=['scene', 'rate_kbps', 'orbit', 'loss', 'protocol'], suffixes=('_ns3', '_py'))
            fig = px.scatter(j, x='iou_vs_onboard_py', y='iou_vs_onboard_ns3', color='protocol',
                             color_discrete_map=PROTO_COLOR, hover_data=['scene', 'rate_kbps', 'loss', 'orbit'])
            fig.add_shape(type='line', x0=0, y0=0, x1=1, y1=1, line=dict(color='#c2c2c2', dash='dot'))
            fig.update_traces(marker_size=8)
            fig.update_layout(height=360, margin=dict(t=20))
            st.plotly_chart(fig, width='stretch')
            st.caption('Differences come from different random loss realisations (ns-3 RNG vs numpy).')

    pk_path = FINAL / 'packets_ns3.csv.gz'
    if pk_path.exists():
        st.markdown('---')
        st.subheader('ns-3 packet-level trace')
        pk = load_packets(str(pk_path))
        cc = st.columns(5)
        p_sc = cc[0].selectbox('Scene ', sorted(pk.scene.unique()))
        p_rt = cc[1].selectbox('Rate (kbps)', sorted(pk.rate_kbps.unique()), index=0)
        p_or = cc[2].radio('Orbit  ', sorted(pk.orbit.unique()), horizontal=True)
        p_ls = cc[3].selectbox('Loss', sorted(pk.loss.unique()), index=3)
        p_pr = cc[4].selectbox('Protocol', ['fappt', 'semantic_fifo', 'raw'], format_func=lambda k: PROTO_NAME[k])
        q = pk[(pk.scene == p_sc) & (pk.rate_kbps == p_rt) & (pk.orbit == p_or) & (pk.loss == p_ls) &
               (pk.protocol == p_pr)].copy()
        if q.empty:
            st.info('No packets for this combination.')
        else:
            q['class'] = np.where(q.protocol == 'fappt', 'P' + q.cls.astype(str), 'FIFO')
            q['outcome'] = np.where(q.before_deadline, 'delivered', np.where(q.received, 'late', 'lost'))
            k1, k2, k3, k4 = st.columns(4)
            k1.metric('Packets sent (all rounds)', f'{len(q):,}')
            k2.metric('Delivered before deadline', f'{q.before_deadline.mean():.1%}')
            k3.metric('Lost by ns-3 error model', f'{(~q.received).mean():.1%}')
            k4.metric('Retransmissions', f"{int((q['round'] > 0).sum()):,}")
            fig = px.scatter(q, x='send_t', y='pid', color='outcome', symbol='class',
                             color_discrete_map={'delivered': '#257de0', 'lost': '#ec4647', 'late': '#f2a600'},
                             hover_data=['round', 'class', 'bytes', 'rx_t'])
            fig.update_traces(marker_size=5)
            fig.update_layout(height=360, xaxis_title='send time (s)', yaxis_title='packet id', legend_title=None,
                              margin=dict(t=20))
            st.plotly_chart(fig, width='stretch')
            st.dataframe(q.groupby(['round', 'class']).agg(packets=('pid', 'size'), bytes=('bytes', 'sum'),
                                                           delivered=('before_deadline', 'mean'),
                                                           last_rx_s=('rx_t', 'max')).round(3).reset_index(),
                         width='stretch', hide_index=True)

# ------------------------------------------------------------------ tab 5
with tabs[4]:
    sp = FINAL / 'STATUS.md'
    st.markdown(sp.read_text(encoding='utf-8') if sp.exists() else 'No status file.')
