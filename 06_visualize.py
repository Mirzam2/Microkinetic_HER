#!/usr/bin/env python3
"""
Step 6: Generate interactive Plotly dashboard from pipeline outputs.

Plotly.js is embedded directly in the HTML — no internet required.
Works on HPC clusters without network access.

Input  (falls back to illustrative data if missing):
  results/elementary/all_types.json
  results/vibs/summary.json

Output:
  results/report/dashboard.html   (~4 MB, open in any browser)
"""
from __future__ import annotations
import json, math, logging, sys
from datetime import datetime
from pathlib import Path
import numpy as np

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.io as pio
except ImportError:
    print("plotly is required:  pip install plotly --break-system-packages")
    sys.exit(1)

sys.path.insert(0, str(Path(__file__).parent))
from utils.io_helpers import setup_logging, load_config, load_json, ensure_dir

log = logging.getLogger("visualize")

kB   = 8.617333e-5
_nu0 = 5e12

PALETTE = ['#f59e0b','#b45309','#10b981','#6ee7b7','#3b82f6',
           '#8b5cf6','#7c3aed','#f43f5e','#ec4899','#14b8a6','#f97316','#64748b']

ILLUS_TYPES = [
    {"id":"A","E":0.000,"mult":6, "desc":"apical Mo–H",    "descL":"H above Mo vertex of octahedron",  "color":"#f59e0b","type_id":0},
    {"id":"B","E":0.212,"mult":8, "desc":"Mo₃ face",       "descL":"H above triangular Mo₃ face",      "color":"#b45309","type_id":1},
    {"id":"C","E":0.213,"mult":24,"desc":"Mo₂S₂ face",     "descL":"H above rectangular Mo₂S₂ face",   "color":"#10b981","type_id":2},
    {"id":"D","E":0.236,"mult":8, "desc":"S apical",       "descL":"H above apical S atom",             "color":"#6ee7b7","type_id":3},
    {"id":"E","E":0.236,"mult":4, "desc":"Mo–Mo bridge",   "descL":"H bridging adjacent Mo atoms",      "color":"#3b82f6","type_id":4},
    {"id":"F","E":0.253,"mult":4, "desc":"Mo–S bridge I",  "descL":"Mo–S bridge, type I",               "color":"#8b5cf6","type_id":5},
    {"id":"G","E":0.253,"mult":8, "desc":"Mo–S bridge II", "descL":"Mo–S bridge, type II",              "color":"#7c3aed","type_id":6},
    {"id":"H","E":0.383,"mult":8, "desc":"S₃ face",        "descL":"H above sulfur triangular face",    "color":"#f43f5e","type_id":7},
]
ILLUS_TRANS = [
    {"from":"A","to":"A","Ea_fwd":0.42,"Ea_bwd":0.42,"mult":4,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"cis apical hop"},
    {"from":"A","to":"B","Ea_fwd":0.24,"Ea_bwd":0.03,"mult":4,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"apical → Mo₃ face"},
    {"from":"A","to":"C","Ea_fwd":0.26,"Ea_bwd":0.05,"mult":8,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"apical → Mo₂S₂ face"},
    {"from":"A","to":"D","Ea_fwd":0.32,"Ea_bwd":0.08,"mult":4,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"apical Mo → apical S"},
    {"from":"B","to":"B","Ea_fwd":0.16,"Ea_bwd":0.16,"mult":3,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"Mo₃ face to adjacent face"},
    {"from":"B","to":"C","Ea_fwd":0.11,"Ea_bwd":0.11,"mult":6,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"Mo₃ → Mo₂S₂ shared edge"},
    {"from":"C","to":"C","Ea_fwd":0.08,"Ea_bwd":0.08,"mult":4,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"adjacent Mo₂S₂ faces"},
    {"from":"C","to":"D","Ea_fwd":0.19,"Ea_bwd":0.17,"mult":2,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"Mo₂S₂ → apical S"},
    {"from":"D","to":"E","Ea_fwd":0.10,"Ea_bwd":0.10,"mult":2,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"S apical → Mo–Mo bridge"},
    {"from":"E","to":"F","Ea_fwd":0.12,"Ea_bwd":0.11,"mult":2,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"Mo–Mo → Mo–S bridge I"},
    {"from":"F","to":"G","Ea_fwd":0.09,"Ea_bwd":0.09,"mult":2,"nu0_fwd":_nu0,"nu0_bwd":_nu0,"note":"Mo–S bridge I → II"},
]

T_SLIDER = [250, 300, 350, 400, 450, 500, 600, 700]
T_DENSE  = np.linspace(180, 900, 250)


# ── physics ────────────────────────────────────────────────────────────────────
def tst(Ea, nu0, T):
    return nu0 * math.exp(-Ea / (kB * T))

def compute_all(types, trans, T):
    E0 = min(t['E'] for t in types)
    kT = kB * T
    w  = [t['mult'] * math.exp(-(t['E'] - E0) / kT) for t in types]
    Z  = sum(w)
    p  = [wi / Z for wi in w]
    id2i = {t['id']: i for i, t in enumerate(types)}
    out  = [0.0] * len(types)
    for tr in trans:
        ai = id2i.get(tr['from']); bi = id2i.get(tr['to'])
        if ai is None or bi is None: continue
        kf = tr['mult'] * tst(tr['Ea_fwd'], tr.get('nu0_fwd', _nu0), T)
        kb = tr['mult'] * tst(tr['Ea_bwd'], tr.get('nu0_bwd', _nu0), T)
        if tr['from'] == tr['to']: out[ai] += kf
        else: out[ai] += kf; out[bi] += kb
    contrib = [p[i] * out[i] for i in range(len(types))]
    khop = sum(contrib)
    dom  = contrib.index(max(contrib)) if contrib else 0
    return {'p': p, 'out': out, 'contrib': contrib, 'khop': khop, 'dom': dom}

def _ea_color(ea, lo, hi):
    f = max(0., min(1., (ea - lo) / max(hi - lo, 1e-10)))
    return f'rgb({int(f*239+(1-f)*16)},{int(f*68+(1-f)*185)},80)'

def _edge_w(kf, lo, hi):
    if kf <= 0: return 0.5
    f = (math.log10(kf) - math.log10(lo)) / max(math.log10(hi) - math.log10(lo), 1e-10)
    return max(0.5, f * 7 + 0.5)


def _mk_eta10(dG_H: float, dG_H2: float | None, bep: dict,
              T_K: float, rho: float) -> float | None:
    """Single-site VH model → η₁₀ via BEP.  Returns None on failure."""
    if dG_H2 is None:
        return None
    try:
        from utils.microkinetics import CoupledHERModel, MicrokineticsConfig
        from utils.microkinetics import tafel_metrics as _tf
        kB_ev = 8.617333e-5
        mkcfg = MicrokineticsConfig(
            mechanism="VH",
            T_K=float(T_K),
            G0_V_eV=float(bep.get("G0_V_eV", 0.7)),
            G0_H_eV=float(bep.get("G0_H_eV", 0.7)),
            G0_T_eV=float(bep.get("G0_T_eV", 0.7)),
            G0_des_eV=float(bep.get("G0_des_eV", 0.0)),
            alpha=float(bep.get("alpha", 0.5)),
            nu_invs=float(bep.get("nu_invs", 1e13)),
            corr_H_eV=0.0, corr_H2_eV=0.0,
            sites_per_cm2=float(rho),
            weighting="uniform", p_H2_ref=0.0,
            solver_tol=1e-6, solver_maxiter=300, k_hop_scaling=1.0,
        )
        _t = [{"type_id": 0, "type_label": "S", "multiplicity": 1,
               "delta_E_from_lowest_eV": 0.0, "energy_eV": 0.0}]
        model = CoupledHERModel(
            types=_t, transitions=[], hop_at_T={},
            dG_ads_H={0: dG_H}, dG_ads_H2={0: dG_H2},
            cfg=mkcfg,
        )
        U_grid = np.arange(-0.70, 0.02, 0.02)
        sweep  = model.sweep_U(U_grid)
        m      = _tf(sweep["U_grid"], sweep["J_total"])
        return m.get("eta10_V")
    except Exception:
        return None

def _sci(k):
    if k <= 0 or not math.isfinite(k): return '—'
    e = int(math.floor(math.log10(abs(k))))
    sup = str(e).translate(str.maketrans('-0123456789','⁻⁰¹²³⁴⁵⁶⁷⁸⁹'))
    return f'{k/10**e:.2f}×10{sup}'

def _bezier(x0, y0, x1, y1, n=30):
    cx = (x0+x1)/2 - (y1-y0)*0.25
    cy = (y0+y1)/2 + (x1-x0)*0.25
    t  = np.linspace(0, 1, n)
    return ((1-t)**2*x0 + 2*(1-t)*t*cx + t**2*x1).tolist(), \
           ((1-t)**2*y0 + 2*(1-t)*t*cy + t**2*y1).tolist()


# ── data extraction ────────────────────────────────────────────────────────────
def extract_viz_data(cfg):
    res    = Path(cfg['io']['results_dir'])
    types_f = res / 'elementary' / 'all_types.json'
    vibs_f  = res / 'vibs'       / 'summary.json'
    status  = 'illustrative'; sources = []

    raw_types = None
    if types_f.is_file():
        try:
            raw = load_json(types_f)
            raw_types = [t for t in raw.get('types', [])
                         if t.get('energy_eV') is not None
                         and t.get('multiplicity')
                         and t.get('delta_E_from_lowest_eV', 0) < 0.70]
            if raw_types:
                raw_types.sort(key=lambda t: t['energy_eV'])
                status = 'partial'; sources.append(str(types_f))
        except Exception as e:
            log.warning("types file: %s", e)

    if raw_types:
        types = [{
            'id': t.get('type_label', f'T{i}'),
            'E': round(float(t.get('delta_E_from_lowest_eV', 0)), 6),
            'mult': int(t.get('multiplicity', 1)),
            'desc': f'ΔE={t.get("delta_E_from_lowest_eV",0):.3f} eV',
            'descL': (f'type {t.get("type_label","?")} · '
                      f'ΔE={t.get("delta_E_from_lowest_eV",0):.3f} eV · '
                      f'mult={t.get("multiplicity",1)}'),
            'color': PALETTE[i % len(PALETTE)],
            'type_id': int(t.get('type_id', i)),
        } for i, t in enumerate(raw_types)]
    else:
        types = ILLUS_TYPES

    lbl_map = {t['type_id']: t['id'] for t in types}
    trans   = []

    if vibs_f.is_file():
        try:
            vibs = load_json(vibs_f)
            for tr in vibs.get('transitions', []):
                if tr.get('nu0_fwd_invs') is None: continue
                la = lbl_map.get(tr.get('type_alpha'))
                lb = lbl_map.get(tr.get('type_beta'))
                if la is None or lb is None: continue
                trans.append({
                    'from': la, 'to': lb,
                    'Ea_fwd': round(float(tr['Ea_fwd_eV']), 4),
                    'Ea_bwd': round(float(tr['Ea_bwd_eV']), 4),
                    'mult': int(tr.get('multiplicity') or 1),
                    'nu0_fwd': float(tr['nu0_fwd_invs']),
                    'nu0_bwd': float(tr['nu0_bwd_invs']),
                    'note': tr.get('segment_id', ''),
                    'imag_cm': tr.get('imag_freq_at_saddle_cm'),
                })
            if trans: status = 'computed'; sources.append(str(vibs_f))
        except Exception as e:
            log.warning("vibs file: %s", e)

    if not trans: trans = ILLUS_TRANS

    return {
        'types': types, 'transitions': trans,
        'k_HER': float(cfg['analysis'].get('k_HER_reference_invs', 4000.0)),
        'k_HER_label': cfg['analysis'].get('k_HER_eta_label', 'η = η₁₀'),
        'data_status': status,
        'generated': datetime.now().strftime('%Y-%m-%d %H:%M'),
        'sources': sources,
        'cluster': Path(cfg['geometry']['cluster_file']).stem,
    }


# ── Figure 1: Arrhenius ────────────────────────────────────────────────────────
def fig_arrhenius(types, trans, k_HER, k_HER_label):
    id2color = {t['id']: t['color'] for t in types}
    fig = go.Figure()
    for tr in trans:
        nu0_f = tr.get('nu0_fwd', _nu0)
        ks    = np.array([tst(tr['Ea_fwd'], nu0_f, T) for T in T_DENSE])
        mask  = ks > 0
        if not mask.any(): continue
        dash  = 'dot' if tr['from'] == tr['to'] else 'solid'
        fig.add_trace(go.Scatter(
            x=(1000/T_DENSE)[mask], y=np.log10(ks[mask]),
            mode='lines',
            name=f"{tr['from']}→{tr['to']}",
            line=dict(color=id2color.get(tr['from'],'#888'),
                      width=2.0 if tr['from']==tr['to'] else 1.3, dash=dash),
            hovertemplate=(
                f"<b>{tr['from']}→{tr['to']}</b>  "
                f"Eₐ={tr['Ea_fwd']:.3f} eV  ν₀={tr.get('nu0_fwd',_nu0):.1e} s⁻¹<br>"
                "T = %{customdata:.0f} K  →  log₁₀(k) = %{y:.2f}<extra></extra>"
            ),
            customdata=T_DENSE[mask],
        ))
    khop = np.array([compute_all(types, trans, T)['khop'] for T in T_DENSE])
    mask = khop > 0
    fig.add_trace(go.Scatter(
        x=(1000/T_DENSE)[mask], y=np.log10(khop[mask]),
        mode='lines', name='⟨k_hop⟩',
        line=dict(color='rgba(220,220,230,.9)', width=2.5, dash='dash'),
        hovertemplate="<b>⟨k_hop⟩</b>  T=%{customdata:.0f} K  log₁₀(k)=%{y:.2f}<extra></extra>",
        customdata=T_DENSE[mask],
    ))
    if k_HER > 0:
        fig.add_hline(y=math.log10(k_HER), line_dash='dot',
                      line_color='#ef4444', line_width=2,
                      annotation_text=f' k_HER = {k_HER:.0e} s⁻¹  ({k_HER_label})',
                      annotation_position='top right',
                      annotation_font=dict(color='#ef4444', size=11))
    fig.update_layout(
        title=dict(text='Arrhenius — H surface-diffusion rates', x=0.5),
        xaxis=dict(title='1000 / T  (K⁻¹)', gridcolor='#1e1e35'),
        yaxis=dict(title='log₁₀(k / s⁻¹)', gridcolor='#1e1e35'),
        template='plotly_dark', height=460, hovermode='x',
        legend=dict(font_size=10, bgcolor='rgba(0,0,0,.5)'),
        margin=dict(t=60,b=50,l=70,r=20),
        paper_bgcolor='#0d0d14', plot_bgcolor='#0d0d14',
    )
    return fig


# ── Figure 2: Energy landscape + populations (T slider) ───────────────────────
def fig_population(types, trans):
    ids    = [t['id']    for t in types]
    colors = [t['color'] for t in types]
    mults  = [t['mult']  for t in types]
    dE     = [t['E']     for t in types]
    maxM   = max(mults)

    fig = make_subplots(rows=1, cols=3,
        subplot_titles=['Energy landscape', 'Population  p(T)', 'Contribution to ⟨k_hop⟩'],
        horizontal_spacing=0.09, column_widths=[0.30, 0.33, 0.37])

    # energy bands (static)
    for i, t in enumerate(types):
        bw = max(0.07, t['mult']/maxM*0.82)
        fig.add_trace(go.Bar(
            x=[t['id']], y=[0.02],
            base=t['E']-0.01,
            marker_color=t['color'],
            width=bw,
            showlegend=False,
            hovertemplate=(
                f"<b>type {t['id']}  ×{t['mult']}</b><br>"
                f"{t.get('descL',t['desc'])}<br>"
                f"ΔE = {t['E']:.4f} eV<extra></extra>"
            ),
            name=t['id'],
        ), row=1, col=1)

    T0 = T_SLIDER[0]
    d0 = compute_all(types, trans, T0)
    n  = len(types)

    fig.add_trace(go.Bar(
        x=ids, y=d0['p'], marker_color=colors, name='pop', showlegend=False,
        hovertemplate='type %{x}: p = %{y:.5f}<extra></extra>',
    ), row=1, col=2)

    fig.add_trace(go.Bar(
        x=ids, y=d0['contrib'], marker_color=colors, name='contrib', showlegend=False,
        hovertemplate='type %{x}: %{y:.2e} s⁻¹<extra></extra>',
    ), row=1, col=3)

    pop_idx = n   # trace index for pop bar
    con_idx = n+1 # trace index for contrib bar

    frames = []
    for T in T_SLIDER:
        d = compute_all(types, trans, T)
        frames.append(go.Frame(
            data=[
                go.Bar(y=d['p'],      hovertemplate='type %{x}: p = %{y:.5f}<extra></extra>'),
                go.Bar(y=d['contrib'],hovertemplate='type %{x}: %{y:.2e} s⁻¹<extra></extra>'),
            ],
            name=str(T), traces=[pop_idx, con_idx],
            layout=go.Layout(title=dict(text=(
                f'T = {T} K  ·  ⟨k_hop⟩ = {_sci(d["khop"])} s⁻¹  ·  '
                f'dominant type: {types[d["dom"]]["id"]} ({types[d["dom"]]["desc"]})'
            ))),
        ))
    fig.frames = frames

    sliders = [dict(
        active=0,
        currentvalue=dict(prefix='T = ', suffix=' K', font=dict(size=12)),
        steps=[dict(args=[[str(T)], dict(frame=dict(duration=0,redraw=True),
                                          mode='immediate')],
                    label=str(T), method='animate') for T in T_SLIDER],
        pad=dict(t=55), len=0.92, x=0.04,
    )]
    fig.update_layout(
        title=dict(text=(
            f'T = {T0} K  ·  ⟨k_hop⟩ = {_sci(d0["khop"])} s⁻¹  ·  '
            f'dominant: {types[d0["dom"]]["id"]} ({types[d0["dom"]]["desc"]})'
        ), x=0.5),
        template='plotly_dark', sliders=sliders, height=410,
        margin=dict(t=80,b=80,l=60,r=20),
        paper_bgcolor='#0d0d14', plot_bgcolor='#0d0d14', bargap=0.18,
    )
    fig.update_xaxes(showticklabels=False, showgrid=False, row=1, col=1)
    fig.update_yaxes(title_text='ΔE (eV)',  gridcolor='#1e1e35', row=1, col=1)
    fig.update_yaxes(title_text='p(T)',     gridcolor='#1e1e35', row=1, col=2)
    fig.update_yaxes(title_text='contrib (s⁻¹)', gridcolor='#1e1e35',
                     type='log', row=1, col=3)
    return fig


# ── Figure 3: Transition network (T slider) ───────────────────────────────────
def fig_network(types, trans):
    n      = len(types)
    R      = 1.3
    angles = [2*math.pi*i/n - math.pi/2 for i in range(n)]
    pos    = {t['id']: (R*math.cos(a), R*math.sin(a)) for t, a in zip(types, angles)}
    id2mult  = {t['id']: t['mult']  for t in types}
    id2color = {t['id']: t['color'] for t in types}

    norm_e = [tr for tr in trans if tr['from'] != tr['to']]
    self_e = [tr for tr in trans if tr['from'] == tr['to']]

    all_kf = {T: [tst(tr['Ea_fwd'], tr.get('nu0_fwd',_nu0), T) for tr in norm_e]
              for T in T_SLIDER}
    flat   = [k for ks in all_kf.values() for k in ks if k > 0]
    kf_lo  = min(flat) if flat else 1.0
    kf_hi  = max(flat) if flat else 1e13
    ea_lo  = min(tr['Ea_fwd'] for tr in trans) if trans else 0
    ea_hi  = max(tr['Ea_fwd'] for tr in trans) if trans else 1

    T0 = T_SLIDER[0]
    d0 = compute_all(types, trans, T0)

    fig = go.Figure()

    # edge traces
    for ei, tr in enumerate(norm_e):
        xs, ys = _bezier(*pos[tr['from']], *pos[tr['to']])
        kf   = all_kf[T0][ei]
        imag = f"ω_imag = {tr['imag_cm']:.0f} cm⁻¹<br>" if tr.get('imag_cm') else ''
        hover = (f"<b>{tr['from']} → {tr['to']}</b><br>"
                 f"{tr.get('note','')}<br>"
                 f"Eₐ(fwd)={tr['Ea_fwd']:.3f}  Eₐ(bwd)={tr['Ea_bwd']:.3f} eV<br>"
                 f"mult={tr['mult']}  ν₀={tr.get('nu0_fwd',_nu0):.1e} s⁻¹<br>"
                 f"{imag}<b>k_fwd = {_sci(kf)} s⁻¹</b>")
        fig.add_trace(go.Scatter(
            x=xs, y=ys, mode='lines',
            line=dict(color=_ea_color(tr['Ea_fwd'],ea_lo,ea_hi),
                      width=_edge_w(kf,kf_lo,kf_hi)),
            hovertext=[hover]*30, hoverinfo='text',
            showlegend=False, name=f"{tr['from']}→{tr['to']}",
        ))
    N_edge = len(norm_e)

    # self-loop markers
    for tr in self_e:
        x, y = pos[tr['from']]
        ro = math.sqrt(id2mult[tr['from']])*0.08 + 0.28
        kf = tst(tr['Ea_fwd'], tr.get('nu0_fwd',_nu0), T0)
        fig.add_trace(go.Scatter(
            x=[x], y=[y+ro], mode='markers+text',
            marker=dict(size=12, symbol='circle-open',
                        color=id2color.get(tr['from'],'white'),
                        line=dict(width=2)),
            text=['↺'], textposition='top center', textfont=dict(size=15),
            hovertext=(f"<b>{tr['from']}→{tr['from']}</b>  intra-type<br>"
                       f"Eₐ={tr['Ea_fwd']:.3f} eV  mult={tr['mult']}<br>"
                       f"<b>k = {_sci(kf)} s⁻¹</b>"),
            hoverinfo='text', showlegend=False,
        ))
    N_self = len(self_e)

    node_idx = N_edge + N_self

    def node_hover(d, T):
        return [
            f"<b>Type {t['id']}</b>  ×{t['mult']}<br>"
            f"{t.get('descL',t['desc'])}<br>"
            f"ΔE = {t['E']:.4f} eV<br>"
            f"<b>p({T}K) = {d['p'][i]*100:.2f}%</b><br>"
            f"k_out = {_sci(d['out'][i])} s⁻¹"
            for i, t in enumerate(types)
        ]

    # node trace
    fig.add_trace(go.Scatter(
        x=[pos[t['id']][0] for t in types],
        y=[pos[t['id']][1] for t in types],
        mode='markers+text',
        marker=dict(size=[math.sqrt(t['mult'])*10+22 for t in types],
                    color=[t['color'] for t in types],
                    line=dict(color='white', width=2.5)),
        text=[t['id'] for t in types],
        textfont=dict(color='white', size=13, family='Courier New,monospace'),
        textposition='middle center',
        hovertext=node_hover(d0, T0), hoverinfo='text',
        showlegend=False,
    ))
    # mult labels
    fig.add_trace(go.Scatter(
        x=[pos[t['id']][0] for t in types],
        y=[pos[t['id']][1]-math.sqrt(t['mult'])*0.09-0.24 for t in types],
        mode='text', text=[f'×{t["mult"]}' for t in types],
        textfont=dict(size=9, color='rgba(140,140,160,.6)'),
        hoverinfo='skip', showlegend=False,
    ))

    # frames
    frames = []
    for T in T_SLIDER:
        kf_T = all_kf[T]; dT = compute_all(types, trans, T)
        fdata, ftrace = [], []
        for ei, tr in enumerate(norm_e):
            kf = kf_T[ei]
            xs, ys = _bezier(*pos[tr['from']], *pos[tr['to']])
            imag = f"ω_imag={tr['imag_cm']:.0f} cm⁻¹<br>" if tr.get('imag_cm') else ''
            hover = (f"<b>{tr['from']} → {tr['to']}</b><br>"
                     f"{tr.get('note','')}<br>"
                     f"Eₐ(fwd)={tr['Ea_fwd']:.3f}  Eₐ(bwd)={tr['Ea_bwd']:.3f} eV<br>"
                     f"mult={tr['mult']}  ν₀={tr.get('nu0_fwd',_nu0):.1e} s⁻¹<br>"
                     f"{imag}<b>k_fwd = {_sci(kf)} s⁻¹</b>")
            fdata.append(go.Scatter(x=xs, y=ys,
                                    line=dict(width=_edge_w(kf,kf_lo,kf_hi)),
                                    hovertext=[hover]*30))
            ftrace.append(ei)
        fdata.append(go.Scatter(hovertext=node_hover(dT, T)))
        ftrace.append(node_idx)
        frames.append(go.Frame(
            data=fdata, name=str(T), traces=ftrace,
            layout=go.Layout(title=dict(text=(
                f'Transition network  T = {T} K  ·  '
                f'⟨k_hop⟩ = {_sci(dT["khop"])} s⁻¹  ·  '
                f'dominant: {types[dT["dom"]]["id"]}'
            ))),
        ))
    fig.frames = frames

    sliders = [dict(
        active=0,
        currentvalue=dict(prefix='T = ', suffix=' K', font=dict(size=12)),
        steps=[dict(args=[[str(T)], dict(frame=dict(duration=0,redraw=True),
                                          mode='immediate')],
                    label=str(T), method='animate') for T in T_SLIDER],
        pad=dict(t=60), len=0.92, x=0.04,
    )]
    fig.update_layout(
        title=dict(text=(f'Transition network  T = {T0} K  ·  '
                         f'⟨k_hop⟩ = {_sci(d0["khop"])} s⁻¹  ·  '
                         f'dominant: {types[d0["dom"]]["id"]}'), x=0.5),
        template='plotly_dark', sliders=sliders, height=600,
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-2.1,2.1]),
        yaxis=dict(showgrid=False, showticklabels=False, zeroline=False, range=[-2.2,2.4],
                   scaleanchor='x'),
        margin=dict(t=80,b=80,l=20,r=20),
        paper_bgcolor='#0a0a12', plot_bgcolor='#0a0a12',
    )
    return fig


# ── Figure 4: H sites 3-D scatter ────────────────────────────────────────────
def _parse_xyz_backbone(xyz_path: Path) -> dict:
    """Parse Mo/S positions from first frame of an XYZ file (no ASE needed)."""
    result: dict = {'Mo': [], 'S': []}
    try:
        lines = xyz_path.read_text(encoding='utf-8').splitlines()
        n = int(lines[0].strip())
        for line in lines[2:2 + n]:
            parts = line.split()
            if len(parts) < 4:
                continue
            sym = parts[0]
            if sym in result:
                result[sym].append([float(parts[1]), float(parts[2]), float(parts[3])])
    except Exception as e:
        log.warning("_parse_xyz_backbone: %s", e)
    return result


def fig_sites_3d(cfg: dict) -> go.Figure:
    """Figure 4 — 3-D scatter of all H adsorption sites per type on cluster backbone."""
    res      = Path(cfg['io']['results_dir'])
    types_f  = res / 'orbits' / 'types.json'
    minima_f = res / 'minima' / 'summary.json'
    bare_f   = res / 'minima' / 'reference_bare.xyz'

    def _empty(msg: str) -> go.Figure:
        f = go.Figure()
        f.add_annotation(text=msg, xref='paper', yref='paper', x=0.5, y=0.5,
                         showarrow=False, font=dict(size=14, color='#888'))
        f.update_layout(title=dict(text='H sites per type', x=0.5),
                        template='plotly_dark', height=520,
                        paper_bgcolor='#0d0d14')
        return f

    if not types_f.is_file() or not minima_f.is_file():
        return _empty('Run steps 1–1.5 first (results/orbits/ and results/minima/ missing)')

    try:
        types_data  = load_json(types_f)
        minima_data = load_json(minima_f)
    except Exception as e:
        log.warning("fig_sites_3d: %s", e)
        return _empty(f'Could not read site data: {e}')

    # site_id → H position
    site_pos: dict = {}
    for m in minima_data.get('minima', []):
        sid = m.get('site_id')
        hp  = m.get('h_position_cluster_frame')
        if sid is not None and hp:
            site_pos[sid] = hp

    fig = go.Figure()

    # backbone: Mo (grey) and S (yellow)
    if bare_f.is_file():
        backbone = _parse_xyz_backbone(bare_f)
        for sym, color, size in [('Mo', '#9ca3af', 14), ('S', '#fcd34d', 11)]:
            pts = backbone.get(sym, [])
            if pts:
                xs, ys, zs = zip(*pts)
                fig.add_trace(go.Scatter3d(
                    x=list(xs), y=list(ys), z=list(zs),
                    mode='markers',
                    marker=dict(size=size, color=color, opacity=0.85,
                                line=dict(color='rgba(255,255,255,0.15)', width=1)),
                    name=sym,
                    hovertemplate=sym + '  (%{x:.2f}, %{y:.2f}, %{z:.2f})<extra></extra>',
                ))

    # H sites, one trace per type
    for i, t in enumerate(types_data.get('types', [])):
        lbl        = t.get('type_label', f'T{i}')
        dE         = float(t.get('delta_E_from_lowest_eV', 0.0))
        mult       = int(t.get('multiplicity', 1))
        color      = PALETTE[i % len(PALETTE)]
        member_ids = t.get('member_site_ids', [])
        pts        = [site_pos[sid] for sid in member_ids if sid in site_pos]
        if not pts:
            rp = t.get('h_position_representative')
            if rp:
                pts = [rp]
        if not pts:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        zs = [p[2] for p in pts]
        hover = [
            f'<b>Type {lbl}</b>  ×{mult}<br>'
            f'ΔE = {dE:.3f} eV<br>'
            f'site_id = {member_ids[j] if j < len(member_ids) else "?"}'
            '<extra></extra>'
            for j in range(len(pts))
        ]
        fig.add_trace(go.Scatter3d(
            x=xs, y=ys, z=zs,
            mode='markers',
            marker=dict(size=6, color=color, opacity=0.90,
                        line=dict(color='white', width=0.8)),
            name=f'H  {lbl}  ΔE={dE:.3f} eV  ×{mult}',
            hovertemplate=hover,
        ))

    n_types = len(types_data.get('types', []))
    n_sites = len(site_pos)
    cluster = Path(cfg['geometry']['cluster_file']).stem
    fig.update_layout(
        title=dict(text=f'{cluster} — H sites: {n_types} types, {n_sites} minima', x=0.5),
        scene=dict(
            xaxis=dict(title='x (Å)', gridcolor='#1e1e35', backgroundcolor='#0a0a12'),
            yaxis=dict(title='y (Å)', gridcolor='#1e1e35', backgroundcolor='#0a0a12'),
            zaxis=dict(title='z (Å)', gridcolor='#1e1e35', backgroundcolor='#0a0a12'),
            bgcolor='#0a0a12',
            aspectmode='data',
        ),
        template='plotly_dark', height=580,
        legend=dict(font_size=10, bgcolor='rgba(0,0,0,.5)', x=0.01, y=0.99),
        margin=dict(t=60, b=20, l=0, r=0),
        paper_bgcolor='#0d0d14',
    )
    return fig


# ── Figure 5: Microkinetics (Tafel / coverages / j-decomposition) ────────────

def _load_microkinetics(cfg: dict):
    """Return (j_data, cov_data, metrics, summary) or None if not available."""
    res  = Path(cfg["io"]["results_dir"])
    mdir = res / "microkinetics"
    if not (mdir / "summary.json").is_file():
        return None
    try:
        import csv as _csv
        summary = load_json(mdir / "summary.json")

        j_data = {}
        with open(mdir / "j_vs_U.csv") as f:
            reader = _csv.DictReader(f)
            for row in reader:
                for k, v in row.items():
                    j_data.setdefault(k, []).append(float(v))

        cov_data = {}
        with open(mdir / "coverages.csv") as f:
            reader = _csv.DictReader(f)
            for row in reader:
                for k, v in row.items():
                    cov_data.setdefault(k, []).append(float(v))

        metrics = load_json(mdir / "tafel_metrics.json")
        return j_data, cov_data, metrics, summary
    except Exception as e:
        log.warning("fig_microkinetics: could not load data: %s", e)
        return None


def fig_microkinetics(cfg: dict) -> go.Figure:
    """
    Figure 5 — three-panel microkinetics dashboard.
    Panel 1: Tafel plot  (log|J| vs η)
    Panel 2: Coverages θ_H,α and θ_H2,α vs U
    Panel 3: Current decomposition |J_X| vs U
    """
    data = _load_microkinetics(cfg)

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=[
            "Tafel plot",
            "Coverages vs U",
            "Current decomposition",
        ],
        horizontal_spacing=0.10,
    )

    def _red_badge(msg: str) -> go.Figure:
        f = go.Figure()
        f.add_annotation(
            text=f"<b style='color:#ef4444'>Step 075 + 08 not run</b><br>{msg}",
            xref="paper", yref="paper", x=0.5, y=0.5,
            showarrow=False, font=dict(size=13, color="#ef4444"),
            bgcolor="#1a0a0a", bordercolor="#ef4444",
        )
        f.update_layout(title=dict(text="Coupled microkinetics (not computed)", x=0.5),
                        template="plotly_dark", height=420,
                        paper_bgcolor="#0d0d14")
        return f

    if data is None:
        return _red_badge(
            "Run: python 075_h2_minima.py && python 08_microkinetics.py"
        )

    j_data, cov_data, metrics, summary = data
    U_arr  = np.array(j_data["U_V"])
    J_tot  = np.array(j_data["J_total_mA_cm2"])
    J_V    = np.array(j_data.get("J_V_mA_cm2", np.zeros_like(U_arr)))
    J_H    = np.array(j_data.get("J_H_mA_cm2", np.zeros_like(U_arr)))
    J_T    = np.array(j_data.get("J_T_mA_cm2", np.zeros_like(U_arr)))
    J_des  = np.array(j_data.get("J_des_mA_cm2", np.zeros_like(U_arr)))

    eta = -U_arr  # overpotential (positive for cathodic)

    # ── Panel 1: Tafel ────────────────────────────────────────────────────────
    pos = J_tot > 0
    if pos.any():
        fig.add_trace(go.Scatter(
            x=eta[pos], y=np.log10(J_tot[pos]),
            mode="lines", name="J_total",
            line=dict(color="#10b981", width=2.5),
            hovertemplate="η=%{x:.3f} V  log|J|=%{y:.2f}<extra>J_total</extra>",
        ), row=1, col=1)

    # Tafel fit overlay
    eta10 = metrics.get("eta10_V")
    slope = metrics.get("tafel_slope_mVdec")
    j0    = metrics.get("j0_mA_cm2")
    if j0 and slope and eta10 is not None:
        eta_fit = np.linspace(0, eta10 * 1.3, 60)
        log_J_fit = np.log10(j0) + eta_fit / (slope / 1000.0) * np.log10(math.e) * math.log(10)
        # actually: log|J| = log(j0) + eta * log10(e) / (b/1000)
        log_J_fit2 = np.log10(j0) + eta_fit * (1000.0 / slope) * math.log10(math.e)
        fig.add_trace(go.Scatter(
            x=eta_fit, y=log_J_fit2,
            mode="lines", name=f"Tafel fit ({slope:.0f} mV/dec)",
            line=dict(color="#f59e0b", width=1.5, dash="dash"),
            hovertemplate="η=%{x:.3f} V<extra>Tafel fit</extra>",
        ), row=1, col=1)
        fig.add_vline(x=abs(eta10), line_dash="dot", line_color="#ef4444",
                      line_width=1.5, row=1, col=1)
        fig.add_annotation(
            x=abs(eta10), y=1.0, xref="x", yref="paper",
            text=f"η₁₀={abs(eta10)*1000:.0f} mV",
            showarrow=True, arrowhead=2, font=dict(size=10, color="#ef4444"),
            row=1, col=1,
        )

    # k_HER reference
    k_HER_ref = float(cfg["analysis"].get("k_HER_reference_invs", 4e3))
    rho = float(cfg.get("microkinetics", {}).get("density", {}).get("sites_per_cm2", 1e14))
    _e_local = 1.60218e-19
    J_HER_ref = k_HER_ref * 2.0 * _e_local * rho * 1e3  # mA/cm²
    if J_HER_ref > 0:
        fig.add_hline(y=math.log10(J_HER_ref), line_dash="dot",
                      line_color="#6366f1", line_width=1.5,
                      annotation_text=f" k_HER ref = {k_HER_ref:.0e} s⁻¹",
                      annotation_font=dict(color="#6366f1", size=10),
                      annotation_position="top right",
                      row=1, col=1)

    # ── Panel 2: coverages ────────────────────────────────────────────────────
    U_cov = np.array(cov_data.get("U_V", U_arr))
    cov_keys = [k for k in cov_data if k != "U_V"]
    type_labels = sorted({k.split("_", 2)[-1] for k in cov_keys})

    for j, lbl in enumerate(type_labels):
        color = PALETTE[j % len(PALETTE)]
        kH  = f"theta_H_{lbl}"
        kH2 = f"theta_H2_{lbl}"
        if kH in cov_data:
            fig.add_trace(go.Scatter(
                x=U_cov, y=cov_data[kH],
                mode="lines", name=f"θ_H  {lbl}",
                line=dict(color=color, width=1.8),
                hovertemplate=f"U=%{{x:.3f}} V  θ_H={lbl}=%{{y:.4f}}<extra></extra>",
            ), row=1, col=2)
        if kH2 in cov_data:
            fig.add_trace(go.Scatter(
                x=U_cov, y=cov_data[kH2],
                mode="lines", name=f"θ_H₂ {lbl}",
                line=dict(color=color, width=1.3, dash="dot"),
                hovertemplate=f"U=%{{x:.3f}} V  θ_H2={lbl}=%{{y:.4f}}<extra></extra>",
            ), row=1, col=2)

    # ── Panel 3: j-decomposition ──────────────────────────────────────────────
    channels = [
        ("J_V_mA_cm2",   "|J_V|  (Volmer)",    "#3b82f6"),
        ("J_H_mA_cm2",   "|J_H|  (Heyrovsky)", "#10b981"),
        ("J_T_mA_cm2",   "|J_T|  (Tafel)",     "#f59e0b"),
        ("J_des_mA_cm2", "|J_des| (desorption)","#8b5cf6"),
    ]
    for key, label, color in channels:
        arr = np.abs(np.array(j_data.get(key, np.zeros_like(U_arr))))
        pos_mask = arr > 0
        if pos_mask.any():
            fig.add_trace(go.Scatter(
                x=U_arr[pos_mask], y=np.log10(arr[pos_mask]),
                mode="lines", name=label,
                line=dict(color=color, width=1.8),
                hovertemplate=f"U=%{{x:.3f}} V  log|J|=%{{y:.2f}}<extra>{label}</extra>",
            ), row=1, col=3)

    # ── layout ────────────────────────────────────────────────────────────────
    mech     = summary.get("mechanism", "VHT")
    T_K      = summary.get("T_K", 298.15)
    j0_str   = f"{j0:.2e}" if j0 else "n/a"
    eta10_str = f"{abs(eta10)*1000:.0f} mV" if eta10 else "n/a"
    slope_str = f"{slope:.0f} mV/dec" if slope else "n/a"

    fig.update_xaxes(title_text="η (V)", gridcolor="#1e1e35", row=1, col=1)
    fig.update_yaxes(title_text="log₁₀|J| (mA/cm²)", gridcolor="#1e1e35", row=1, col=1)
    fig.update_xaxes(title_text="U vs RHE (V)", gridcolor="#1e1e35", row=1, col=2)
    fig.update_yaxes(title_text="coverage", gridcolor="#1e1e35", row=1, col=2)
    fig.update_xaxes(title_text="U vs RHE (V)", gridcolor="#1e1e35", row=1, col=3)
    fig.update_yaxes(title_text="log₁₀|J| (mA/cm²)", gridcolor="#1e1e35", row=1, col=3)

    fig.update_layout(
        title=dict(
            text=(
                f"Coupled microkinetics ({mech}, T={T_K:.0f} K)  ·  "
                f"j₀={j0_str} mA/cm²  ·  η₁₀={eta10_str}  ·  "
                f"slope={slope_str}"
            ),
            x=0.5,
        ),
        template="plotly_dark", height=460,
        legend=dict(font_size=10, bgcolor="rgba(0,0,0,.5)"),
        margin=dict(t=80, b=60, l=70, r=20),
        paper_bgcolor="#0d0d14", plot_bgcolor="#0d0d14",
    )
    return fig


# ── Figure 6: Linear polarisation curve ───────────────────────────────────────
def fig_polarization(cfg: dict) -> go.Figure:
    """Linear-scale J vs U and partial current breakdown."""
    data = _load_microkinetics(cfg)

    def _empty_pol(msg: str) -> go.Figure:
        f = go.Figure()
        f.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5,
                         showarrow=False, font=dict(size=13, color="#ef4444"))
        f.update_layout(title=dict(text="Polarisation curve (not computed)", x=0.5),
                        template="plotly_dark", height=400,
                        paper_bgcolor="#0d0d14")
        return f

    if data is None:
        return _empty_pol("Run: python 075_h2_minima.py && python 08_microkinetics.py")

    j_data, _, metrics, summary = data
    U_arr = np.array(j_data["U_V"])
    J_tot = np.array(j_data["J_total_mA_cm2"])
    J_V   = np.array(j_data.get("J_V_mA_cm2",   np.zeros_like(U_arr)))
    J_H   = np.array(j_data.get("J_H_mA_cm2",   np.zeros_like(U_arr)))
    J_T   = np.array(j_data.get("J_T_mA_cm2",   np.zeros_like(U_arr)))

    eta10 = metrics.get("eta10_V")
    j0    = metrics.get("j0_mA_cm2")
    slope = metrics.get("tafel_slope_mVdec")
    T_K   = summary.get("T_K", 298.15)
    mech  = summary.get("mechanism", "VHT")

    fig = make_subplots(rows=1, cols=2,
        subplot_titles=["Total current  J vs U", "Partial currents  J_i vs U"],
        horizontal_spacing=0.12)

    # ── Panel 1: J_total linear ───────────────────────────────────────────────
    fig.add_trace(go.Scatter(
        x=U_arr, y=J_tot, mode="lines", name="J_total",
        line=dict(color="#10b981", width=2.5),
        hovertemplate="U=%{x:.3f} V  J=%{y:.4f} mA/cm²<extra>J_total</extra>",
    ), row=1, col=1)

    if eta10 is not None:
        fig.add_vline(x=-abs(eta10), line_dash="dot", line_color="#ef4444",
                      line_width=1.5, row=1, col=1)
        fig.add_annotation(
            x=-abs(eta10), y=0, xref="x", yref="paper",
            text=f"η₁₀={abs(eta10)*1000:.0f} mV", showarrow=True,
            arrowhead=2, font=dict(size=10, color="#ef4444"),
            ax=30, ay=-30, row=1, col=1,
        )

    if j0 is not None:
        fig.add_hline(y=j0, line_dash="dot", line_color="#f59e0b",
                      line_width=1, row=1, col=1,
                      annotation_text=f" j₀={j0:.2e}",
                      annotation_font=dict(color="#f59e0b", size=9),
                      annotation_position="top right")

    # ── Panel 2: Partial currents ─────────────────────────────────────────────
    channels = [
        (J_V,   "#3b82f6", "J_V  (Volmer)",    "J_V"),
        (J_H,   "#10b981", "J_H  (Heyrovsky)", "J_H"),
        (J_T,   "#f59e0b", "J_T  (Tafel)",     "J_T"),
    ]
    for arr, col, label, extra in channels:
        pos = arr > 0
        if pos.any():
            fig.add_trace(go.Scatter(
                x=U_arr[pos], y=arr[pos], mode="lines", name=label,
                line=dict(color=col, width=1.8),
                hovertemplate=f"U=%{{x:.3f}} V  J=%{{y:.4f}} mA/cm²<extra>{extra}</extra>",
            ), row=1, col=2)

    j0_str    = f"{j0:.2e}" if j0 else "n/a"
    eta10_str = f"{abs(eta10)*1000:.0f} mV" if eta10 else "n/a"
    slope_str = f"{slope:.0f} mV/dec" if slope else "n/a"

    fig.update_xaxes(title_text="U vs RHE (V)", gridcolor="#1e1e35")
    fig.update_yaxes(title_text="J (mA/cm²)", gridcolor="#1e1e35", row=1, col=1)
    fig.update_yaxes(title_text="J (mA/cm²)", gridcolor="#1e1e35", row=1, col=2)
    fig.update_layout(
        title=dict(text=(
            f"Polarisation curve ({mech}, T={T_K:.0f} K)  ·  "
            f"j₀={j0_str}  ·  η₁₀={eta10_str}  ·  slope={slope_str}"
        ), x=0.5),
        template="plotly_dark", height=420,
        legend=dict(font_size=10, bgcolor="rgba(0,0,0,.5)"),
        margin=dict(t=80, b=60, l=70, r=20),
        paper_bgcolor="#0d0d14", plot_bgcolor="#0d0d14",
    )
    return fig


# ── Figure 7: Volcano plots ────────────────────────────────────────────────────
def fig_volcano(cfg: dict) -> go.Figure:
    """4-panel volcano: η₁₀ vs ΔG_H, ΔG_H₂, 2-D heatmap, ΔG_H−ΔG_H₂."""
    mdir = Path(cfg["io"]["results_dir"]) / "microkinetics"

    def _empty_vol(msg: str) -> go.Figure:
        f = go.Figure()
        f.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5,
                         showarrow=False, font=dict(size=13, color="#f59e0b"))
        f.update_layout(title=dict(text="Volcano plots (not computed)", x=0.5),
                        template="plotly_dark", height=460,
                        paper_bgcolor="#0d0d14")
        return f

    if not (mdir / "summary.json").is_file():
        return _empty_vol("Run step 08 first")

    try:
        summary = load_json(mdir / "summary.json")
    except Exception as e:
        return _empty_vol(f"Could not load summary.json: {e}")

    bep  = summary.get("bep", {})
    T_K  = float(summary.get("T_K", 298.15))
    rho  = float(cfg.get("microkinetics", {}).get("density", {}).get("sites_per_cm2", 1e14))

    dG_H_raw  = {int(k): float(v) for k, v in summary.get("dG_ads_H_per_type",  {}).items()}
    dG_H2_raw = {int(k): float(v) for k, v in summary.get("dG_ads_H2_per_type", {}).items()}

    # load type labels
    at_path = Path(cfg["io"]["results_dir"]) / "elementary" / "all_types.json"
    lbl_map: dict[int, str] = {}
    if at_path.is_file():
        try:
            lbl_map = {int(t["type_id"]): t.get("type_label", str(t["type_id"]))
                       for t in load_json(at_path).get("types", [])}
        except Exception:
            pass

    sorted_tids = sorted(dG_H_raw)
    real_pts = []
    for i, tid in enumerate(sorted_tids):
        real_pts.append({
            "label": lbl_map.get(tid, str(tid)),
            "dG_H":  dG_H_raw[tid],
            "dG_H2": dG_H2_raw.get(tid),
            "color": PALETTE[i % len(PALETTE)],
        })

    valid_dGH2 = [p["dG_H2"] for p in real_pts if p["dG_H2"] is not None]
    dGH2_mean  = float(np.mean(valid_dGH2)) if valid_dGH2 else -0.2
    dGH_fix    = real_pts[0]["dG_H"] if real_pts else -0.018  # type A

    fig = make_subplots(rows=1, cols=4,
        subplot_titles=[
            "η₁₀ vs ΔG_H",
            "η₁₀ vs ΔG_H₂",
            "η₁₀(ΔG_H, ΔG_H₂)",
            "η₁₀ vs ΔG_H − ΔG_H₂",
        ],
        column_widths=[0.22, 0.22, 0.32, 0.22],
        horizontal_spacing=0.07)

    marker_kw = dict(size=11, symbol="star", line=dict(color="white", width=1.2))

    # ── Panel 1: η₁₀ vs ΔG_H ─────────────────────────────────────────────────
    dGH_sweep = np.linspace(-0.55, 0.75, 55)
    eta1 = [_mk_eta10(x, dGH2_mean, bep, T_K, rho) for x in dGH_sweep]
    eta1_mV = np.array([v * 1000 if v is not None else np.nan for v in eta1])
    m1 = np.isfinite(eta1_mV)
    fig.add_trace(go.Scatter(
        x=dGH_sweep[m1], y=eta1_mV[m1], mode="lines", name="",
        line=dict(color="#10b981", width=2), showlegend=False,
        hovertemplate="ΔG_H=%{x:.3f} eV  η₁₀=%{y:.0f} mV<extra></extra>",
    ), row=1, col=1)

    for p in real_pts:
        eta_r = _mk_eta10(p["dG_H"], p["dG_H2"] or dGH2_mean, bep, T_K, rho)
        if eta_r is None: continue
        fig.add_trace(go.Scatter(
            x=[p["dG_H"]], y=[eta_r * 1000], mode="markers+text",
            marker=dict(**marker_kw, color=p["color"]),
            text=[p["label"]], textposition="top center",
            textfont=dict(size=10, color=p["color"]),
            name=p["label"], showlegend=True,
            hovertemplate=(f"<b>{p['label']}</b>  ΔG_H={p['dG_H']:.3f} eV"
                           f"  η₁₀={eta_r*1000:.0f} mV<extra></extra>"),
        ), row=1, col=1)

    # ── Panel 2: η₁₀ vs ΔG_H₂ ───────────────────────────────────────────────
    dGH2_sweep = np.linspace(-0.55, 0.30, 45)
    eta2 = [_mk_eta10(dGH_fix, x, bep, T_K, rho) for x in dGH2_sweep]
    eta2_mV = np.array([v * 1000 if v is not None else np.nan for v in eta2])
    m2 = np.isfinite(eta2_mV)
    fig.add_trace(go.Scatter(
        x=dGH2_sweep[m2], y=eta2_mV[m2], mode="lines", name="",
        line=dict(color="#3b82f6", width=2), showlegend=False,
        hovertemplate="ΔG_H₂=%{x:.3f} eV  η₁₀=%{y:.0f} mV<extra></extra>",
    ), row=1, col=2)

    for p in real_pts:
        if p["dG_H2"] is None: continue
        eta_r = _mk_eta10(p["dG_H"], p["dG_H2"], bep, T_K, rho)
        if eta_r is None: continue
        fig.add_trace(go.Scatter(
            x=[p["dG_H2"]], y=[eta_r * 1000], mode="markers+text",
            marker=dict(**marker_kw, color=p["color"]),
            text=[p["label"]], textposition="top center",
            textfont=dict(size=10, color=p["color"]),
            showlegend=False,
            hovertemplate=(f"<b>{p['label']}</b>  ΔG_H₂={p['dG_H2']:.3f} eV"
                           f"  η₁₀={eta_r*1000:.0f} mV<extra></extra>"),
        ), row=1, col=2)

    # ── Panel 3: 2-D heatmap ──────────────────────────────────────────────────
    n3 = 24
    dGH_g  = np.linspace(-0.50, 0.70, n3)
    dGH2_g = np.linspace(-0.55, 0.25, n3)
    Z = np.full((n3, n3), np.nan)
    for ii, gH in enumerate(dGH_g):
        for jj, gH2 in enumerate(dGH2_g):
            v = _mk_eta10(gH, gH2, bep, T_K, rho)
            if v is not None:
                Z[jj, ii] = min(v * 1000, 900.0)

    fig.add_trace(go.Heatmap(
        x=dGH_g, y=dGH2_g, z=Z,
        colorscale="RdYlGn_r",
        colorbar=dict(title="η₁₀<br>(mV)", len=0.65, thickness=12,
                      x=0.79, y=0.5, tickfont=dict(size=9)),
        zmin=0, zmax=700,
        hovertemplate="ΔG_H=%{x:.3f}  ΔG_H₂=%{y:.3f}  η₁₀=%{z:.0f} mV<extra></extra>",
    ), row=1, col=3)

    for p in real_pts:
        if p["dG_H2"] is None: continue
        fig.add_trace(go.Scatter(
            x=[p["dG_H"]], y=[p["dG_H2"]], mode="markers+text",
            marker=dict(size=13, symbol="star", color=p["color"],
                        line=dict(color="white", width=1.5)),
            text=[p["label"]], textposition="top right",
            textfont=dict(size=11, color=p["color"]),
            showlegend=False,
            hovertemplate=(f"<b>{p['label']}</b>  ΔG_H={p['dG_H']:.3f}"
                           f"  ΔG_H₂={p['dG_H2']:.3f}<extra></extra>"),
        ), row=1, col=3)

    # ── Panel 4: η₁₀ vs ΔG_H − ΔG_H₂ ────────────────────────────────────────
    d_sweep = np.linspace(-1.0, 0.5, 50)
    # fix dG_H2 = dGH2_mean, vary d = dG_H - dG_H2  →  dG_H = d + dGH2_mean
    eta4 = [_mk_eta10(d + dGH2_mean, dGH2_mean, bep, T_K, rho) for d in d_sweep]
    eta4_mV = np.array([v * 1000 if v is not None else np.nan for v in eta4])
    m4 = np.isfinite(eta4_mV)
    fig.add_trace(go.Scatter(
        x=d_sweep[m4], y=eta4_mV[m4], mode="lines", name="",
        line=dict(color="#f59e0b", width=2), showlegend=False,
        hovertemplate="ΔG_H−ΔG_H₂=%{x:.3f} eV  η₁₀=%{y:.0f} mV<extra></extra>",
    ), row=1, col=4)

    for p in real_pts:
        if p["dG_H2"] is None: continue
        d_real = p["dG_H"] - p["dG_H2"]
        eta_r  = _mk_eta10(p["dG_H"], p["dG_H2"], bep, T_K, rho)
        if eta_r is None: continue
        fig.add_trace(go.Scatter(
            x=[d_real], y=[eta_r * 1000], mode="markers+text",
            marker=dict(**marker_kw, color=p["color"]),
            text=[p["label"]], textposition="top center",
            textfont=dict(size=10, color=p["color"]),
            showlegend=False,
            hovertemplate=(f"<b>{p['label']}</b>  d={d_real:.3f} eV"
                           f"  η₁₀={eta_r*1000:.0f} mV<extra></extra>"),
        ), row=1, col=4)

    fig.update_xaxes(title_text="ΔG_H (eV)",         gridcolor="#1e1e35", row=1, col=1)
    fig.update_xaxes(title_text="ΔG_H₂ (eV)",        gridcolor="#1e1e35", row=1, col=2)
    fig.update_xaxes(title_text="ΔG_H (eV)",          gridcolor="#1e1e35", row=1, col=3)
    fig.update_xaxes(title_text="ΔG_H − ΔG_H₂ (eV)", gridcolor="#1e1e35", row=1, col=4)
    fig.update_yaxes(title_text="η₁₀ (mV)", gridcolor="#1e1e35", row=1, col=1)
    fig.update_yaxes(title_text="η₁₀ (mV)", gridcolor="#1e1e35", row=1, col=2)
    fig.update_yaxes(title_text="ΔG_H₂ (eV)", gridcolor="#1e1e35", row=1, col=3)
    fig.update_yaxes(title_text="η₁₀ (mV)", gridcolor="#1e1e35", row=1, col=4)

    fig.update_layout(
        title=dict(text="Volcano plots — HER descriptors (BEP single-site model)", x=0.5),
        template="plotly_dark", height=500,
        legend=dict(font_size=10, bgcolor="rgba(0,0,0,.5)", x=0.01, y=0.99),
        margin=dict(t=80, b=70, l=60, r=60),
        paper_bgcolor="#0d0d14", plot_bgcolor="#0d0d14",
    )
    return fig


# ── Figure 8: Free energy diagram ────────────────────────────────────────────
def fig_free_energy(cfg: dict) -> go.Figure:
    """Reaction coordinate free energy diagram for HER pathway per type."""
    mdir = Path(cfg["io"]["results_dir"]) / "microkinetics"

    def _empty_fe(msg: str) -> go.Figure:
        f = go.Figure()
        f.add_annotation(text=msg, xref="paper", yref="paper", x=0.5, y=0.5,
                         showarrow=False, font=dict(size=13, color="#f59e0b"))
        f.update_layout(title=dict(text="Free energy diagram (not computed)", x=0.5),
                        template="plotly_dark", height=420,
                        paper_bgcolor="#0d0d14")
        return f

    if not (mdir / "summary.json").is_file():
        return _empty_fe("Run step 08 first")

    try:
        summary = load_json(mdir / "summary.json")
    except Exception as e:
        return _empty_fe(f"Could not load summary: {e}")

    dG_H_all  = {int(k): float(v) for k, v in summary.get("dG_ads_H_per_type",  {}).items()}
    dG_H2_all = {int(k): float(v) for k, v in summary.get("dG_ads_H2_per_type", {}).items()}
    eta10_V   = summary.get("tafel_metrics", {}).get("eta10_V")

    at_path = Path(cfg["io"]["results_dir"]) / "elementary" / "all_types.json"
    lbl_map: dict[int, str] = {}
    if at_path.is_file():
        try:
            lbl_map = {int(t["type_id"]): t.get("type_label", str(t["type_id"]))
                       for t in load_json(at_path).get("types", [])}
        except Exception:
            pass

    # Convention (CHE, U vs RHE):
    #   G₀ = -2U   (2H⁺ + 2e⁻ + *,  both electrons at cathodic potential)
    #   G₁ = dG_H - U   (H* after 1st electron transfer)
    #   G₂ = dG_H2      (H₂* after 2nd electron transfer, zero potential dependence)
    #   G₃ = 0           (H₂(g) reference)
    def _path(dG_H, dG_H2, U):
        return [-2.0 * U, dG_H - U, float(dG_H2), 0.0]

    def _step_traces(energies, color, name, dash="solid", width=2.5, show_leg=True):
        """Return (horizontal segments trace, diagonal connector trace)."""
        w = 0.33
        xs_h, ys_h = [], []
        xs_c, ys_c = [], []
        for i, G in enumerate(energies):
            xs_h += [i - w, i + w, None]
            ys_h += [G, G, None]
        for i in range(len(energies) - 1):
            xs_c += [i + w, i + 1 - w, None]
            ys_c += [energies[i], energies[i + 1], None]
        t_seg = go.Scatter(x=xs_h, y=ys_h, mode="lines", name=name,
                           line=dict(color=color, width=width, dash=dash),
                           showlegend=show_leg,
                           hovertemplate=f"<b>{name}</b>  G=%{{y:.3f}} eV<extra></extra>")
        t_con = go.Scatter(x=xs_c, y=ys_c, mode="lines", name="",
                           line=dict(color=color, width=1.0, dash="dot"),
                           showlegend=False, hoverinfo="skip")
        return t_seg, t_con

    fig = go.Figure()

    # state x-tick positions & labels
    state_names = ["2H⁺+2e⁻+*", "H*", "H₂*", "H₂(g)"]

    # ── All types at U = −η₁₀ (working potential) ───────────────────────────
    U_work = -abs(eta10_V) if eta10_V is not None else -0.25
    for i, tid in enumerate(sorted(dG_H_all)):
        dGH  = dG_H_all[tid]
        dGH2 = dG_H2_all.get(tid)
        if dGH2 is None:
            continue
        lbl   = lbl_map.get(tid, str(tid))
        color = PALETTE[i % len(PALETTE)]
        energies = _path(dGH, dGH2, U_work)
        t_seg, t_con = _step_traces(energies, color,
                                    f"{lbl}  U={U_work*1000:.0f} mV", show_leg=True)
        fig.add_trace(t_seg)
        fig.add_trace(t_con)

    # ── Type A at U = 0 (dashed, reference) ─────────────────────────────────
    sorted_tids = sorted(dG_H_all)
    if sorted_tids:
        tid_A = sorted_tids[0]
        dGH_A  = dG_H_all[tid_A]
        dGH2_A = dG_H2_all.get(tid_A)
        if dGH2_A is not None:
            lbl_A = lbl_map.get(tid_A, "A")
            color_A = PALETTE[0]
            t_seg0, t_con0 = _step_traces(
                _path(dGH_A, dGH2_A, 0.0), color_A,
                f"{lbl_A}  U=0 V", dash="dash", width=1.5, show_leg=True)
            fig.add_trace(t_seg0)
            fig.add_trace(t_con0)

    # x-axis state labels via annotations
    for xi, lbl in enumerate(state_names):
        fig.add_annotation(
            x=xi, y=-0.02, xref="x", yref="paper",
            text=lbl, showarrow=False, yanchor="top",
            font=dict(size=10, color="#9ca3af"),
        )

    U_label = f"U = {U_work*1000:.0f} mV" if eta10_V else "U = −250 mV"
    fig.update_layout(
        title=dict(text=f"Free energy diagram — HER pathway  ({U_label})", x=0.5),
        xaxis=dict(title="Reaction coordinate", tickmode="array",
                   tickvals=list(range(len(state_names))),
                   ticktext=state_names, gridcolor="#1e1e35",
                   range=[-0.6, 3.6]),
        yaxis=dict(title="ΔG (eV)", zeroline=True, zerolinecolor="#3a3a5c",
                   zerolinewidth=1, gridcolor="#1e1e35"),
        template="plotly_dark", height=460,
        legend=dict(font_size=10, bgcolor="rgba(0,0,0,.5)", x=0.01, y=0.99),
        margin=dict(t=70, b=80, l=70, r=20),
        paper_bgcolor="#0d0d14", plot_bgcolor="#0d0d14",
    )
    return fig


# ── HTML assembly ──────────────────────────────────────────────────────────────
def write_html(figs, meta, out_path):
    sc_map = {'computed':('#10b981','live NEP data'),
              'partial':('#f59e0b','partial data'),
              'illustrative':('#ef4444','illustrative data')}
    sc, st = sc_map.get(meta.get('data_status','illustrative'), ('#888','?'))

    parts = []
    for i, fig in enumerate(figs):
        html = pio.to_html(fig,
                           include_plotlyjs=(i == 0),  # embed once, reuse after
                           full_html=False,
                           config=dict(responsive=True, displayModeBar=True),
                           div_id=f'viz{i}')
        parts.append(f'<div style="max-width:960px;margin:0 auto 28px">{html}</div>')

    header = (
        f'<div id="hdr" style="max-width:960px;margin:0 auto;padding:20px 16px 0;'
        f'font-family:Courier New,monospace">'
        f'<div style="display:flex;align-items:center;gap:10px;margin-bottom:6px">'
        f'<b id="hdr-title" style="font-size:17px;color:#e8e8f0">'
        f'{meta.get("cluster","cluster")} — H surface diffusion</b>'
        f'<span style="font-size:9px;padding:2px 8px;border-radius:3px;'
        f'background:{sc}22;color:{sc};border:1px solid {sc}55">{st}</span>'
        f'<button id="themeBtn" onclick="toggleTheme()" title="Toggle light/dark theme" '
        f'style="margin-left:auto;background:transparent;border:1px solid #3a3a5c;'
        f'color:#9ca3af;border-radius:4px;padding:3px 10px;cursor:pointer;'
        f'font-size:14px;line-height:1">☀</button></div>'
        f'<div id="hdr-sub" style="font-size:11px;color:#5a5a80;margin-bottom:12px">'
        f'generated {meta.get("generated","")} · '
        f'k_HER = {meta.get("k_HER",4000.):.0e} s⁻¹ ({meta.get("k_HER_label","")}) · '
        f'{len(meta.get("sources",[]))} pipeline files loaded · '
        f'to refresh: python 06_visualize.py</div>'
        f'<div id="hdr-sep" style="height:1px;background:#1e1e35;margin-bottom:8px"></div>'
        f'</div>'
    )

    theme_js = """
<script>
var _dark = true;
function toggleTheme() {
    _dark = !_dark;
    var bg      = _dark ? '#0d0d14' : '#ffffff';
    var plotBg  = _dark ? '#0d0d14' : '#f9fafb';
    var grid    = _dark ? '#1e1e35' : '#d1d5db';
    var txtCol  = _dark ? '#e8e8f0' : '#111827';
    var subCol  = _dark ? '#5a5a80' : '#6b7280';
    var sepCol  = _dark ? '#1e1e35' : '#e5e7eb';
    var zeroCol = _dark ? '#3a3a5c' : '#9ca3af';
    document.body.style.background = bg;
    document.getElementById('themeBtn').textContent = _dark ? '\u2600' : '\u263e';
    document.getElementById('themeBtn').style.borderColor = _dark ? '#3a3a5c' : '#d1d5db';
    document.getElementById('hdr-title').style.color = txtCol;
    document.getElementById('hdr-sub').style.color   = subCol;
    document.getElementById('hdr-sep').style.background = sepCol;
    var axKeys = ['xaxis','xaxis2','xaxis3','xaxis4','xaxis5','xaxis6','xaxis7','xaxis8',
                  'yaxis','yaxis2','yaxis3','yaxis4','yaxis5','yaxis6','yaxis7','yaxis8'];
    var axUpd  = {};
    axKeys.forEach(function(k){ axUpd[k+'.gridcolor']=grid; axUpd[k+'.linecolor']=grid; });
    var sceneUpd = {};
    ['scene','scene2','scene3'].forEach(function(s){
        ['xaxis','yaxis','zaxis'].forEach(function(a){
            sceneUpd[s+'.'+a+'.gridcolor']       = grid;
            sceneUpd[s+'.'+a+'.backgroundcolor'] = plotBg;
        });
        sceneUpd[s+'.bgcolor'] = plotBg;
    });
    var upd = Object.assign({paper_bgcolor:bg, plot_bgcolor:plotBg,
                             'font.color':txtCol}, axUpd, sceneUpd);
    document.querySelectorAll('[id^="viz"]').forEach(function(el){
        try { Plotly.relayout(el, upd); } catch(e) {}
    });
}
</script>
"""

    full = (
        '<!DOCTYPE html><html lang="en"><head>'
        '<meta charset="UTF-8">'
        f'<title>H-diffusion — {meta.get("cluster","")}</title>'
        '<style>body{background:#0d0d14;margin:0;padding:0;transition:background .25s}</style>'
        '</head><body>'
        + header + ''.join(parts) + theme_js
        + '</body></html>'
    )
    out_path.write_text(full, encoding='utf-8')
    return len(full)


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    cfg = load_config()
    setup_logging(cfg['io']['log_level'])
    viz   = extract_viz_data(cfg)
    types = viz['types']; trans = viz['transitions']
    log.info("status=%s  types=%d  trans=%d",
             viz['data_status'], len(types), len(trans))

    log.info("building Arrhenius figure...")
    f1 = fig_arrhenius(types, trans, viz['k_HER'], viz['k_HER_label'])
    log.info("building population figure...")
    f2 = fig_population(types, trans)
    log.info("building network figure...")
    f3 = fig_network(types, trans)
    log.info("building 3-D sites figure...")
    f4 = fig_sites_3d(cfg)
    log.info("building microkinetics figure...")
    f5 = fig_microkinetics(cfg)
    log.info("building polarisation curve...")
    f6 = fig_polarization(cfg)
    log.info("building volcano plots (BEP sweep)...")
    f7 = fig_volcano(cfg)
    log.info("building free energy diagram...")
    f8 = fig_free_energy(cfg)

    out_dir  = ensure_dir(Path(cfg['io']['results_dir']) / 'report')
    out_path = out_dir / 'dashboard.html'
    size     = write_html([f1, f2, f3, f4, f5, f6, f7, f8], viz, out_path)
    log.info("dashboard: %s  (%d KB)", out_path, size // 1024)
    log.info("open:  file://%s", out_path.resolve())


if __name__ == '__main__':
    main()