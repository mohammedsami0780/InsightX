"""Chart types for the Visualizations page.

TO ADD OR CHANGE A CHART: write a function  fn(df, o)  that returns a Plotly figure, then add one line to the
CHARTS table at the bottom:  'Chart name': (fn, [fields it needs]).
TO CHANGE THE COLORS: edit PALETTE (category colors) and SEQ (gradient colors) below.
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import sample_colorscale

# ---------- colors ----------
PALETTE = ['#FF6B4A', '#FFB020', '#2DD4BF', '#38BDF8', '#A78BFA', '#F472B6', '#A3E635', '#FB923C', '#60A5FA', '#34D399']
SEQ = [[0, '#38BDF8'], [.35, '#A78BFA'], [.7, '#F472B6'], [1, '#FF6B4A']]           # gradient for continuous values
DIVERGING = [[0, '#38BDF8'], [.5, '#2A3342'], [1, '#FF6B4A']]                         # negative -> positive
_AXIS = dict(gridcolor='#334155', zerolinecolor='#334155', linecolor='#334155')
pio.templates['insightx'] = dict(layout=dict(
    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font=dict(color='#B7C2D0'), title=dict(font=dict(color='#E8ECF2')),
    colorway=PALETTE, xaxis=_AXIS, yaxis=_AXIS, colorscale=dict(sequential=SEQ, diverging=DIVERGING)))
px.defaults.template = 'insightx'

_LIGHT = dict(ambient=.55, diffuse=.9, specular=.7, roughness=.25, fresnel=.25)
_SOURCE = dict(x=150, y=250, z=350)


class ChartError(ValueError):
    """Raised when the chosen columns cannot make this chart. The message is shown to the user."""


# ---------- helpers ----------
def _agg(df, cat, val, agg, top=None):
    g = df.groupby(cat, dropna=True)[val].agg(agg).reset_index().sort_values(val, ascending=False)
    g[cat] = g[cat].astype(str)
    return g.head(top) if top else g


def _need(o, *keys):
    for k in keys:
        if not o.get(k): raise ChartError(f'Please choose "{FIELD_LABELS.get(k, k)}" above to draw this chart.')


def _finish(fig, title, height=540):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=40, t=60, b=10))
    return fig


def _scene(fig, x='', y='', z='', hide_axes=False, eye=(1.6, 1.6, .9)):
    ax = dict(backgroundcolor='#1B212B', gridcolor='#3B475A', showbackground=True, zerolinecolor='#3B475A', color='#B7C2D0')
    fig.update_layout(template='insightx', scene=dict(xaxis={**ax, 'title': x, 'visible': not hide_axes}, yaxis={**ax, 'title': y, 'visible': not hide_axes}, zaxis={**ax, 'title': z, 'visible': not hide_axes},
                                                      camera=dict(eye=dict(x=eye[0], y=eye[1], z=eye[2])), aspectmode='data' if hide_axes else 'auto'))
    return fig


def _sample(df, n=5000):
    return df.sample(n, random_state=42) if len(df) > n else df


def _top_groups(df, color, n=8):
    keep = df[color].astype(str).value_counts().head(n).index
    d = df[df[color].astype(str).isin(keep)].copy(); d[color] = d[color].astype(str)
    return d


def _series(df, o):
    d = df.copy(); x = o['cat']
    if d[x].dtype == object or pd.api.types.is_string_dtype(d[x]):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore'); parsed = pd.to_datetime(d[x], errors='coerce')
        if parsed.notna().mean() > .7: d[x] = parsed
    by = x
    if pd.api.types.is_datetime64_any_dtype(d[x]): d['Month'] = d[x].dt.to_period('M').dt.to_timestamp(); by = 'Month'
    if o.get('color'): d = _top_groups(d, o['color'])
    keys = [by] + ([o['color']] if o.get('color') else [])
    return d.groupby(keys, dropna=True)[o['y']].agg(o['agg']).reset_index().sort_values(by), by


# ---------- 3D building blocks ----------
def _cuboids(xs, ys, heights, wx, wy, face_colors, hover):
    X, Y, Z, I, J, K, C, H = [], [], [], [], [], [], [], []
    faces = [(0, 1, 2), (0, 2, 3), (4, 5, 6), (4, 6, 7), (0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7)]
    for n, (x, y, h) in enumerate(zip(xs, ys, heights)):
        x0, x1, y0, y1 = x - wx / 2, x + wx / 2, y - wy / 2, y + wy / 2
        for px_, py_, pz_ in [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0), (x0, y0, h), (x1, y0, h), (x1, y1, h), (x0, y1, h)]:
            X.append(px_); Y.append(py_); Z.append(pz_); H.append(hover[n])
        for a, b, c in faces: I.append(8 * n + a); J.append(8 * n + b); K.append(8 * n + c); C.append(face_colors[n])
    return go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=K, facecolor=C, flatshading=True, lighting=_LIGHT, lightposition=_SOURCE, hovertext=H, hoverinfo='text', showlegend=False)


def _legend_dots(fig, names, colors):
    for n, c in zip(names, colors): fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode='markers', marker=dict(size=8, color=c), name=str(n)))


def _pie3d(df, o, hole):
    _need(o, 'cat', 'y')
    g = _agg(df, o['cat'], o['y'], o['agg']); g = g[g[o['y']] > 0]
    if g.empty: raise ChartError('There are no positive values to draw.')
    if len(g) > o['top']: g = pd.concat([g.head(o['top']), pd.DataFrame({o['cat']: ['Other'], o['y']: [g.iloc[o['top']:][o['y']].sum()]})])
    total = g[o['y']].sum(); edges = np.r_[0, np.cumsum(g[o['y']] / total)] * 2 * np.pi
    fig = go.Figure(); H, R, r0 = .35, 1.0, (.55 if hole else 0.0)
    for idx, (label, val) in enumerate(zip(g[o['cat']], g[o['y']])):
        a0, a1 = edges[idx], edges[idx + 1]; n = max(6, int(48 * (a1 - a0) / (2 * np.pi))); t = np.linspace(a0, a1, n + 1)
        dx, dy = .05 * np.cos((a0 + a1) / 2), .05 * np.sin((a0 + a1) / 2)
        ox, oy, ix, iy = R * np.cos(t) + dx, R * np.sin(t) + dy, r0 * np.cos(t) + dx, r0 * np.sin(t) + dy
        X, Y = np.r_[ox, ix, ox, ix], np.r_[oy, iy, oy, iy]; Z = np.r_[np.full(n + 1, H), np.full(n + 1, H), np.zeros(n + 1), np.zeros(n + 1)]
        OT, IT, OB, IB = 0, n + 1, 2 * (n + 1), 3 * (n + 1); I, J, K = [], [], []
        def tri(a, b, c): I.append(a); J.append(b); K.append(c)
        for s in range(n):
            tri(IT + s, OT + s, OT + s + 1); tri(IT + s, OT + s + 1, IT + s + 1); tri(IB + s, OB + s + 1, OB + s); tri(IB + s, IB + s + 1, OB + s + 1)
            tri(OT + s, OB + s, OB + s + 1); tri(OT + s, OB + s + 1, OT + s + 1); tri(IT + s, IB + s + 1, IB + s); tri(IT + s, IT + s + 1, IB + s + 1)
        for s in (0, n): tri(IT + s, OT + s, OB + s); tri(IT + s, OB + s, IB + s)
        fig.add_trace(go.Mesh3d(x=X, y=Y, z=Z, i=I, j=J, k=K, color=PALETTE[idx % len(PALETTE)], flatshading=True, lighting=_LIGHT, lightposition=_SOURCE, name=label, showlegend=True, hovertext=f'{label}: {val:,.2f} ({val / total:.1%})', hoverinfo='text'))
    return _scene(_finish(fig, f"{o['agg'].title()} of {o['y']} by {o['cat']}", 600), hide_axes=True, eye=(1.1, -1.7, 1.2))


# ---------- 3D charts ----------
def bar3d(df, o):
    _need(o, 'cat', 'y')
    cat, y = o['cat'], o['y']; keys = [cat] + ([o['color']] if o.get('color') else [])
    d = df.copy(); d[cat] = d[cat].astype(str)
    if o.get('color'): d = _top_groups(d, o['color'], 8)
    g = d.groupby(keys, dropna=True)[y].agg(o['agg']).reset_index()
    cats = g.groupby(cat)[y].sum().abs().nlargest(o['top']).index.tolist(); g = g[g[cat].isin(cats)]
    groups = sorted(g[o['color']].unique()) if o.get('color') else ['']
    xi = g[cat].map({c: i for i, c in enumerate(cats)}).values; yi = g[o['color']].map({c: i for i, c in enumerate(groups)}).values if o.get('color') else np.zeros(len(g))
    colors = [PALETTE[int(k) % len(PALETTE)] for k in (yi if o.get('color') else xi)]
    hover = [f"{r[cat]}{' / ' + str(r[o['color']]) if o.get('color') else ''}: {r[y]:,.2f}" for _, r in g.iterrows()]
    fig = go.Figure(_cuboids(xi, yi, g[y].values, .7, .7, colors, hover))
    if o.get('color'): _legend_dots(fig, groups, [PALETTE[i % len(PALETTE)] for i in range(len(groups))])
    _scene(fig, cat, o.get('color') or '', f"{o['agg']} of {y}")
    fig.update_scenes(xaxis=dict(tickvals=list(range(len(cats))), ticktext=cats), yaxis=dict(tickvals=list(range(len(groups))), ticktext=groups, showticklabels=bool(o.get('color'))))
    fig.update_scenes(aspectmode='manual', aspectratio=dict(x=1.9, y=1.1 if o.get('color') else .55, z=.9))
    return _finish(fig, f"{o['agg'].title()} of {y} by {cat}", 620)


def scatter3d(df, o, bubble=False):
    _need(o, 'x', 'y', 'z')
    if bubble: _need(o, 'size')
    d = _sample(df)
    if o.get('color'): d = _top_groups(d, o['color'], 10)
    kw = dict(color=o['color']) if o.get('color') else dict(color=o['z'], color_continuous_scale=SEQ)
    if o.get('size'): d = d.assign(**{o['size']: d[o['size']].abs().fillna(0)}); kw['size'] = o['size']; kw['size_max'] = 28
    fig = px.scatter_3d(d, x=o['x'], y=o['y'], z=o['z'], opacity=.88, **kw)
    return _finish(_scene(fig, o['x'], o['y'], o['z']), f"{o['z']} by {o['x']} and {o['y']}", 620)


def line3d(df, o):
    _need(o, 'x', 'y', 'z')
    cols = [o['x'], o['y'], o['z']] + ([o['color']] if o.get('color') else []); d = df[cols].dropna()
    if o.get('color'): d = _top_groups(d, o['color'], 6)
    d = _sample(d, 3000).sort_values(o['x'])
    fig = px.line_3d(d, x=o['x'], y=o['y'], z=o['z'], color=o.get('color')); fig.update_traces(mode='lines+markers', marker_size=3, line_width=5)
    return _finish(_scene(fig, o['x'], o['y'], o['z']), f"{o['z']} path across {o['x']} and {o['y']}", 620)


def surface3d(df, o):
    _need(o, 'x', 'y', 'z')
    d = df[[o['x'], o['y'], o['z']]].dropna()
    if len(d) < 10: raise ChartError('Not enough rows to build a surface.')
    xe, ye = np.histogram_bin_edges(d[o['x']], 25), np.histogram_bin_edges(d[o['y']], 25)
    cnt, _, _ = np.histogram2d(d[o['x']], d[o['y']], bins=[xe, ye]); tot, _, _ = np.histogram2d(d[o['x']], d[o['y']], bins=[xe, ye], weights=d[o['z']])
    with np.errstate(invalid='ignore', divide='ignore'): z = np.where(cnt > 0, tot / cnt, np.nan)
    fig = go.Figure(go.Surface(x=(xe[:-1] + xe[1:]) / 2, y=(ye[:-1] + ye[1:]) / 2, z=z.T, colorscale=SEQ, connectgaps=True, lighting=_LIGHT, contours=dict(z=dict(show=True, usecolormap=True, project_z=True))))
    return _finish(_scene(fig, o['x'], o['y'], f"average {o['z']}"), f"Average {o['z']} across {o['x']} and {o['y']}", 620)


def hist3d(df, o):
    _need(o, 'x', 'y')
    d = df[[o['x'], o['y']]].dropna()
    if len(d) < 5: raise ChartError('Not enough rows to build a histogram.')
    h, xe, ye = np.histogram2d(d[o['x']], d[o['y']], bins=12); xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    gx, gy = np.meshgrid(xc, yc, indexing='ij'); mask = h > 0; hv = h[mask]
    cols = sample_colorscale(SEQ, list(hv / hv.max()))
    fig = go.Figure(_cuboids(gx[mask], gy[mask], hv, (xe[1] - xe[0]) * .85, (ye[1] - ye[0]) * .85, cols, [f'{int(v)} rows' for v in hv]))
    return _finish(_scene(fig, o['x'], o['y'], 'rows'), f"Where rows concentrate: {o['x']} and {o['y']}", 620)


# ---------- 2D charts ----------
def bar(df, o, horizontal=False):
    _need(o, 'cat', 'y'); g = _agg(df, o['cat'], o['y'], o['agg'], o['top'])
    fig = px.bar(g, x=o['y'] if horizontal else o['cat'], y=o['cat'] if horizontal else o['y'], color=o['cat'], orientation='h' if horizontal else 'v', text_auto='.3s')
    if horizontal: fig.update_yaxes(autorange='reversed')
    fig.update_layout(showlegend=False); return _finish(fig, f"{o['agg'].title()} of {o['y']} by {o['cat']}")


def grouped_bar(df, o, mode):
    _need(o, 'cat', 'y', 'color')
    d = _top_groups(df, o['color'], 8); d[o['cat']] = d[o['cat']].astype(str)
    g = d.groupby([o['cat'], o['color']], dropna=True)[o['y']].agg(o['agg']).reset_index()
    g = g[g[o['cat']].isin(g.groupby(o['cat'])[o['y']].sum().nlargest(o['top']).index)]
    return _finish(px.bar(g, x=o['cat'], y=o['y'], color=o['color'], barmode=mode), f"{o['agg'].title()} of {o['y']} by {o['cat']} and {o['color']}")


def line(df, o, area=False):
    _need(o, 'cat', 'y'); g, by = _series(df, o)
    fig = (px.area if area else px.line)(g, x=by, y=o['y'], color=o.get('color') or None, **({} if area else dict(markers=True)))
    return _finish(fig, f"{o['agg'].title()} of {o['y']} over {o['cat']}")


def scatter(df, o, bubble=False):
    _need(o, 'x', 'y')
    if bubble: _need(o, 'size')
    d = _sample(df)
    if o.get('color'): d = _top_groups(d, o['color'], 10)
    kw = dict(color=o['color']) if o.get('color') else dict(color=o['y'], color_continuous_scale=SEQ)
    if o.get('size'): d = d.assign(**{o['size']: d[o['size']].abs().fillna(0)}); kw['size'] = o['size']; kw['size_max'] = 40
    return _finish(px.scatter(d, x=o['x'], y=o['y'], opacity=.85, **kw), f"{o['y']} vs {o['x']}")


def histogram(df, o):
    _need(o, 'x'); d = _top_groups(df, o['color'], 8) if o.get('color') else df
    return _finish(px.histogram(d, x=o['x'], color=o.get('color') or None, marginal='box', barmode='overlay', opacity=.8), f"Distribution of {o['x']}")


def box(df, o, violin=False):
    _need(o, 'y'); d = _top_groups(df, o['color'], 12) if o.get('color') else df
    kw = dict(x=o['color'], color=o['color']) if o.get('color') else {}
    fig = px.violin(d, y=o['y'], box=True, **kw) if violin else px.box(d, y=o['y'], **kw)
    fig.update_layout(showlegend=False); return _finish(fig, f"{o['y']} distribution")


def pie(df, o, hole=0.0):
    _need(o, 'cat', 'y'); g = _agg(df, o['cat'], o['y'], o['agg']); g = g[g[o['y']] > 0]
    if g.empty: raise ChartError('There are no positive values to draw.')
    if len(g) > o['top']: g = pd.concat([g.head(o['top']), pd.DataFrame({o['cat']: ['Other'], o['y']: [g.iloc[o['top']:][o['y']].sum()]})])
    fig = px.pie(g, names=o['cat'], values=o['y'], hole=hole); fig.update_traces(textinfo='percent+label', marker=dict(line=dict(color='#12151C', width=2)))
    return _finish(fig, f"{o['agg'].title()} of {o['y']} by {o['cat']}")


def hierarchy(df, o, treemap=False):
    _need(o, 'cat', 'y'); d = df.copy(); d[o['cat']] = d[o['cat']].astype(str)
    d = d[d[o['cat']].isin(d.groupby(o['cat'])[o['y']].sum().nlargest(o['top']).index)]; path = [o['cat']]
    if o.get('color'): d[o['color']] = d[o['color']].astype(str); path.append(o['color'])
    g = d.groupby(path, dropna=True)[o['y']].sum().reset_index(); g = g[g[o['y']] > 0]
    if g.empty: raise ChartError('There are no positive values to draw.')
    return _finish((px.treemap if treemap else px.sunburst)(g, path=path, values=o['y'], color=o['cat']), f"{o['y']} by {' > '.join(path)}", 600)


def funnel(df, o):
    _need(o, 'cat', 'y'); g = _agg(df, o['cat'], o['y'], o['agg'], o['top'])
    return _finish(px.funnel(g, x=o['y'], y=o['cat'], color=o['cat']), f"{o['y']} by {o['cat']}")


def density(df, o):
    _need(o, 'x', 'y'); return _finish(px.density_heatmap(df.dropna(subset=[o['x'], o['y']]), x=o['x'], y=o['y'], nbinsx=30, nbinsy=30, color_continuous_scale=SEQ, marginal_x='histogram', marginal_y='histogram'), f"Density of {o['x']} and {o['y']}", 600)


def category_heatmap(df, o):
    _need(o, 'cat', 'y', 'color')
    d = _top_groups(df, o['color'], 15); d[o['cat']] = d[o['cat']].astype(str)
    piv = d.pivot_table(index=o['cat'], columns=o['color'], values=o['y'], aggfunc=o['agg'])
    piv = piv.loc[piv.fillna(0).sum(axis=1).nlargest(o['top']).index]
    return _finish(px.imshow(piv, text_auto='.2s', aspect='auto', color_continuous_scale=SEQ), f"{o['agg'].title()} of {o['y']}: {o['cat']} × {o['color']}")


def correlation(df, o):
    nums = df.select_dtypes(include=np.number).columns
    if len(nums) < 2: raise ChartError('At least two numeric columns are required.')
    return _finish(px.imshow(df[nums].corr(), text_auto='.2f', aspect='auto', color_continuous_scale=DIVERGING, zmin=-1, zmax=1), 'Correlation heatmap', 600)


def radar(df, o):
    ys = o.get('ys') or []
    if len(ys) < 3: raise ChartError('Pick at least 3 numeric columns.')
    lo, hi = df[ys].min(), df[ys].max(); scaled = (df[ys] - lo) / (hi - lo).replace(0, np.nan)
    if o.get('color'): scaled[o['color']] = df[o['color']].astype(str); scaled = scaled[scaled[o['color']].isin(scaled[o['color']].value_counts().head(6).index)]; groups = scaled.groupby(o['color'])[ys].mean()
    else: groups = scaled[ys].mean().to_frame('All rows').T
    fig = go.Figure()
    for n, (name, row) in enumerate(groups.iterrows()):
        fig.add_trace(go.Scatterpolar(r=list(row.fillna(0)) + [row.fillna(0).iloc[0]], theta=ys + [ys[0]], fill='toself', name=str(name), line_color=PALETTE[n % len(PALETTE)], opacity=.75))
    fig.update_layout(template='insightx', polar=dict(bgcolor='rgba(255,255,255,.04)', radialaxis=dict(range=[0, 1], gridcolor='#3B475A'), angularaxis=dict(gridcolor='#3B475A')))
    return _finish(fig, 'Average of each column (scaled 0 to 1)', 600)


def scatter_matrix(df, o):
    ys = o.get('ys') or []
    if len(ys) < 2: raise ChartError('Pick at least 2 numeric columns.')
    d = _sample(df, 2000); d = _top_groups(d, o['color'], 8) if o.get('color') else d
    fig = px.scatter_matrix(d, dimensions=ys, color=o.get('color') or None, opacity=.7); fig.update_traces(diagonal_visible=False, marker_size=4)
    return _finish(fig, 'Scatter matrix', 700)


def parallel(df, o):
    ys = o.get('ys') or []
    if len(ys) < 2: raise ChartError('Pick at least 2 numeric columns.')
    d = _sample(df[ys].dropna(), 3000)
    return _finish(px.parallel_coordinates(d, dimensions=ys, color=ys[0], color_continuous_scale=SEQ), 'Parallel coordinates', 540)


# ---------- chart table: name -> (function, fields the user picks) ----------
FIELD_LABELS = {'cat': 'Category / X axis', 'x': 'X axis (numeric)', 'y': 'Value / Y axis (numeric)', 'z': 'Z axis (numeric)', 'color': 'Color / group by (optional)', 'size': 'Bubble size (optional)',
                'size!': 'Bubble size (numeric)', 'color!': 'Group by', 'ys': 'Numeric columns (pick 3 or more)', 'agg': 'Aggregation', 'top': 'Show top N'}
CHARTS = {
    '3D bar chart': (bar3d, ['cat', 'color', 'y', 'agg', 'top']),
    '3D scatter plot': (scatter3d, ['x', 'y', 'z', 'color', 'size']),
    '3D bubble chart': (lambda df, o: scatter3d(df, o, True), ['x', 'y', 'z', 'size!', 'color']),
    '3D line chart': (line3d, ['x', 'y', 'z', 'color']),
    '3D surface chart': (surface3d, ['x', 'y', 'z']),
    '3D histogram': (hist3d, ['x', 'y']),
    '3D pie chart': (lambda df, o: _pie3d(df, o, False), ['cat', 'y', 'agg', 'top']),
    '3D donut chart': (lambda df, o: _pie3d(df, o, True), ['cat', 'y', 'agg', 'top']),
    'Bar chart': (bar, ['cat', 'y', 'agg', 'top']),
    'Horizontal bar chart': (lambda df, o: bar(df, o, True), ['cat', 'y', 'agg', 'top']),
    'Stacked bar chart': (lambda df, o: grouped_bar(df, o, 'relative'), ['cat', 'color!', 'y', 'agg', 'top']),
    'Grouped bar chart': (lambda df, o: grouped_bar(df, o, 'group'), ['cat', 'color!', 'y', 'agg', 'top']),
    'Line chart': (line, ['cat', 'y', 'agg', 'color']),
    'Area chart': (lambda df, o: line(df, o, True), ['cat', 'y', 'agg', 'color']),
    'Scatter plot': (scatter, ['x', 'y', 'color', 'size']),
    'Bubble chart': (lambda df, o: scatter(df, o, True), ['x', 'y', 'size!', 'color']),
    'Histogram': (histogram, ['x', 'color']),
    'Box plot': (box, ['y', 'color']),
    'Violin plot': (lambda df, o: box(df, o, True), ['y', 'color']),
    'Pie chart': (pie, ['cat', 'y', 'agg', 'top']),
    'Donut chart': (lambda df, o: pie(df, o, .5), ['cat', 'y', 'agg', 'top']),
    'Sunburst chart': (hierarchy, ['cat', 'color', 'y', 'top']),
    'Treemap': (lambda df, o: hierarchy(df, o, True), ['cat', 'color', 'y', 'top']),
    'Funnel chart': (funnel, ['cat', 'y', 'agg', 'top']),
    'Density heatmap': (density, ['x', 'y']),
    'Category heatmap': (category_heatmap, ['cat', 'color!', 'y', 'agg', 'top']),
    'Correlation heatmap': (correlation, []),
    'Radar chart': (radar, ['ys', 'color']),
    'Scatter matrix': (scatter_matrix, ['ys', 'color']),
    'Parallel coordinates': (parallel, ['ys']),
}
