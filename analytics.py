"""Rule-based business insights, data storytelling, one-click EDA and dataset comparison for InsightX.

Every insight carries the columns, method and calculation steps behind it so results are explainable.
"""
from __future__ import annotations
import html, re, warnings
import numpy as np
import pandas as pd
import plotly.express as px

HINTS = ('revenue', 'sales', 'profit', 'amount', 'income', 'total', 'value', 'cost', 'spend', 'price', 'quantity', 'units')
MEAN_HINTS = ('price', 'rate', 'score', 'age', 'ratio', 'percent', 'pct', 'avg', 'average')
SEVERITY_ORDER = {'warning': 0, 'positive': 1, 'info': 2}


# ---------- column detection ----------
def _is_id(name: str, s: pd.Series) -> bool:
    low = name.lower()
    return low == 'id' or bool(re.search(r'(^|[_\s])id$', low)) or (pd.api.types.is_integer_dtype(s) and len(s) > 20 and s.nunique() == s.notna().sum())


def numeric_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) and not _is_id(str(c), df[c])]


def find_date_col(df: pd.DataFrame):
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]): return c
    for c in df.columns:
        if pd.api.types.is_numeric_dtype(df[c]): continue
        sample = df[c].dropna().astype(str).head(200)
        if len(sample) >= 5 and sample.str.contains(r'[-/:]|[A-Za-z]').mean() > .9:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if pd.to_datetime(sample, errors='coerce').notna().mean() > .9: return c
    return None


def find_metric(df: pd.DataFrame):
    nums = numeric_cols(df)
    for hint in HINTS:
        for c in nums:
            if hint in str(c).lower(): return c
    return nums[0] if nums else None


def find_dims(df: pd.DataFrame, exclude=(), max_card: int = 30, limit: int = 3) -> list[str]:
    out = []
    for c in df.columns:
        if c in exclude or pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]): continue
        n = df[c].nunique(dropna=True)
        if 2 <= n <= max_card and n <= max(2, len(df) // 2): out.append((n, c))
    return [c for _, c in sorted(out, key=lambda t: (t[0] < 3, t[0]))][:limit]


def _agg_for(metric: str) -> str:
    return 'mean' if any(h in str(metric).lower() for h in MEAN_HINTS) else 'sum'


def _freq(d: pd.DataFrame, date_col) -> str:
    span = (d[date_col].max() - d[date_col].min()).days
    return 'D' if span <= 14 else 'W' if span <= 120 else 'M'


def _prep(df, date_col, metric, dims=()):
    d = df[[date_col, metric, *dims]].copy()
    d[date_col] = pd.to_datetime(d[date_col], errors='coerce')
    d[metric] = pd.to_numeric(d[metric], errors='coerce')
    return d.dropna(subset=[date_col, metric])


def _pct(old, new):
    return None if old in (0, None) or pd.isna(old) or pd.isna(new) else float((new - old) / abs(old) * 100)


def _fmt(x) -> str:
    return f'{x:,.0f}' if abs(x) >= 100 else f'{x:,.2f}'


def period_series(df: pd.DataFrame, date_col, metric):
    """Aggregate a metric by day/week/month. Returns (series, freq, last_period_partial) or None."""
    d = _prep(df, date_col, metric)
    if d.empty: return None
    freq = _freq(d, date_col)
    per = d[date_col].dt.to_period(freq)
    s = d.groupby(per)[metric].agg(_agg_for(metric))
    partial = freq != 'D' and (s.index[-1].end_time.normalize() - d[date_col].max().normalize()).days > {'W': 1, 'M': 3}[freq]
    return s, freq, partial


# ---------- insights ----------
def _insight(kind, severity, title, text, action, columns, method, steps, evidence=None):
    if evidence is None: evidence = []
    elif isinstance(evidence, pd.DataFrame): evidence = [('Supporting data', evidence)]
    return dict(kind=kind, severity=severity, title=title, text=text, action=action, columns=list(columns), method=method, steps=steps, evidence=evidence)


def _trend_insights(df, date_col, metric, dims):
    ps = period_series(df, date_col, metric)
    if ps is None: return []
    s, freq, partial = ps
    agg = _agg_for(metric)
    used = s.iloc[:-1] if partial and len(s) >= 4 else s
    if len(used) < 3: return []
    unit = {'D': 'day', 'W': 'week', 'M': 'month'}[freq]
    last_p, prev_p = used.index[-1], used.index[-2]
    last, prev = float(used.iloc[-1]), float(used.iloc[-2]); pct = _pct(prev, last)
    y = used.values.astype(float); slope = np.polyfit(np.arange(len(y)), y, 1)[0]
    overall = slope * (len(y) - 1) / abs(y.mean()) * 100 if y.mean() else 0.0
    direction = 'downward' if overall <= -5 else 'upward' if overall >= 5 else 'broadly flat'
    ev = pd.DataFrame({'Period': used.index.astype(str), metric: used.values}); ev['Change vs previous %'] = ev[metric].pct_change() * 100
    steps = [f"Converted `{date_col}` to dates and grouped rows by {unit}.", f"Calculated the {agg} of `{metric}` for each {unit} ({len(used)} periods).",
             f"Compared the latest {unit} ({last_p}: {_fmt(last)}) with the previous one ({prev_p}: {_fmt(prev)}): {pct:+.1f}%." if pct is not None else f"Latest {unit} {last_p}: {_fmt(last)}.",
             f"Fitted a straight line through all {len(used)} periods; its slope implies a {overall:+.1f}% change across the whole range ({direction})."]
    if partial and len(s) >= 4: steps.append(f"Ignored the last {unit} ({s.index[-1]}) because it is incomplete.")
    cols = [date_col, metric]; drivers = ''; driver = None; evidence = [(f'{metric} per {unit}', ev)]
    if agg == 'sum' and pct is not None and abs(pct) >= 5:
        total_delta = last - prev; cands = []
        for dim in dims:
            d = _prep(df, date_col, metric, [dim]); piv = d.groupby([d[date_col].dt.to_period(freq), dim])[metric].sum().unstack(fill_value=0)
            if last_p not in piv.index or prev_p not in piv.index or total_delta == 0: continue
            delta = (piv.loc[last_p] - piv.loc[prev_p]).sort_values(); before = piv.loc[prev_p].replace(0, np.nan)
            score = (delta.abs() * (delta / before).abs().fillna(0)).where(np.sign(delta) == np.sign(total_delta), 0)
            if score.max() <= 0: continue
            seg = score.idxmax(); cands.append((dim, seg, delta[seg] / total_delta * 100, delta[seg], delta, score[seg]))
        cands = sorted(cands, key=lambda t: -t[5])[:2]
        if cands:
            driver = cands[0]
            moving = '; '.join(f"**{dim} = {seg}** ({dseg:+,.0f}" + (f", {abs(share):.0f}% of the total change)" if abs(share) <= 100 else ')') for dim, seg, share, dseg, _, _ in cands)
            drivers = f" Segments moving most: {moving}."
            for dim, seg, share, dseg, delta, _ in cands:
                cols.append(dim); steps.append(f"Split the change by `{dim}`: compared each value's {metric} in {last_p} vs {prev_p}; `{seg}` moved {dseg:+,.0f} of the total {total_delta:+,.0f}.")
                mover = (delta.head(8) if total_delta < 0 else delta.sort_values(ascending=False).head(8)).rename('Change').rename_axis(dim).reset_index()
                evidence.append((f'Change by {dim}: {prev_p} → {last_p}', mover))
    if pct is None: return []
    word = 'fell' if pct < 0 else 'rose'
    sev = 'warning' if pct <= -10 else 'positive' if pct >= 10 else 'info'
    text = f"**{metric}** {word} **{abs(pct):.1f}%** in {last_p} compared with {prev_p}. Over the whole period the trend is **{direction}**.{drivers}"
    if pct <= -10 and driver: action = f"Look at {driver[0]} '{driver[1]}' first: it is the largest contributor to the drop ({driver[3]:+,.0f}). Check pricing, availability, promotions and demand for it. If most segments fell together, look at company-wide causes such as seasonality or marketing spend."
    elif pct <= -10: action = f"Break {metric} down by product, region or customer group to find where the drop comes from, then check pricing, availability and demand there."
    elif pct >= 10 and driver: action = f"Find out what worked for {driver[0]} '{driver[1]}', the largest contributor to growth, and test whether the same approach can be repeated for other segments."
    elif pct >= 10: action = f"Identify what drove the rise in {metric} and make sure it can be sustained."
    else: action = f"{metric} is stable. Keep monitoring it, and look for segments that move against the overall trend."
    out = [_insight('trend', sev, f'{metric} {word} {abs(pct):.1f}% in the latest {unit}', text, action, cols, f'Period comparison + linear trend ({agg} per {unit})', steps, evidence)]
    if len(used) >= 4:
        hi, lo = used.idxmax(), used.idxmin()
        out.append(_insight('extremes', 'info', f'Best {unit}: {hi}, weakest: {lo}', f"{metric} peaked in **{hi}** ({_fmt(used[hi])}) and was lowest in **{lo}** ({_fmt(used[lo])}).",
                            f"Plan stock, staffing and campaigns around the strong {unit}s, and investigate what held back {lo}.", [date_col, metric],
                            f'Highest and lowest {unit}ly {agg}', [f'Calculated the {agg} of `{metric}` per {unit}.', f'Took the maximum ({hi}) and minimum ({lo}).'],
                            pd.DataFrame({'Period': used.index.astype(str), metric: used.values})))
    return out


def _segment_insight(df, metric, dims):
    if not dims or _agg_for(metric) != 'sum': return []
    dim = dims[0]; g = pd.to_numeric(df[metric], errors='coerce').groupby(df[dim]).sum().sort_values(ascending=False)
    total = g.sum()
    if total == 0 or len(g) < 2: return []
    share = (g / total * 100); top, low = share.index[0], share.index[-1]
    sev = 'warning' if share.iloc[0] >= 50 else 'info'
    ev = pd.DataFrame({dim: g.index, f'Total {metric}': g.values, 'Share %': share.values})
    return [_insight('segments', sev, f'{top} brings {share.iloc[0]:.0f}% of {metric}', f"By **{dim}**, **{top}** contributes **{share.iloc[0]:.1f}%** of total {metric}; the smallest contributor is **{low}** ({share.iloc[-1]:.1f}%).",
                     (f"Reliance on one {dim} is a risk: protect '{top}' and work on growing the others." if sev == 'warning' else f"Review '{low}' to decide whether to improve or phase it out, and learn from what makes '{top}' succeed."),
                     [dim, metric], f'Share of total {metric} by {dim}', [f'Summed `{metric}` for each `{dim}` value.', 'Divided each sum by the overall total.'], ev)]


def _anomaly_insights(df):
    found = []
    for c in numeric_cols(df):
        s = pd.to_numeric(df[c], errors='coerce').dropna()
        if len(s) < 10: continue
        q1, q3 = s.quantile([.25, .75]); iqr = q3 - q1
        if not iqr: continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr; mask = (s < lo) | (s > hi)
        if mask.sum(): found.append((mask.mean(), c, int(mask.sum()), lo, hi, df.loc[s[mask].index].head(10)))
    out = []
    for frac, c, n, lo, hi, rows in sorted(found, reverse=True)[:2]:
        out.append(_insight('anomalies', 'warning' if frac > .05 else 'info', f'{n} unusual value(s) in {c}', f"**{c}** has **{n}** value(s) ({frac * 100:.1f}% of rows) outside the normal range {_fmt(lo)} to {_fmt(hi)}.",
                            'Check whether these are data-entry errors or genuine large/small cases. Fix errors in Data Cleaning, and study genuine ones: they may be your best customers or biggest problems.', [c],
                            'IQR rule (1.5 × interquartile range)', [f'Found the 25th and 75th percentiles of `{c}`.', f'Normal range = Q1 − 1.5×IQR to Q3 + 1.5×IQR = {_fmt(lo)} to {_fmt(hi)}.', 'Counted values outside that range.'], rows))
    return out


def _correlation_insight(df):
    nums = numeric_cols(df)
    if len(nums) < 2 or len(df) < 10: return []
    corr = df[nums].apply(pd.to_numeric, errors='coerce').corr().abs(); arr = corr.to_numpy(copy=True); np.fill_diagonal(arr, 0); corr = pd.DataFrame(arr, index=corr.index, columns=corr.columns)
    a, b = corr.stack().idxmax(); r = df[a].corr(df[b])
    if abs(r) < .7: return []
    return [_insight('correlation', 'info', f'{a} and {b} move together', f"**{a}** and **{b}** have a {'positive' if r > 0 else 'negative'} correlation of **{r:.2f}**. This shows they move together, not that one causes the other.",
                     f"If {a} is something you can influence, test whether changing it affects {b} before relying on the link.", [a, b], 'Pearson correlation', [f'Calculated the correlation between `{a}` and `{b}` across all rows: {r:.2f}.', 'Flagged it because the absolute value is at least 0.70.'],
                     df[[a, b]].head(10))]


def _quality_insights(df):
    out = []; miss = df.isna().mean().sort_values(ascending=False); bad = miss[miss > .05]
    if len(bad):
        c = bad.index[0]
        out.append(_insight('missing', 'warning', f'{c} is {bad.iloc[0] * 100:.0f}% empty', f"{len(bad)} column(s) have more than 5% missing values; the worst is **{c}** ({bad.iloc[0] * 100:.1f}%).",
                            'Fill or collect the missing values (Data Cleaning page) before trusting results that use these columns.', list(bad.index), 'Share of empty cells per column', ['Counted empty cells in each column and divided by the number of rows.', 'Flagged columns above 5%.'],
                            bad.rename('Missing share').reset_index().rename(columns={'index': 'Column'})))
    dup = int(df.duplicated().sum())
    if dup: out.append(_insight('duplicates', 'info', f'{dup} duplicate row(s)', f'**{dup}** row(s) are exact copies of other rows.', 'Remove duplicates in Data Cleaning so totals are not inflated.', list(df.columns), 'Exact-match duplicate check', ['Compared every row with all other rows across all columns.'], df[df.duplicated(keep=False)].head(10)))
    return out


def generate_insights(df: pd.DataFrame) -> list[dict]:
    date_col = find_date_col(df); metric = find_metric(df)
    dims = find_dims(df, exclude=(date_col,) if date_col else ())
    out = []
    if date_col and metric: out += _trend_insights(df, date_col, metric, dims)
    if metric: out += _segment_insight(df, metric, dims)
    out += _anomaly_insights(df) + _correlation_insight(df) + _quality_insights(df)
    return sorted(out, key=lambda i: SEVERITY_ORDER[i['severity']])


# ---------- storytelling ----------
def build_story(df: pd.DataFrame, insights: list[dict], name: str = 'your dataset') -> list[tuple[str, list[str]]]:
    by = {}
    for i in insights: by.setdefault(i['kind'], []).append(i)
    date_col = find_date_col(df)
    intro = f"{name} has **{len(df):,} rows** and **{df.shape[1]} columns**."
    if date_col:
        d = pd.to_datetime(df[date_col], errors='coerce').dropna()
        if len(d): intro += f" It covers **{d.min():%d %b %Y} to {d.max():%d %b %Y}** (column `{date_col}`)."
    miss = int(df.isna().sum().sum()); intro += f" There are {miss:,} empty cells and {int(df.duplicated().sum()):,} duplicate rows."
    story = [('The big picture', [intro])]
    if 'trend' in by: story.append(('What is happening', [by['trend'][0]['text']] + ([by['extremes'][0]['text']] if 'extremes' in by else [])))
    else: story.append(('What is happening', ['No date column and numeric measure were found, so a trend over time cannot be described. Add a date column to unlock trend stories.']))
    if 'segments' in by: story.append(('Where it comes from', [by['segments'][0]['text']]))
    if 'anomalies' in by: story.append(('Unusual points', [i['text'] for i in by['anomalies']]))
    if 'correlation' in by: story.append(('Relationships', [by['correlation'][0]['text']]))
    actions = [f"{i['action']}" for i in insights if i['severity'] in ('warning', 'positive')][:4] or [i['action'] for i in insights[:3]]
    if actions: story.append(('What to do next', [f'{n}. {a}' for n, a in enumerate(actions, 1)]))
    return story


def story_markdown(story) -> str:
    return '\n\n'.join(f'#### {h}\n' + '\n\n'.join(lines) for h, lines in story)


# ---------- one-click EDA ----------
def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in df.columns:
        s = df[c]; num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
        rows.append({'Column': c, 'Type': 'Numeric' if num else 'Date/time' if pd.api.types.is_datetime64_any_dtype(s) else 'Text/category', 'Missing': int(s.isna().sum()), 'Missing %': round(s.isna().mean() * 100, 2),
                     'Unique': int(s.nunique(dropna=True)), 'Min': s.min() if num else None, 'Mean': round(float(s.mean()), 3) if num else None, 'Max': s.max() if num else None,
                     'Most common': str(s.mode(dropna=True).iloc[0]) if s.notna().any() else None})
    return pd.DataFrame(rows)


def eda_figures(df: pd.DataFrame, max_rows: int = 50000) -> list[tuple[str, str, object]]:
    d = df.sample(max_rows, random_state=42) if len(df) > max_rows else df
    figs = []; nums = numeric_cols(d)
    for c in nums[:6]: figs.append(('Distributions', f'Distribution of {c}', px.histogram(d, x=c, marginal='box', title=f'Distribution of {c}')))
    for c in find_dims(d, max_card=50, limit=4):
        vc = d[c].value_counts().head(10).rename_axis(c).reset_index(name='Rows'); figs.append(('Categories', f'Top values of {c}', px.bar(vc, x=c, y='Rows', title=f'Top values of {c}')))
    if len(nums) >= 2: figs.append(('Relationships', 'Correlation heatmap', px.imshow(d[nums].apply(pd.to_numeric, errors='coerce').corr(), text_auto='.2f', aspect='auto', color_continuous_midpoint=0, title='Correlation heatmap')))
    date_col, metric = find_date_col(d), find_metric(d)
    if date_col and metric:
        ps = period_series(d, date_col, metric)
        if ps is not None and len(ps[0]) >= 2: figs.append(('Time', f'{metric} over time', px.line(pd.DataFrame({'Period': ps[0].index.astype(str), metric: ps[0].values}), x='Period', y=metric, markers=True, title=f'{metric} over time')))
    miss = d.isna().mean().mul(100)
    if (miss > 0).any(): figs.append(('Quality', 'Missing values by column', px.bar(miss[miss > 0].rename('Missing %').rename_axis('Column').reset_index(), x='Column', y='Missing %', title='Missing values by column')))
    return figs


def eda_report_html(df: pd.DataFrame, name: str, insights: list[dict], story) -> str:
    e = html.escape; parts = []
    parts.append(f'<h1>Exploratory data analysis: {e(name)}</h1><p class="muted">Generated by InsightX</p>')
    parts.append(f'<div class="kpis"><div><b>{len(df):,}</b>rows</div><div><b>{df.shape[1]}</b>columns</div><div><b>{int(df.isna().sum().sum()):,}</b>missing cells</div><div><b>{int(df.duplicated().sum()):,}</b>duplicate rows</div></div>')
    parts.append('<h2>Data story</h2>' + ''.join(f'<h3>{e(h)}</h3>' + ''.join(f"<p>{e(re.sub(r'[*`]', '', l))}</p>" for l in lines) for h, lines in story))
    parts.append('<h2>Recommendations and how they were calculated</h2>')
    for i in insights: parts.append(f"<div class='card'><h3>{e(i['title'])}</h3><p>{e(re.sub(r'[*`]', '', i['text']))}</p><p><b>Suggested action:</b> {e(i['action'])}</p><p class='muted'><b>Columns:</b> {e(', '.join(map(str, i['columns'])))} &middot; <b>Method:</b> {e(i['method'])}</p><ol class='muted'>" + ''.join(f"<li>{e(re.sub(r'[`]', '', s))}</li>" for s in i['steps']) + '</ol></div>')
    parts.append('<h2>Column summary</h2>' + column_summary(df).to_html(index=False, escape=True, border=0, na_rep=''))
    first = True
    for group, title, fig in eda_figures(df):
        fig.update_layout(template='plotly_white'); parts.append(f'<h2>{e(group)}: {e(title)}</h2>' + fig.to_html(full_html=False, include_plotlyjs='cdn' if first else False)); first = False
    css = 'body{font-family:Segoe UI,Arial,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;color:#1b212b}h1{color:#E5502F}h2{border-bottom:2px solid #e5e9ef;padding-bottom:.3rem;margin-top:2rem}.muted{color:#667085;font-size:.9rem}.kpis{display:flex;gap:1rem}.kpis div{flex:1;background:#f4f6f9;border-radius:10px;padding:.8rem;text-align:center}.kpis b{display:block;font-size:1.5rem}.card{background:#f9fafb;border-left:4px solid #FF6B4A;padding:.6rem 1rem;margin:.8rem 0;border-radius:6px}table{border-collapse:collapse;font-size:.85rem}td,th{padding:.3rem .6rem;border-bottom:1px solid #e5e9ef;text-align:left}'
    return f'<!doctype html><html><head><meta charset="utf-8"><title>InsightX EDA - {e(name)}</title><style>{css}</style></head><body>' + ''.join(parts) + '</body></html>'


# ---------- dataset comparison ----------
def compare_datasets(a: pd.DataFrame, b: pd.DataFrame, key: str | None = None) -> dict:
    res = {'insights': [], 'numeric': pd.DataFrame(), 'categories': pd.DataFrame(), 'schema': {}, 'rows': None, 'rows_error': None, 'trend': None}
    ins = res['insights']
    pr = _pct(len(a), len(b))
    ins.append(_insight('size', 'info', f'Rows: {len(a):,} → {len(b):,}', f"Dataset B has **{len(b):,}** rows versus **{len(a):,}** in A" + (f" ({pr:+.1f}%)." if pr is not None else '.'),
                        'Make sure the two files cover comparable periods or populations before reading differences as real change.', [], 'Row counts', [f'Counted rows: A = {len(a):,}, B = {len(b):,}.']))
    added, removed = [c for c in b.columns if c not in a.columns], [c for c in a.columns if c not in b.columns]
    common = [c for c in a.columns if c in b.columns]; changed = [(c, str(a[c].dtype), str(b[c].dtype)) for c in common if str(a[c].dtype) != str(b[c].dtype)]
    res['schema'] = {'added': added, 'removed': removed, 'type_changed': changed}
    if added or removed or changed:
        bits = ([f"new in B: {', '.join(map(str, added))}"] if added else []) + ([f"missing from B: {', '.join(map(str, removed))}"] if removed else []) + ([f"type changed: {', '.join(c for c, *_ in changed)}"] if changed else [])
        ins.append(_insight('schema', 'warning', 'The columns differ between datasets', 'Structure changes: ' + '; '.join(bits) + '.', 'Confirm these changes are intended; renamed columns can make a metric look like it disappeared.', added + removed + [c for c, *_ in changed], 'Column name and type comparison', ['Compared column names and data types of A and B.']))
    num_a, num_b = set(numeric_cols(a)), set(numeric_cols(b)); na = [c for c in common if c in num_a and c in num_b]
    rows = []
    for c in na:
        sa, sb = pd.to_numeric(a[c], errors='coerce'), pd.to_numeric(b[c], errors='coerce')
        rows.append({'Column': c, 'Mean A': sa.mean(), 'Mean B': sb.mean(), 'Mean change %': _pct(sa.mean(), sb.mean()), 'Total A': sa.sum(), 'Total B': sb.sum(), 'Total change %': _pct(sa.sum(), sb.sum()), 'Missing A %': sa.isna().mean() * 100, 'Missing B %': sb.isna().mean() * 100})
    res['numeric'] = pd.DataFrame(rows).round(3)
    if rows:
        for r in sorted([r for r in rows if r['Mean change %'] is not None and abs(r['Mean change %']) >= 1], key=lambda r: -abs(r['Mean change %']))[:3]:
            c = r['Column']; up = r['Mean change %'] > 0
            tail = f"; the total moved {r['Total change %']:+.1f}% (affected by the different row counts)." if r['Total change %'] is not None else '.'
            ins.append(_insight('numeric', 'info', f"Average {c} {'rose' if up else 'fell'} {abs(r['Mean change %']):.1f}%", f"The average **{c}** moved from **{_fmt(r['Mean A'])}** to **{_fmt(r['Mean B'])}** ({r['Mean change %']:+.1f}%)" + tail,
                                f"Investigate what changed in {c}: pricing, mix of products/customers, or data collection.", [c], 'Mean and total comparison', [f'Calculated the mean and sum of `{c}` in each dataset.', 'Change % = (B − A) ÷ |A|.'], res['numeric'][res['numeric']['Column'] == c]))
    cat_rows = []
    for c in [c for c in common if c not in num_a and not pd.api.types.is_datetime64_any_dtype(a[c])]:
        if max(a[c].nunique(), b[c].nunique()) > 30: continue
        sa, sb = a[c].value_counts(normalize=True), b[c].value_counts(normalize=True)
        for v in sa.index.union(sb.index): cat_rows.append({'Column': c, 'Value': v, 'Share A %': sa.get(v, 0) * 100, 'Share B %': sb.get(v, 0) * 100, 'Shift (pp)': (sb.get(v, 0) - sa.get(v, 0)) * 100})
    res['categories'] = pd.DataFrame(cat_rows).round(2).sort_values('Shift (pp)', key=abs, ascending=False).head(40) if cat_rows else pd.DataFrame()
    for _, r in res['categories'].head(2).iterrows():
        if abs(r['Shift (pp)']) >= 3:
            ins.append(_insight('category', 'info', f"{r['Column']} = {r['Value']}: share {r['Shift (pp)']:+.1f} pp", f"In **{r['Column']}**, **{r['Value']}** went from **{r['Share A %']:.1f}%** of rows to **{r['Share B %']:.1f}%**.", 'Check whether this shift reflects a real change in mix or a different sampling of the data.', [r['Column']], 'Share of rows per category', [f"Counted rows per `{r['Column']}` value and divided by each dataset's row count.", 'Shift = share in B − share in A (percentage points).'], res['categories'][res['categories']['Column'] == r['Column']].head(8)))
    for c in common:
        if c in num_a or pd.api.types.is_datetime64_any_dtype(a[c]) or max(a[c].nunique(), b[c].nunique()) > 30: continue
        new, gone = sorted(set(b[c].dropna()) - set(a[c].dropna()), key=str), sorted(set(a[c].dropna()) - set(b[c].dropna()), key=str)
        if new or gone:
            ins.append(_insight('category', 'warning', f'Values changed in {c}', (f"New in B: {', '.join(map(str, new[:8]))}. " if new else '') + (f"No longer in B: {', '.join(map(str, gone[:8]))}." if gone else ''), 'Check whether items were launched, discontinued or renamed.', [c], 'Set comparison of distinct values', [f'Listed distinct values of `{c}` in each dataset and compared them.'])); break
    if key:
        if key not in common: res['rows_error'] = 'The key column must exist in both datasets.'
        elif a[key].duplicated().any() or b[key].duplicated().any(): res['rows_error'] = f'`{key}` is not unique in both datasets, so rows cannot be matched. Pick a unique ID column.'
        else:
            ka, kb = a.set_index(key), b.set_index(key); both = ka.index.intersection(kb.index); cols = [c for c in ka.columns if c in kb.columns]; changes = []
            for c in cols:
                x, y = ka.loc[both, c], kb.loc[both, c]
                if c in num_a and c in num_b: diff = ~np.isclose(pd.to_numeric(x, errors='coerce'), pd.to_numeric(y, errors='coerce'), equal_nan=True)
                else: diff = (x.astype(str) != y.astype(str)).values
                for k, o, n in zip(both[diff], x[diff], y[diff]): changes.append({key: k, 'Column': c, 'Old (A)': o, 'New (B)': n})
            ch = pd.DataFrame(changes); n_changed = int(ch[key].nunique()) if len(ch) else 0
            res['rows'] = {'added': int(len(kb.index.difference(ka.index))), 'removed': int(len(ka.index.difference(kb.index))), 'changed': n_changed, 'unchanged': int(len(both) - n_changed), 'changes': ch.head(300)}
            ins.append(_insight('rows', 'info', f"{res['rows']['added']:,} added, {res['rows']['removed']:,} removed, {n_changed:,} changed", f"Matching rows on `{key}`: **{res['rows']['added']:,}** rows only in B, **{res['rows']['removed']:,}** only in A, **{n_changed:,}** present in both with different values.",
                                'Review the changed cells below to confirm they are expected updates.', [key], 'Row matching on a key column', [f'Matched rows of A and B using `{key}`.', 'Compared every shared column cell by cell.'], ch.head(10)))
    da, db_ = find_date_col(a), find_date_col(b)
    if da and db_:
        m = find_metric(a)
        if m and m in num_b:
            pa, pb = period_series(a, da, m), period_series(b, db_, m)
            if pa is not None and pb is not None: res['trend'] = {'metric': m, 'A': pd.DataFrame({'Period': pa[0].index.astype(str), m: pa[0].values}), 'B': pd.DataFrame({'Period': pb[0].index.astype(str), m: pb[0].values})}
    return res
