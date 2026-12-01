import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import charts


@pytest.fixture(scope='module')
def df():
    rng = np.random.default_rng(1); n = 300
    return pd.DataFrame({'date': pd.date_range('2025-01-01', periods=n, freq='D').astype(str), 'product': rng.choice(list('ABCDEFGHIJKL'), n), 'region': rng.choice(['N', 'S', 'E', 'W'], n),
                         'quantity': rng.integers(1, 10, n), 'price': rng.uniform(5, 50, n), 'revenue': rng.uniform(10, 500, n)})


def options(**extra):
    base = dict(cat='product', x='quantity', y='revenue', z='price', color=None, size=None, ys=['quantity', 'price', 'revenue'], agg='sum', top=8)
    return {**base, **extra}


@pytest.mark.parametrize('name', list(charts.CHARTS))
def test_every_chart_builds_with_and_without_color(df, name):
    fn, fields = charts.CHARTS[name]
    for color in (None, 'region'):
        o = options(color=color, size='quantity' if 'size!' in fields or 'size' in fields else None)
        try: fig = fn(df, o)
        except charts.ChartError: assert color is None; continue          # charts that need a group may refuse an empty choice
        assert isinstance(fig, go.Figure) and len(fig.data) > 0


def test_3d_chart_types_are_really_3d(df):
    for name in [n for n in charts.CHARTS if n.startswith('3D')]:
        fig = charts.CHARTS[name][0](df, options(size='quantity'))
        assert any(t.type in ('mesh3d', 'scatter3d', 'surface') for t in fig.data), name


def test_missing_requirements_give_friendly_error(df):
    with pytest.raises(charts.ChartError): charts.CHARTS['Stacked bar chart'][0](df, options(color=None))
    with pytest.raises(charts.ChartError): charts.CHARTS['Radar chart'][0](df, options(ys=['price']))


def test_line_chart_groups_dates_by_month(df):
    fig = charts.CHARTS['Line chart'][0](df, options(cat='date'))
    assert len(fig.data[0].x) <= 12
