import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analytics as an


def sales(drop=True):
    rng = np.random.default_rng(0); rows = []
    for m in range(1, 13):
        for p, base in [('Burger', 100), ('Latte', 80), ('Cake', 60)]:
            for _ in range(10):
                f = .4 if (drop and m == 12 and p == 'Burger') else 1.0
                rows.append({'date': f'2025-{m:02d}-{rng.integers(1, 28):02d}', 'product': p, 'region': 'N' if _ % 2 else 'S', 'revenue': base * f * rng.uniform(.8, 1.2)})
    rows.append({'date': '2025-12-31', 'product': 'Cake', 'region': 'N', 'revenue': 60})
    return pd.DataFrame(rows)


def test_decline_is_detected_and_attributed_to_segment():
    ins = an.generate_insights(sales())
    trend = next(i for i in ins if i['kind'] == 'trend')
    assert trend['severity'] == 'warning' and 'fell' in trend['text'] and 'Burger' in trend['text'] and 'Burger' in trend['action']


def test_every_insight_is_explainable():
    for i in an.generate_insights(sales()):
        assert i['columns'] is not None and i['method'] and i['steps'] and isinstance(i['evidence'], list)


def test_story_and_report_build():
    df = sales(); ins = an.generate_insights(df); story = an.build_story(df, ins, 'x.csv')
    assert [h for h, _ in story][0] == 'The big picture' and 'What to do next' in [h for h, _ in story]
    html = an.eda_report_html(df, '<b>x</b>.csv', ins, story)
    assert '<b>x</b>' not in html and 'Exploratory data analysis' in html


def test_no_date_dataset_still_works():
    df = pd.DataFrame({'a': range(30), 'b': np.arange(30) * 2.0, 'c': ['x', 'y'] * 15})
    ins = an.generate_insights(df); assert isinstance(ins, list)
    assert 'cannot be described' in an.story_markdown(an.build_story(df, ins))


def test_compare_detects_changes():
    a = sales(False).assign(id=range(361)); b = a.copy(); b['revenue'] *= 1.2; b.loc[b['product'] == 'Latte', 'product'] = 'Tea'
    r = an.compare_datasets(a, b, key='id')
    assert any('rose 20.0%' in i['title'] for i in r['insights'])
    assert r['rows']['changed'] > 0 and r['rows']['added'] == 0
    assert any(i['kind'] == 'category' and i['severity'] == 'warning' for i in r['insights'])


def test_compare_schema_and_bad_key():
    a = pd.DataFrame({'id': [1, 2, 2], 'x': [1, 2, 3]}); b = pd.DataFrame({'id': [1, 2, 3], 'y': [1, 2, 3]})
    r = an.compare_datasets(a, b, key='id')
    assert r['schema']['added'] == ['y'] and r['schema']['removed'] == ['x'] and r['rows_error']
