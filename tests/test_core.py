import importlib.util
from pathlib import Path
import pandas as pd

APP = Path(__file__).resolve().parents[1] / 'app.py'

# Importing Streamlit apps executes UI code, so test the core behavior through an AST-safe extraction.
def load_helpers():
    import ast
    source = APP.read_text(encoding='utf-8')
    tree = ast.parse(source)
    wanted = {'detect_type', 'profile', 'insights', 'resolve_col', 'ask_data'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    module = ast.Module(body=nodes, type_ignores=[])
    namespace = {}
    import numpy as np
    namespace.update({'np': np, 'pd': pd, 're': __import__('re')})
    exec(compile(module, str(APP), 'exec'), namespace)
    return namespace


def test_profile_counts_missing_and_duplicates():
    h = load_helpers()
    df = pd.DataFrame({'category':['a','b','a'], 'value':[1, None, 1]})
    types, summary = h['profile'](df)
    assert summary['rows'] == 3
    assert summary['columns'] == 2
    assert summary['missing'] == 1
    assert summary['duplicates'] == 1
    assert 0 <= summary['quality'] <= 100
    assert len(types) == 2


def test_question_overview_and_missing_values():
    h = load_helpers()
    df = pd.DataFrame({'product':['Tea','Coffee','Tea'], 'revenue':[10,20,None]})
    answer, table = h['ask_data'](df, 'Give me an overview of this dataset')
    assert '3 rows' in answer
    answer, table = h['ask_data'](df, 'Show missing values')
    assert table is not None and 'Missing' in table.columns


def test_top_products_query():
    h = load_helpers()
    df = pd.DataFrame({'product':['Tea','Coffee','Tea','Coffee'], 'revenue':[10,30,20,5]})
    answer, table = h['ask_data'](df, 'What are the top 2 products by revenue?')
    assert table is not None
    assert table.iloc[0, 0] == 'Coffee'


def test_outlier_detection_query():
    h = load_helpers()
    df = pd.DataFrame({'value':[1,2,2,3,3,4,1000]})
    answer, table = h['ask_data'](df, 'Find outliers')
    assert table is not None
    assert 1000 in table['value'].values


def test_correlation_question_returns_table():
    h = load_helpers()
    df = pd.DataFrame({'x':[1,2,3,4], 'y':[2,4,6,8]})
    answer, table = h['ask_data'](df, 'Show correlations')
    assert table is not None
    assert 'x' in table.columns and 'y' in table.columns
