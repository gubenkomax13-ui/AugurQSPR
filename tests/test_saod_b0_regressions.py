import ast
import re
import warnings
from pathlib import Path

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from modules import saod2_core as saod


def test_saod_real_data_status_codes_and_names():
    df = pd.read_excel(Path('файлы для проб/153.xlsx'))
    result = saod.run_saod2_analysis(df, 'SMILES', 'Bp exp')
    assert result['status'] == 'success'
    suspicion = result['suspicion']
    assert len(suspicion) == len(df)
    assert suspicion['final_status_code'].equals(suspicion['final_status'].map(saod.saod_status_code))
    assert suspicion['name'].fillna('').ne('').all()
    assert any('convergence' in w.lower() for w in result['warnings'])


def test_convergence_warning_is_reported_and_other_warnings_remain_visible():
    @saod._saod_capture_convergence
    def analysis():
        warnings.warn('did not converge', ConvergenceWarning)
        warnings.warn('other issue', UserWarning)
        return {'warnings': []}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        result = analysis()
    assert any('did not converge' in x for x in result['warnings'])
    assert any(str(w.message) == 'other issue' for w in caught)


def test_source_detection_ignores_row_identifiers_but_accepts_real_source():
    tree = ast.parse(Path('qspr_app.py').read_text(encoding='utf8'))
    wanted = {'qspr_norm_column_name', 'qspr_pick_columns_by_aliases', 'qspr_detect_optional_columns'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted or isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'QSPR_OPTIONAL_COLUMN_ALIASES' for t in n.targets)]
    ns = {'pd': pd, 're': re}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), 'qspr_app.py', 'exec'), ns)
    detect = ns['qspr_detect_optional_columns']
    assert 'source' not in detect(pd.DataFrame(columns=['Name', 'source_index', 'source_row']))
    assert detect(pd.DataFrame(columns=['source_index', 'source']))['source'] == 'source'


def test_explicit_lowercase_name_has_priority():
    df = pd.DataFrame({'SMILES': ['CC'], 'y': [1], 'name': ['chosen'], 'Name': ['other']})
    result = saod.saod2_prepare_structures(df, 'SMILES', 'y')
    assert result.loc[0, 'name'] == 'chosen'


def test_grouped_saod_ui_displays_results_without_nested_expanders():
    import os
    import subprocess
    import sys
    env = dict(os.environ, PYTHONUTF8='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    proc = subprocess.run([sys.executable, 'publication_readiness/verification/saod_fix_9222d12/ui_context.py'], env=env, capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert 'GROUPED UI ASSERTIONS PASSED' in proc.stdout
