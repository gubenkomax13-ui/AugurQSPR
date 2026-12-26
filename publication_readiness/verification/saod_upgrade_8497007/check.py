import hashlib, json, platform, subprocess, sys
from pathlib import Path
import rdkit, pandas as pd
from modules.saod_analogs import compare, trends
from modules.saod2_core import run_saod2_analysis

here = Path(__file__).resolve().parent
old = here.parent / "saod_analog_b601eff"
sys.path.insert(0, str(old))
from run import CONFIG, load

def check(name):
    df, path, sm, prop = load(name)
    prior = json.loads((old/name/'saod_meta.json').read_text(encoding='utf8'))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == prior['input_sha256']
    assert sorted(df.source_position.tolist()) == prior['source_positions']
    r = run_saod2_analysis(df, sm, prop)
    assert not r['errors'], r['errors']
    data = r['processed']
    pairs, nodes = compare(data)
    t = trends(pairs)
    assert pairs.delta.eq(pairs.value_b - pairs.value_a).all()
    other, _ = compare(data.assign(property_value=-data.property_value).sample(frac=1, random_state=137))
    for col in ['smiles_a','smiles_b','core','change','similarity','context']:
        pd.testing.assert_series_equal(pairs[col], other[col])
    assert pairs.delta.eq(-other.delta).all()
    print(name, r['status'], 'series before/after',prior['member_records'],r['series_memberships'].get('record_id',pd.Series(dtype=str)).nunique(),
          'nodes/covered',len(nodes),int(nodes.neighbors.gt(0).sum()),'pairs',len(pairs),
          'different',int(pairs.relation.eq('разные').sum()),'different_exact',int((pairs.relation.eq('разные') & pairs.core.ne('')).sum()),
          'repeated',len(t),'warnings',r['warnings'])
    if len(t):
        print(t.head(3).to_string(index=False))

if __name__ == '__main__':
    if len(sys.argv)>1:
        check(sys.argv[1])
    else:
        print(platform.python_version(),rdkit.__version__,pd.__version__,flush=True)
        for name in CONFIG:
            subprocess.run([sys.executable,__file__,name],timeout=120,check=True)
