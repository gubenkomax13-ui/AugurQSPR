from pathlib import Path
import hashlib, platform
import pandas as pd
import numpy as np
import rdkit
from modules.saod_analogs import compare, ORDER_CHANGE
from modules.saod2_core import run_saod2_analysis, SAOD_VERSION

out = Path(__file__).parent
src = Path('файлы для проб/153.xlsx')
ref = out.parent/'alkene_bp_60c2679/NIST_153.csv'

def inputs():
    a = pd.read_excel(src)
    p = pd.read_csv(ref)
    assert len(a)==116 and len(p)==86 and p.CAS.is_unique
    assert p.alk_C.eq(p.id153.map(a.set_index("№")["Bp exp"])).all()
    return pd.concat([pd.DataFrame(dict(record_id=a['№'].astype(str),s=a.SMILES,y=a['Bp exp'])),
                      pd.DataFrame(dict(record_id=p.CAS,s=p.smiles,y=p.median_C))],ignore_index=True)

if __name__=="__main__":
    print(platform.python_version(),rdkit.__version__,pd.__version__,SAOD_VERSION)
    for f in (src,ref):
        print(f,hashlib.sha256(f.read_bytes()).hexdigest())
    p=pd.read_csv(ref)
    p.id153=p.id153.astype(str)
    target=p.set_index(['id153','CAS']).sort_index()
    for seed in (None,137):
        data=inputs()
        if seed:
            data=data.sample(frac=1,random_state=seed).reset_index(drop=True)
        r=run_saod2_analysis(data,'s','y')
        print(seed,r['status'],r['errors'],r['warnings'])
        assert not r['errors']
        pairs,_=compare(r['processed'])
        q=pairs[pairs.change.eq(ORDER_CHANGE)].set_index(['ids_a','ids_b']).sort_index()
        print(len(q),'missing',len(target.index.difference(q.index)),'extra',len(q.index.difference(target.index)))
        assert q.index.is_unique and q.index.equals(target.index)
        np.testing.assert_allclose(q.delta,target.delta_C,atol=1e-7)
        assert (q.geometry==target.geometry).all()
        assert (q.chain.eq('линейная')==target.chain.eq('linear')).all()
        assert (q.location.eq('концевая')==target.bond.eq('terminal')).all()
        assert (q.position==target.position).where(target.position.notna(),True).all()
        print(q.groupby(['chain','location']).delta.agg(['size','median']))
        print('previous',target.saod_found.sum(),'new',(~target.saod_found).sum(),'PASS')
        q.index.names=target.index.names
        q.join(target[['saod_found','NIST']]).to_csv(out/f'pairs_{seed}.csv',encoding='utf-8-sig')
