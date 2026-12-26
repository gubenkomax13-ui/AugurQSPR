from fetch import *
import numpy as np
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analogs import compare
src=Path('файлы для проб/153.xlsx')
d=pd.read_excel(src)
print('153.xlsx',len(d),hashlib.sha256(src.read_bytes()).hexdigest())
d['graph']=d.SMILES.map(skeleton)
assert d.graph.is_unique
a=d.set_index('graph')
rows=[]
refs=[]
for f in sorted(db.glob('*.json')):
    x=json.loads(f.read_text())
    if not x['values']:continue
    refs.extend(dict(CAS=x['cas'],T_K=float(v),T_C=round(float(v)-273.15,5),reference=ref,
                     TRC='Uncertainty assigned by TRC' in note,NIST=x['url']) for v,ref,note in x['values'])
    s=x['s']
    m=Chem.MolFromSmiles(s)
    k=skeleton(s)
    r=a.loc[k]
    assert Chem.MolToInchiKey(m)==x['key']
    n=m.GetNumAtoms()
    b,=[i for i in m.GetBonds() if i.GetBondTypeAsDouble()==2]
    ends=[b.GetBeginAtom(),b.GetEndAtom()]
    terminal=min(t.GetDegree() for t in ends)==1
    linear=max(t.GetDegree() for t in m.GetAtoms())<=2
    dist=Chem.GetDistanceMatrix(m)
    loc=min(dist[t.GetIdx(),u.GetIdx()] for t in ends for u in m.GetAtoms() if u.GetDegree()==1)+1 if linear else None
    stereo={'STEREOE':'E','STEREOZ':'Z'}.get(str(b.GetStereo()),'-')
    if any(str(z.type)=='Bond_Double' and str(z.specified)!='Specified' for z in Chem.FindPotentialStereo(m)):stereo='?'
    # Independently match connectivity ignoring bond order.
    q=Chem.MolFromSmarts(Chem.MolToSmiles(m,isomericSmiles=False).replace('=','~'))
    assert Chem.MolFromSmiles(r.SMILES).HasSubstructMatch(q) and len(k.replace('(','').replace(')',''))==n
    vals=np.array([float(v[0]) for v in x['values']])-273.15
    trc=[float(v[0])-273.15 for v in x['values'] if 'Uncertainty assigned by TRC' in v[2]]
    y=r['Bp exp']
    rows.append(dict(id153=r['№'],alkane=r.Name,alk_smiles=r.SMILES,alk_C=y,alkene=x['name'],CAS=x['cas'],
        smiles=Chem.MolToSmiles(m),median_C=np.median(vals),delta_C=np.median(vals)-y,
        carbon=n,chain='linear' if linear else 'branched',bond='terminal' if terminal else 'internal',
        position=loc,geometry=stereo,constitution=Chem.MolToSmiles(m,isomericSmiles=False),
        N=len(vals),min_C=min(vals),max_C=max(vals),ambiguous=min(vals)<=y<=max(vals),
        n_TRC=len(trc),delta_TRC=np.median(trc)-y if trc else None,NIST=x['url'],InChIKey=x['key']))
p=pd.DataFrame(rows).sort_values(['carbon','id153','position','geometry']).round(5)
assert p.smiles.is_unique
print('n',len(p),p.id153.nunique(),p.N.sum(),p.ambiguous.sum())
def stat(n,v):
    v=v.dropna()
    print(n,len(v),sum(v<0),sum(v==0),sum(v>0),np.round([v.min(),v.median(),v.max()],4))
stat('all',p.delta_C)
stat('per skeleton',p.groupby('id153').delta_C.median())
stat('known',p[p.geometry!='?'].delta_C)
stat('TRC',p.delta_TRC)
for key in ['bond',['chain','bond']]:
    for name,g in p.groupby(key):
        stat(name,g.delta_C)
        stat('TRC',g.delta_TRC)
t=p.pivot_table(index='id153',columns='bond',values='median_C',aggfunc='median')
stat('internal-terminal',t.internal-t.terminal)
z=p.pivot_table(index='constitution',columns='geometry',values='median_C',aggfunc='median')
stat('Z-E',z.Z-z.E)
print((z.Z-z.E).dropna())
print(p[p.carbon<=5][['alkane','alk_C','alkene','median_C','delta_C','geometry']].to_string(index=False))
print(p.sort_values('delta_C').iloc[[0,1,-2,-1]][['alkane','alk_C','alkene','median_C','delta_C','N','CAS']])
work=pd.concat([d[['SMILES','Bp exp']],p[['smiles','median_C']].rename(columns={'smiles':'SMILES','median_C':'Bp exp'})],ignore_index=True)
pairs,_=compare(saod2_prepare_structures(work,'SMILES','Bp exp'))
edges={tuple(sorted((r.smiles_a,r.smiles_b))) for r in pairs.itertuples()}
p['saod_found']=[tuple(sorted((skeleton(r.alk_smiles),r.smiles))) in edges for r in p.itertuples()]
print('SAOD',p.saod_found.sum())
p.to_csv(out/'NIST_153.csv',index=False,encoding='utf-8-sig')
with pd.ExcelWriter(out/'NIST_153.xlsx',engine='openpyxl') as w:
    for name,table in [('Пары',p),('Источники',pd.DataFrame(refs)),('Без пары',d[~d['№'].isin(p.id153)]),('Положение',t.assign(delta=t.internal-t.terminal).reset_index()),('Геометрия',z.assign(delta=z.Z-z.E).reset_index())]:
        table.to_excel(w,sheet_name=name,index=False)
        sh=w.sheets[name]
        sh.freeze_panes='C2'
        sh.auto_filter.ref=sh.dimensions
        for col in sh.columns:
            sh.column_dimensions[col[0].column_letter].width=min(42,max(len(str(cell.value)) for cell in col)+3)
            col[0].fill=__import__('openpyxl').styles.PatternFill('solid',fgColor='154462')
            col[0].font=__import__('openpyxl').styles.Font(color='FFFFFF',bold=True)
            if col[0].value=='NIST':
                for c in col[1:]:
                    c.hyperlink=c.value
                    c.style='Hyperlink'

