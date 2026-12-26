from pathlib import Path
import hashlib, platform, re
import pandas as pd
import numpy as np
import rdkit
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from modules.saod_analogs import compare
from modules.saod2_core import saod2_prepare_structures

out = Path(__file__).parent
src = Path("файлы для проб/organic_compounds_normal_boiling_points_enriched.csv")
df = pd.read_csv(src)
print(platform.python_version(),rdkit.__version__,pd.__version__,np.__version__,len(df))
for file in (src,out/'PROTOCOL.md'):
    print(file,hashlib.sha256(file.read_bytes()).hexdigest())
print(df.pressure_condition.value_counts(dropna=False))
rows=[]
for r in df.itertuples():
    if not re.fullmatch(r'C\d*H\d+',str(r.molecular_formula)):
        continue
    m=Chem.MolFromSmiles(str(r.canonical_smiles))
    if not m or len(Chem.GetMolFrags(m))!=1 or m.GetRingInfo().NumRings():
        continue
    if any(a.GetAtomicNum()!=6 or a.GetFormalCharge() or a.GetIsotope() or a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        continue
    bonds=[b for b in m.GetBonds() if b.GetBondTypeAsDouble()!=1]
    if len(bonds)>1 or (bonds and bonds[0].GetBondTypeAsDouble()!=2):
        continue
    if not str(r.pressure_condition).startswith('normal boiling point') or not np.isfinite(r.boiling_point_C) or abs(r.boiling_point_K-273.15-r.boiling_point_C)>.01 or CalcMolFormula(m)!=r.molecular_formula or (pd.notna(r.inchi_key) and Chem.MolToInchiKey(m)!=r.inchi_key):
        print("excluded metadata",r.source_line_number,r.name,r.canonical_smiles,r.inchi_key,Chem.MolToInchiKey(m))
        continue
    n=m.GetNumAtoms()
    branched=max(a.GetDegree() for a in m.GetAtoms())>2
    smi=Chem.MolToSmiles(m)
    g=Chem.Mol(m)
    Chem.RemoveStereochemistry(g)
    constitution=Chem.MolToSmiles(g)
    stereo='NA_geometry'
    loc=0
    end=False
    if bonds:
        b=bonds[0]
        atoms=[b.GetBeginAtom(),b.GetEndAtom()]
        end=min(a.GetDegree() for a in atoms)==1
        if not branched:
            dist=Chem.GetDistanceMatrix(m)
            loc=int(min(dist[a.GetIdx(),x.GetIdx()] for a in atoms for x in m.GetAtoms() if x.GetDegree()==1))+1
        stereo={'STEREOE':'E','STEREOZ':'Z'}.get(str(b.GetStereo()),stereo)
        if any(str(x.type)=='Bond_Double' and str(x.specified)!='Specified' for x in Chem.FindPotentialStereo(m)):
            stereo='unspecified'
        g.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
        for atom in g.GetAtoms():
            atom.SetNoImplicit(False)
            atom.SetNumExplicitHs(0)
        Chem.SanitizeMol(g)
    skeleton=Chem.MolToSmiles(g)
    assert CalcMolFormula(g)==('C'+(str(n) if n>1 else '')+'H'+str(2*n+2))
    rows.append(dict(line=r.source_line_number,cas=r.CAS,name=r.name,temp=r.boiling_point_C,smiles=smi,
        skeleton=skeleton,n=n,branched=branched,alkene=bool(bonds),terminal=end,loc=loc,stereo=stereo,constitution=constitution))
raw=pd.DataFrame(rows)
print('eligible',raw.alkene.value_counts(),raw.stereo.value_counts())
def collapse(data,key):
    return data.groupby(key,as_index=False).agg(temp=('temp','median'),low=('temp','min'),high=('temp','max'),
        cas=('cas',lambda v:'|'.join(map(str,v))),line=('line',lambda v:'|'.join(map(str,v))),name=('name','first'))
a=raw[~raw.alkene]
e=raw[raw.alkene]
alk=collapse(a,'skeleton').add_prefix('alk_')
ene=collapse(e,'smiles').merge(e.drop_duplicates('smiles')[['smiles','skeleton','n','branched','terminal','loc','stereo','constitution']])
p=ene.merge(alk,left_on='skeleton',right_on='alk_skeleton',validate='many_to_one')
p['delta']=p.temp-p.alk_temp
print('unique',len(alk),len(ene),'paired',len(p),p.skeleton.nunique(), 'duplicate widths', (p.high-p.low).max(),(p.alk_high-p.alk_low).max())
for r in p.itertuples():
    # Reverse check using an independent reconstruction from the raw connectivity.
    m=Chem.MolFromSmiles(r.smiles)
    new=Chem.RWMol()
    for atom in m.GetAtoms():
        new.AddAtom(Chem.Atom(6))
    for b in m.GetBonds():
        new.AddBond(b.GetBeginAtomIdx(),b.GetEndAtomIdx(),Chem.BondType.SINGLE)
    assert Chem.MolToSmiles(new)==r.skeleton
def stats(label,s):
    print(label,len(s), 'lower/equal/higher',sum(s<0),sum(s==0),sum(s>0),'median/range',s.median(),s.min(),s.max())
stats('total',p.delta)
stats('skeleton',p.groupby('skeleton').delta.median())
stats('known',p.loc[p.stereo!='unspecified','delta'])
for keys in [['branched','terminal'],['stereo']]:
    for k,group in p.groupby(keys):
        stats(k,group.delta)
linear=p[~p.branched]
for k,group in linear.groupby('loc'):
    stats('position '+str(k),group.delta)
ez=p.pivot_table(index='constitution',columns='stereo',values='temp',aggfunc='median')
if {'E','Z'}<=set(ez):
    stats('Z-E',(ez.Z-ez.E).dropna())
within=p.pivot_table(index='skeleton',columns='terminal',values='temp',aggfunc='median')
stats('internal-terminal',(within[False]-within[True]).dropna())
print(p.sort_values('delta').iloc[[0,1,2,-3,-2,-1]][['name','temp','alk_name','alk_temp','delta']].to_string(index=False))
print(linear[linear.n<=6][['name','temp','alk_temp','stereo','loc','delta']].to_string(index=False))
raw.to_csv(out/'eligible_local.csv',index=False)
nodes=raw[raw.skeleton.isin(p.skeleton)].drop_duplicates('smiles')
prepared=saod2_prepare_structures(nodes.reset_index(drop=True),'smiles','temp')
pairs,_=compare(prepared)
edges={tuple(sorted((r.smiles_a,r.smiles_b))) for r in pairs.itertuples()}
p['saod']= [tuple(sorted((r.smiles,r.skeleton))) in edges for r in p.itertuples()]
print('SAOD',p.saod.sum(),'of',len(p),'nodes',len(nodes))
p.sort_values(['n','skeleton','loc','constitution','stereo']).to_csv(out/'pairs_local.csv',index=False,encoding='utf-8-sig',float_format='%.5f')

