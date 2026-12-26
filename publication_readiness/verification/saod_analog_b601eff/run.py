from pathlib import Path
import hashlib,itertools,json,os,platform,subprocess,sys,time
import numpy as np,pandas as pd
from rdkit import Chem,DataStructs,rdBase
from rdkit.Chem import rdFingerprintGenerator
from modules.saod2_core import saod2_prepare_structures,run_saod2_analysis
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
INPUT=ROOT/'publication_readiness/benchmark_rc1/inputs'
CONFIG={'ESOL200':('ESOL.csv','smiles','measured log solubility in mols per litre','sample'), 'FreeSolv200':('FreeSolv.csv','smiles','expt','sample'), 'Lipophilicity200':('Lipophilicity.csv','smiles','exp','sample'), 'ESOL_alcohol':('ESOL.csv','smiles','measured log solubility in mols per litre','alcohol'), 'FreeSolv_alcohol':('FreeSolv.csv','smiles','expt','alcohol'), 'Alkane153':('153.xlsx','SMILES','Bp exp','all')}
SMARTS={'acid':'[CX3](=O)[OX2H1]', 'ester':'[CX3](=O)[OX2][#6]', 'amide':'[NX3][CX3](=[OX1])[#6,#1]', 'amine':'[NX3;!$(N-C=O);!$(N-S=O)]', 'alcohol':'[OX2H][CX4]', 'phenol':'[OX2H][c]', 'nitrile':'[C]#[N]', 'halogen':'[C,c][F,Cl,Br,I]', 'aromatic':'[a]'}
PATTERNS={k:Chem.MolFromSmarts(v) for k,v in SMARTS.items()};assert all(PATTERNS.values())

def load(name):
 filename,smiles,prop,kind=CONFIG[name];p=(ROOT/'файлы для проб'/filename) if kind=='all' else INPUT/filename
 d=pd.read_excel(p) if kind=='all' else pd.read_csv(p);d['source_position']=np.arange(len(d))
 if kind=='sample':
  d=d[d[smiles].notna() & np.isfinite(pd.to_numeric(d[prop],errors='coerce'))].sample(n=200,random_state=42).copy()
 elif kind=='alcohol':
  def cs(s):
   m=Chem.MolFromSmiles(str(s));return Chem.MolToSmiles(m) if m else ''
  d=d[d[smiles].map(cs).str.fullmatch(r'C{2,12}O') & np.isfinite(pd.to_numeric(d[prop],errors='coerce'))].copy()
 d=d.reset_index(drop=True);d['record_id']=[f'real_{i:04}' if kind=='all' else f'{name}_{i:05}' for i in d.source_position];d['compound_id']=d.record_id
 return d,p,smiles,prop

def cand(df):
 p=saod2_prepare_structures(df,'input_smiles','input_property'); valid=p[p.valid_structure & p.canonical_smiles.notna()].copy();gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048);items=[]
 for _,r in valid.iterrows():
  mol=Chem.MolFromSmiles(r.canonical_smiles)
  if mol is None: continue
  features=tuple(k for k,v in PATTERNS.items() if mol.HasSubstructMatch(v))
  items.append({'id':str(r.record_id),'canonical':r.canonical_smiles,'features':features,'fp':gen.GetFingerprint(mol),'prop':float(r.property_value)})
 pairs=[]
 for i,a in enumerate(items):
  for b in items[i+1:]:
   if a['canonical']==b['canonical'] or a['features']!=b['features']:continue
   sim=DataStructs.TanimotoSimilarity(a['fp'],b['fp'])
   if sim >= .5:
    x,y=sorted((a['id'],b['id']));pairs.append({'id_a':x,'id_b':y,'similarity':float(sim),'signature':'+'.join(a['features']) or 'empty','abs_delta':abs(a['prop']-b['prop'])})
 return p,items,sorted(pairs,key=lambda x:(x['id_a'],x['id_b']))

def work(name,mode):
 d,path,smiles,prop=load(name);d['input_smiles']=d[smiles];d['input_property']=d[prop]
 out=OUT/name;out.mkdir(parents=True,exist_ok=True);start=time.perf_counter()
 if mode=='candidate':
  p,items,pairs=cand(d);_,_,repeat=cand(d.sample(frac=1,random_state=137).reset_index(drop=True));
  keys=lambda x:{(a['id_a'],a['id_b'],round(a['similarity'],12)) for a in x}
  graph=keys(pairs);rev=keys(repeat);assert graph==rev, f'Permutation changed {len(graph ^ rev)} pairs'
  pd.DataFrame(pairs,columns=['id_a','id_b','similarity','signature','abs_delta']).to_csv(out/'candidate_pairs.csv',index=False,encoding='utf-8-sig')
  pd.DataFrame([{'record_id':i['id'],'canonical_smiles':i['canonical'],'signature':'+'.join(i['features']) or 'empty','property_value':i['prop']} for i in items]).to_csv(out/'candidate_items.csv',index=False,encoding='utf-8-sig')
  counts={}
  for pair in pairs:
   counts[pair['id_a']]=counts.get(pair['id_a'],0)+1;counts[pair['id_b']]=counts.get(pair['id_b'],0)+1
  sm={'valid':len(items),'unique_canonical':len(set(a['canonical'] for a in items)),'candidate_pairs':len(pairs),'one_or_more':sum(v>=1 for v in counts.values()),'two_or_more':sum(v>=2 for v in counts.values()),'signature_counts':pd.Series(['+'.join(a['features']) or 'empty' for a in items]).value_counts().to_dict(),'empty_signature_pairs':sum(a['signature']=='empty' for a in pairs),'permutation_pair_difference':len(graph^rev)}
 else:
  res=run_saod2_analysis(d,'input_smiles','input_property');membership=res.get('series_memberships',pd.DataFrame());legacy=res.get('raw_edge_table',pd.DataFrame());processed=res.get('processed',pd.DataFrame());sus=res.get('suspicion',pd.DataFrame());
  for key,tab in [('memberships',membership),('legacy_edges',legacy),('processed',processed),('suspicion',sus)]:
   if isinstance(tab,pd.DataFrame):tab.to_csv(out/(key+'.csv'),index=False,encoding='utf-8-sig')
  sm={'status':res.get('status'),'failed_stage':res.get('failure_stage'),'errors':res.get('errors',[]),'warnings':res.get('warnings',[]),'member_rows':len(membership),'member_records':int(membership.record_id.nunique()) if 'record_id' in membership else 0,'legacy_rows':len(legacy)}
 sha=hashlib.sha256(path.read_bytes()).hexdigest();sm.update({'dataset':name,'mode':mode,'input_path':str(path.relative_to(ROOT)),'input_sha256':sha,'source_positions':sorted(d.source_position.astype(int).tolist()),'revision':'b601eff','python':platform.python_version(),'rdkit':rdBase.rdkitVersion,'numpy':np.__version__,'pandas':pd.__version__,'elapsed_s':time.perf_counter()-start,'smarts':SMARTS if mode=='candidate' else None})
 (out/(mode+'_meta.json')).write_text(json.dumps(sm,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(sm,ensure_ascii=False),flush=True)

def main():
 env=os.environ.copy();env.update(PYTHONUTF8='1',PYTHONPATH=str(ROOT),OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1');env['PATH']=str(Path(sys.executable).parent)+os.pathsep+str(Path(sys.executable).parent/'Library'/'bin')+os.pathsep+env['PATH']
 print('PROTOCOL_SHA256',hashlib.sha256((OUT/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
 for name in CONFIG:
  out=OUT/name;out.mkdir(parents=True,exist_ok=True)
  for mode in ('candidate','saod'):
   with (out/(mode+'.log')).open('w',encoding='utf8') as f:
    try:result=subprocess.run([sys.executable,str(Path(__file__).resolve()),name,mode],cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=120);status={'returncode':result.returncode,'timeout':False}
    except subprocess.TimeoutExpired:status={'returncode':None,'timeout':True}
   (out/(mode+'_execution.json')).write_text(json.dumps(status),encoding='utf8');print(name,mode,status,flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:work(sys.argv[1],sys.argv[2])
 else:main()
