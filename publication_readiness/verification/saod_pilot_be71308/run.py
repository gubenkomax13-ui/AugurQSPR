from pathlib import Path
import os,sys,subprocess,hashlib,json,platform,time
import pandas as pd,numpy as np,rdkit
from modules.saod2_core import run_saod2_analysis
from modules.saod_analogs import compare,ORDER_CHANGE
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).resolve().parent
SOURCE=ROOT/'publication_readiness/benchmark_rc1/inputs/ESOL.csv'; POS=[983,540,520,460,152,25,435,613,1062,924]
def struct(smiles=None):
 ids=['butane','1butene','E2butene','Z2butene','propane','propene','bad','missing','other_butane','other_butene']
 s=smiles or ['CCCC','C=CCC','C/C=C/C','C/C=C\\C','CCC','C=CC','not_smiles','CCO','CCCC','C=CCC']
 return pd.DataFrame({'record_id':ids,'compound_id':ids,'s':s,'y':[1,2,3,4,5,6,7,np.nan,1,2],'source':['a']*8+['b','c']})
def analyse(d):
 r=run_saod2_analysis(d,'s','y');print('status',r['status'],'errors',r['errors'],'warnings',r['warnings'],flush=True);assert r['status'] in ('success','success_no_series') and not r['errors'];q,_=compare(r['processed']);return r,q[q.change.eq(ORDER_CHANGE)] if not q.empty else q
def field(q):return {(x.ids_a,x.ids_b):(x.position,x.geometry,round(x.delta,8)) for x in q.itertuples()}
def job():
 print('revision be71308','python',platform.python_version(),'rdkit',rdkit.__version__,'pandas',pd.__version__,'source_sha256',hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'protocol_sha256',hashlib.sha256((OUT/'PROTOCOL.md').read_bytes()).hexdigest(),flush=True)
 expected={('butane','1butene'):(1,'-',1),('butane','E2butene'):(2,'E',2),('butane','Z2butene'):(2,'Z',3),('propane','propene'):(1,'-',1)}
 r,q=analyse(struct());base=field(q);print('STRUCTURAL expected',expected,'actual',base,'missing',len(expected.keys()-base.keys()),'extra',len(base.keys()-expected.keys()),flush=True)
 assert base==expected
 cases=[('permutation',struct().sample(frac=1,random_state=137).reset_index(drop=True)),('equivalent_smiles',struct(['C(C)CC','CCC=C','C(\\C)=C/C','C(/C)=C/C','C(C)C','CC=C','not_smiles','OCC','CCCC','C=CCC'])),('affine',struct().assign(y=lambda x:2*x.y+10))]
 for label,d in cases:
  rr,qq=analyse(d);observed=field(qq);wanted={k:(v[0],v[1],2*v[2] if label=='affine' else v[2]) for k,v in base.items()};before=r['suspicion'].set_index('record_id').final_status_code.sort_index();after=rr['suspicion'].set_index('record_id').final_status_code.sort_index();print('INVARIANT',label,'pairs',observed==wanted,'status',before.equals(after),'differences',set(wanted.items())^set(observed.items()),flush=True)
 df=pd.read_csv(SOURCE).iloc[POS].copy();df['record_id']=['ESOL_%05d'%i for i in POS];df['compound_id']=df.record_id;prop='measured log solubility in mols per litre';offset=2*(df[prop].quantile(.75)-df[prop].quantile(.25));expect=set(df.record_id);base_r=run_saod2_analysis(df,'smiles',prop);s=base_r['suspicion'].set_index('record_id').final_status_code;print('BASE status',base_r['status'],'errors',base_r['errors'],'warnings',base_r['warnings'],'statuses',s.value_counts().to_dict(),'offset',offset,'missing_ids',sorted(expect-set(s.index)),flush=True);assert not base_r['errors'] and set(s.index)==expect
 alerts={'REVIEW_REQUIRED','STRUCTURAL_MISMATCH','PRIORITY_REVIEW'}
 for label,idx in [('zero',None),('error_25',25),('error_152',152)]:
  work=df.copy();
  if idx is not None:work.loc[idx,prop]+=offset
  z=run_saod2_analysis(work,'smiles',prop);ss=z['suspicion'].set_index('record_id').final_status_code;changed=pd.concat([s.rename('before'),ss.rename('after')],axis=1);changed=changed[changed.before!=changed.after];record='ESOL_%05d'%idx if idx is not None else None;print('INJECTION',label,'status',z['status'],'errors',z['errors'],'warnings',z['warnings'],'id',record,'before',s.get(record),'after',ss.get(record),'alert',ss.get(record) in alerts,'missing',sorted(expect-set(ss.index)),'changed',changed.to_dict('index'),flush=True)
 print('PILOT_COMPLETE',flush=True)
if __name__=='__main__':
 if len(sys.argv)>1:job()
 else:
  with (OUT/'worker.log').open('w',encoding='utf8') as log:
   try:r=subprocess.run([sys.executable,__file__,'worker'],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,timeout=120);print('exit_code',r.returncode,flush=True);sys.exit(r.returncode)
   except subprocess.TimeoutExpired:print('TIMEOUT',flush=True);sys.exit(124)
