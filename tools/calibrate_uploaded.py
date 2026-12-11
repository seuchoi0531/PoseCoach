from pathlib import Path
import io,json,pickle,zipfile,hashlib
from collections import Counter
import numpy as np
import argparse
p=argparse.ArgumentParser();p.add_argument('--inputs',required=True);args=p.parse_args()
ROOT=Path(__file__).resolve().parents[1];SRC=Path(args.inputs);OUT=ROOT/'data_reports';OUT.mkdir(exist_ok=True)
class Strings(pickle.Unpickler):
 def find_class(self,m,n):
  if m in ('numpy.core.multiarray','numpy._core.multiarray') and n=='_reconstruct':return np.core.multiarray._reconstruct
  if m=='numpy' and n in ('ndarray','dtype'):return getattr(np,n)
  raise ValueError('Unsupported metadata object')
def strings(key):
 with zipfile.ZipFile(SRC/'pose.npz') as z:b=io.BytesIO(z.read(key+'.npy'))
 ver=np.lib.format.read_magic(b);shape,_,dtype=np.lib.format._read_array_header(b,ver)
 if dtype.hasobject:a=Strings(b).load()
 else:b.seek(0);a=np.load(b,allow_pickle=False)
 if a.ndim!=1 or any(not isinstance(s,str) for s in a):raise ValueError('Invalid string metadata')
 return a.astype(str)
ids=strings('video_ids');names=strings('label_names').tolist()
assert names==(SRC/'classes.txt').read_text().splitlines()
with np.load(SRC/'pose.npz',allow_pickle=False) as d:labels=d['labels']
pairs=dict(zip(ids,[names[i] for i in labels]));rows=[];matched=set()
def angle(p,i,j,k):
 u=p[:,i]-p[:,j];v=p[:,k]-p[:,j];den=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1)
 return np.degrees(np.arccos(np.clip(np.sum(u*v,axis=1)/np.maximum(den,1e-8),-1,1)))
with zipfile.ZipFile(SRC/'cache.zip') as z:
 files=[f for f in z.namelist() if f.endswith('.npz')]
 for fi,f in enumerate(files):
  vid=Path(f).stem;lab=pairs.get(vid)
  if not lab:continue
  matched.add(vid)
  if lab not in ('squat','plank'):continue
  with np.load(io.BytesIO(z.read(f)),allow_pickle=False) as d:a=d['landmarks'].astype(float);w=int(d['width']);h=int(d['height']);fps=float(d['fps'])
  p=a[:,:,:2]*[w,h];n=len(a);q=np.arange(n)
  sc=np.maximum((np.linalg.norm(p[:,11]-p[:,23],axis=1)+np.linalg.norm(p[:,12]-p[:,24],axis=1))/2,1e-6)
  side=(np.linalg.norm(p[:,11]-p[:,12],axis=1)/sc<.45)&(np.linalg.norm(p[:,23]-p[:,24],axis=1)/sc<.4)
  valid=np.isfinite(a).all(axis=(1,2))&(np.min(a[:,[11,12,23,24],3],axis=1)>=.55)&(sc>=h*.07)&side
  l=np.min(a[:,[11,13,15,23,25,27],3],axis=1);r=np.min(a[:,[12,14,16,24,26,28],3],axis=1)
  chosen=(r>l).astype(int)
  sh=p[q,11+chosen];hip=p[q,23+chosen];ank=p[q,27+chosen]
  if lab=='squat':selected=a[:,[11,12,23,24,25,26,27,28]]
  else:selected=a[q[:,None],np.array([11,13,15,23,25,27])[None,:]+chosen[:,None]]
  valid&=(np.min(selected[:,:,3],axis=1)>=.55)&np.all((selected[:,:,:2]>=.01)&(selected[:,:,:2]<=.99),axis=(1,2))
  vals={}
  if lab=='squat':
   kl=angle(p,23,25,27);kr=angle(p,24,26,28);knee=np.where(chosen==0,kl,kr)
   valid&=(abs(kl-kr)<35)&(abs(p[:,27,1]-p[:,28,1])/sc<.25)
   trunk=np.degrees(np.arccos(np.clip((hip[:,1]-sh[:,1])/np.maximum(np.linalg.norm(sh-hip,axis=1),1e-6),-1,1)))
   use=valid&(knee<150)
   if use.sum()>=15:vals={'trunk_lean':float(np.percentile(trunk[use],95))}
  else:
   span=ank[:,0]-sh[:,0];valid&=(abs(span)>sc*.8)&(abs(ank[:,1]-sh[:,1])<abs(span)*.65)
   edge=np.diff(np.r_[False,valid,False].astype(int));use=np.zeros(n,bool)
   for lo,hi in zip(np.flatnonzero(edge==1),np.flatnonzero(edge==-1)):
    if hi-lo>=fps:use[lo:hi]=True
   off=(hip[:,1]-sh[:,1]-(hip[:,0]-sh[:,0])*(ank[:,1]-sh[:,1])/np.where(abs(span)>1e-6,span,1))/sc
   support=np.minimum(abs(p[q,13+chosen,0]-sh[:,0]),abs(p[q,15+chosen,0]-sh[:,0]))/sc
   if use.any():vals=dict(hip_sag=float(np.percentile(off[use],95)),hip_high=float(-np.percentile(off[use],5)),support_offset=float(np.percentile(support[use],95)))
  rows.append(dict(video_id=vid,label=lab,split='validation' if int(hashlib.sha256(vid.encode()).hexdigest()[:8],16)%5==0 else 'calibration',values=vals))
  if fi%1000==0:print('processed',fi,flush=True)
summary=dict(windows=len(labels),training_videos=len(pairs),cache_files=len(files),matched_cache=len(matched),missing_cache=sorted(set(pairs)-matched),labels=names,window_counts=dict(zip(names,np.bincount(labels).tolist())))
learned=[];sq=json.loads((ROOT/'mapping_engine/configs/squat.json').read_text());au=json.loads((ROOT/'mapping_engine/configs/auto_feedback.json').read_text())
for lab,features in [('squat',['trunk_lean']),('plank',['hip_sag','hip_high','support_offset'])]:
 train=[r for r in rows if r['label']==lab and r['split']=='calibration' and r['values']];val=[r for r in rows if r['label']==lab and r['split']=='validation' and r['values']]
 for key in features:
  limit=round(max(.05,float(np.percentile([r['values'][key] for r in train],95)+(5 if lab=='squat' else .05))),3)
  source='TRAINING_REFERENCE_ASSUMED_CORRECT' if lab=='squat' else 'TRAINING_REFERENCE_PROVISIONAL_SMALL_SAMPLE'
  learned.append(dict(exercise=lab,feature=key,value=limit,source=source,train_ids=[r['video_id'] for r in train],validation_ids=[r['video_id'] for r in val],validation_summaries_above_limit=sum(r['values'][key]>limit for r in val)))
  if lab=='squat':
   for rule in sq['rules']:
    if rule['feature']==key:rule.update(value=limit,threshold_source=source)
    else:rule['threshold_source']='CONFIGURED_EXPERIMENTAL_RULES_NOT_TRAINING_DATA'
  elif key=='hip_sag':
   # Preserve the configured plank quality limits. Historical hip-high and
   # wrist/elbow distance statistics remain in the analysis report only.
   au['plank'][key]=limit;au.setdefault('rule_sources',{})['PLANK_HIP_SAG']=source
sq['threshold_source']='MIXED_TRAINING_REFERENCE_AND_CONFIGURED_RULES'
for code in ['PRESS_PARTIAL','PRESS_ASYMMETRY','PRESS_ELBOW_ASYMMETRY','PRESS_LATERAL']:au.setdefault('rule_sources',{})[code]='CONFIGURED_EXPERIMENTAL_RULES_NOT_TRAINING_DATA'
au['source']='MIXED_TRAINING_REFERENCE_AND_CONFIGURED_RULES'
(ROOT/'mapping_engine/configs/squat.json').write_text(json.dumps(sq,ensure_ascii=False,indent=2));(ROOT/'mapping_engine/configs/auto_feedback.json').write_text(json.dumps(au,ensure_ascii=False,indent=2))
(ROOT/'class_map.json').write_text(json.dumps(dict(labels=names,verified=True,provenance='User-supplied training pose.npz label_names matches classes.txt; previous 180-window training-data checkpoint sanity check agreed. Not independent test accuracy.'),indent=2))
(ROOT/'classes.txt').write_text('\n'.join(names)+'\n')
(OUT/'training_analysis.json').write_text(json.dumps(dict(summary=summary,learned_rules=learned,method='Per-video 95th percentile then calibration-video 95th percentile + margin. Split by SHA256(video_id) modulo 5. User assumes training action examples correct.',notes=['Not clinical targets or independent classifier evaluation.','Plank small-sample provisional calibration.','Depth and frontal press retain configured rules: previous complete-cycle inspection yielded only 1 squat cycle and 3 visible frontal peaks.','Heuristic view/visibility filters can reject otherwise usable videos.']),ensure_ascii=False,indent=2))
(OUT/'video_measurements.json').write_text(json.dumps(rows,indent=2))
for r in learned:print(r['exercise'],r['feature'],r['value'],len(r['train_ids']),len(r['validation_ids']),r['validation_summaries_above_limit'],flush=True)
