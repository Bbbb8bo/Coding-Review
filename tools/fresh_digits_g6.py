from __future__ import annotations
import argparse,csv,hashlib,json,sys
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
HERE=Path(__file__).resolve(); REPO=HERE.parents[1]; ROOT=REPO.parent
sys.path.insert(0,str(REPO))
from temporal_review import moving_mnist as mm
from temporal_review.speed_pairs import identity_pool,draw
POOL=ROOT/'reports/public-prep/moving_mnist/audit-v1/source_pool.csv'
HISTORY=ROOT/'data/derived/moving_mnist/candidate-512-128-v1/data/derived/split.jsonl'
G4=ROOT/'management/acceptance/G4/roster01/assignments.jsonl'
DEFAULT=ROOT/'management/acceptance/G6/digits'
POOL_SHA='dc17b6e6425712735b6a25ca1eb756403a5bd98309692ee451d51ddef5566c33'
HISTORY_SHA='9dd692552f7aef3b265092cafdf1b6825e076dd53913cbd1e69f714bb23dac4b'
G4_SHA='ccc82794d5908a8d1ac1fff3ad0deb926535d25cfefc22e673f926633aee9f4c'
N=256; START=36992; PROTOCOL='G6-fresh-digits-roster-v1'
def h(b):return hashlib.sha256(b).hexdigest()
def fh(p):
 d=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):d.update(b)
 return d.hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=True,allow_nan=False,sort_keys=True,separators=(',',':')).encode()
def need(c,m):
 if not c:raise ValueError(m)
def readlines(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def exclusions():
 src=set();idx=set();pairs=set();tracks=set();frames=set(); labels=set(); hist=readlines(HISTORY)
 for r in hist:
  p=r.get('parameters',{}); refs=p.get('source_images',[]); ds=[]
  for z in refs:
   ds.append(str(z['digest_sha256'])); src.add(ds[-1]); idx.add(int(z['canonical_index']))
  if len(ds)==2:pairs.add(tuple(sorted(ds)))
  if 'trajectory_key' in p:tracks.add(h(canon(p['trajectory_key'])))
  if 'digit_combo_key' in p:labels.add(tuple(map(int,p['digit_combo_key'])))
  if isinstance(r.get('source_sha256'),str):frames.add(r['source_sha256'])
 gr=readlines(G4)
 for r in gr:
  ds=[str(x) for x in r.get('source_sha256',[])]; src.update(ds);idx.update(map(int,r.get('source_indices',[])))
  if len(ds)==2:pairs.add(tuple(sorted(ds)))
  for k in ('tracks','motion_q_v'):
   if k in r:tracks.add(h(canon(r[k])))
 for a in (0,1024,2048):idx.update(range(a,a+256))
 return {'hist_rows':len(hist),'g4_rows':len(gr),'src':src,'idx':idx,'pairs':pairs,'tracks':tracks,'frames':frames,'labels':labels}
def freeze(a):
 for p,x in ((POOL,POOL_SHA),(HISTORY,HISTORY_SHA),(G4,G4_SHA)):
  need(p.is_file(),f'missing {p}');need(fh(p)==x,f'hash {p.name}')
 out=Path(a.output).resolve();need(not out.exists(),'output exists');out.mkdir(parents=True)
 pool=identity_pool(csv.DictReader(POOL.read_text(encoding='utf-8-sig').splitlines()),60000); ex=exclusions(); rows=[]; dec=Counter(); seen_src=set(ex['src']);seen_pairs=set(ex['pairs']);seen_tracks=set(ex['tracks']);cand=START; tried=0
 while len(rows)<N and cand<START+200000:
  tried+=1; s=draw(pool,'dev',cand); cand+=1; ds=tuple(str(x.digest) for x in s.sources);ii=tuple(int(x.canonical_index) for x in s.sources); pair=tuple(sorted(ds)); th=h(canon(s.tracks)); why=None
  if any(x in seen_src for x in ds):why='source_digest'
  elif any(x in ex['idx'] for x in ii):why='source_index'
  elif pair in seen_pairs:why='source_pair'
  elif th in seen_tracks:why='trajectory'
  elif len(set(ds))<2:why='within_scene_source_duplicate'
  if why:dec[why]+=1;continue
  j=len(rows); g=f'g6-dev-v{j:06d}'; labs=[int(x.label) for x in s.sources]
  rows.append({'dataset':'moving_mnist_local_protocol','split':'dev','group_id':g,'sample_id':g+'-s1','unit':g,'origin':9,'frame_ids':list(range(10)),'target_ids':list(range(10,20)),'generator_version':'B3-v1','sample_index':int(s.index),'source_indices':list(ii),'source_image_sha256':list(ds),'digit_labels':labs,'digit_pair_key':sorted(labs),'trajectory_key':[list(map(list,t)) for t in s.tracks],'source_identity_sha256':h(canon({'source':sorted(ds),'tracks':s.tracks})),'source_sha256':None,'render_status':'pending_render'})
  seen_src.update(ds);seen_pairs.add(pair);seen_tracks.add(th)
 need(len(rows)==N,f'selected {len(rows)} rows')
 (out/'roster-freeze.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=True,sort_keys=True,separators=(',',':'))+'\n' for r in rows),encoding='ascii')
 summ={'schema':PROTOCOL,'status':'ok','rendered':False,'count':N,'candidate_start':START,'candidate_stop_exclusive':cand,'candidate_attempts':tried,'pool_sha256':POOL_SHA,'history_sha256':HISTORY_SHA,'g4_assignments_sha256':G4_SHA,'raw_mnist_pixels_read':False,'new_frames_rendered':False,'predicted':False,'source_sha256_pending':True,'pair_scope':'unique source-image digest pair; label combinations may repeat within dev partition','exclusion':{'historical_rows':ex['hist_rows'],'g4_rows':ex['g4_rows'],'historical_source_digest_count':len(ex['src']),'historical_source_index_count':len(ex['idx']),'historical_source_pair_count':len(ex['pairs']),'historical_trajectory_count':len(ex['tracks']),'historical_frame_hash_count':len(ex['frames']),'boundary_source_ranges':[[a,a+255] for a in (0,1024,2048)]},'decisions':dict(dec)}
 (out/'audit.json').write_text(json.dumps(summ,ensure_ascii=True,sort_keys=True,indent=2)+'\n',encoding='ascii');(out/'render-required.txt').write_text('Freeze metadata only. Run --mode render --raw-root after review.\n',encoding='ascii');print(json.dumps({'status':'ok','mode':'freeze','count':N,'output':str(out),'candidate_stop':cand},sort_keys=True))
def render(a):
 out=Path(a.output).resolve();rp=out/'roster-freeze.jsonl';need(rp.is_file(),'missing roster-freeze.jsonl');need(a.raw_root is not None,'--raw-root required');pools=mm.load_source_pools(a.raw_root);rows=readlines(rp); clips=[];final=[]
 for r in rows:
  s=mm.generate_sample(pools,'dev',int(r['sample_index']));refs=[str(x['digest_sha256']) for x in s.parameters['source_images']];need(tuple(sorted(refs))==tuple(sorted(r['source_image_sha256'])),f'source mismatch {r["sample_id"]}');fr=np.asarray(s.frames,dtype=np.float32).reshape(20,1,64,64);clips.append(fr);ph=s.pixel_hashes();z=dict(r);z.update(source_sha256=ph.source_sha256,protected_tail_sha256=ph.protected_tail_sha256,target_sha256=ph.target_sha256,render_status='rendered');final.append(z)
 arr=np.stack(clips).astype(np.float32,copy=False);need(arr.shape==(N,20,1,64,64),'npy shape');np.save(out/'MovingMNIST.npy',arr,allow_pickle=False);(out/'MovingMNIST.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=True,sort_keys=True,separators=(',',':'))+'\n' for r in final),encoding='ascii');meta={'schema':PROTOCOL,'status':'ok','rendered':True,'shape':list(arr.shape),'dtype':str(arr.dtype),'npy_sha256':fh(out/'MovingMNIST.npy'),'jsonl_sha256':fh(out/'MovingMNIST.jsonl'),'raw_root':str(Path(a.raw_root).resolve()),'predicted':False};(out/'render-manifest.json').write_text(json.dumps(meta,ensure_ascii=True,sort_keys=True,indent=2)+'\n',encoding='ascii');print(json.dumps({'status':'ok','mode':'render','shape':list(arr.shape),'output':str(out)},sort_keys=True))
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('freeze','render'),default='freeze');p.add_argument('--output',type=Path,default=DEFAULT);p.add_argument('--raw-root',type=Path);a=p.parse_args();freeze(a) if a.mode=='freeze' else render(a)
if __name__=='__main__':main()
