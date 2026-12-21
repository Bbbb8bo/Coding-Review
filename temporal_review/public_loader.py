"""Bound local and portable train/select loader. There is no path for assessment or tests."""
from pathlib import Path
import hashlib,json
import numpy as np
BUNDLE='677be137c0f5625fc317776feceafc3258e08ce8f2032d04a9057e5ddd20f673'
SPLIT='4cd8172937fd7b92ecfcb3f380d285919b1508b2dae61f02fd9366dac993f924'
SIZE={('MovingMNIST','train'):(512,498),('MovingMNIST','select'):(65,63),
      ('KTH','train'):(3415,8),('KTH','select'):(1657,4)}
def guard(test,field):
    if not test:raise ValueError(field)
def file_hash(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def pixel_hash(a):
    return hashlib.sha256(a.astype('<f4',copy=False).tobytes()).hexdigest()
def regular(root,name,want):
    f=root/name
    guard(f.is_file() and not f.is_symlink() and f.resolve().parent==root and file_hash(f)==want,'digest '+name)
    return f
def spec(ds,role):
    guard(type(ds) is str and type(role) is str and (ds,role) in SIZE,'dataset or role')
    return ds+'-'+role
def block(root,ds,role):
    stem=spec(ds,role)
    root=Path(root).resolve(strict=True)
    meta=json.loads(regular(root,'manifest.json',BUNDLE).read_bytes())
    guard(meta['role_manifest']==SPLIT and meta['allowed']==['train','select'],'split binding')
    def loadfile(suffix):
        return regular(root,stem+suffix,meta['files'][stem+suffix])
    rows=[json.loads(l) for l in loadfile('.jsonl').read_bytes().splitlines()]
    n,u=SIZE[ds,role]
    guard(len(rows)==len({r['sample_id'] for r in rows})==n and len({r['unit'] for r in rows})==u,'coverage')
    for i,r in enumerate(rows):
        guard(r['role']==role and r['dataset']==ds and r['split']==('train' if role=='train' else 'dev') and type(r['position']) is int and r['position']==i,'row metadata')
    a=np.load(loadfile('.npy'),mmap_mode='r',allow_pickle=False)
    guard(a.shape==(n,20,1,64,64) and a.dtype==np.dtype('<f4'),'layout')
    return rows,a
def batches(rows,a,batch_size):
    guard(type(batch_size) is int and batch_size>0 and len(rows)==len(a)>0,'batch')
    for start in range(0,len(rows),batch_size):
        part=rows[start:start+batch_size]
        x=np.array(a[start:start+len(part)],dtype=np.float32,order='C',copy=True)
        guard(0<=x.min()<=x.max()<=1,'range')
        for i,(r,sample) in enumerate(zip(part,x,strict=True)):
            guard(r['position']==start+i and pixel_hash(sample)==r['source_sha256']
                  and pixel_hash(sample[8:10])==r['protected_tail_sha256'] and pixel_hash(sample[10:])==r['target_sha256'],'pixel binding')
        yield part,x
