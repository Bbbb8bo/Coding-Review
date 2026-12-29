from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def rows(p):return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]
def main():
 p=argparse.ArgumentParser();p.add_argument('--g6',type=Path,required=True);p.add_argument('--author',type=Path,required=True);p.add_argument('--b3',type=Path,required=True);p.add_argument('--g4',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 gr=rows(a.g6/'MovingMNIST.jsonl'); ar=rows(a.author); br=rows(a.b3); cr=rows(a.g4)
 g={k:{x[k] for x in gr if x.get(k)} for k in ('source_sha256','protected_tail_sha256','target_sha256')}
 au={k:{x[k] for x in ar if x.get(k)} for k in ('whole','tail','future')}
 b={k:{x[k] for x in br if x.get(k)} for k in ('source_sha256','protected_tail_sha256','target_sha256')}
 c={x.get('source_sha256') for x in cr if isinstance(x.get('source_sha256'),str)}
 out={'schema':'G6-fresh-digits-hash-audit-v1','status':'ok','count':len(gr),'author_rows':len(ar),'author_files':{'moving_jsonl_sha256':sha(a.author)},'intersections':{'author_whole':len(g['source_sha256']&au['whole']),'author_tail':len(g['protected_tail_sha256']&au['tail']),'author_future':len(g['target_sha256']&au['future']),'b3_whole':len(g['source_sha256']&b['source_sha256']),'b3_tail':len(g['protected_tail_sha256']&b['protected_tail_sha256']),'b3_future':len(g['target_sha256']&b['target_sha256']),'g4_whole':len(g['source_sha256']&c)},'matched_ids':{'author_whole':sorted(g['source_sha256']&au['whole']),'author_tail':sorted(g['protected_tail_sha256']&au['tail']),'author_future':sorted(g['target_sha256']&au['future'])},'hash_scope':{'g6_jsonl_sha256':sha(a.g6/'MovingMNIST.jsonl'),'g6_npy_sha256':sha(a.g6/'MovingMNIST.npy'),'b3_split_sha256':sha(a.b3),'g4_assignments_sha256':sha(a.g4)}}
 a.output.write_text(json.dumps(out,ensure_ascii=True,indent=2,sort_keys=True)+'\n',encoding='ascii');print(json.dumps(out,sort_keys=True))
if __name__=='__main__':main()
