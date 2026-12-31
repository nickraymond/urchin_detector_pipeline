"""vectors.npy and rows.json (same order) for the app work. Stays on this Mac."""
import json,sys,collections,numpy as np
from pathlib import Path
B=Path.home()/'NereusData/urchin_detector_pipeline'; sys.path.insert(0,str(B/'class_map'))
import live
O=B/'look_alike_groups'; O.mkdir(exist_ok=True); L=live.labels(); xy=np.load(B/'class_map/xy.npy'); np.save(O/'vectors.npy',np.load(B/'anemone_groups/emb.npy').astype('f4'))
rd=lambda p:[json.loads(l) for l in open(p) if l.strip()] if p.is_file() else []
g={x['n']:x['what'] for f in('state','fish/state') for x in rd(B/'anemone_groups'/f/'saved.jsonl')}; W={'5':'anemone','1':'urchin','3':'sea star','6':'fish'}
last={}
for a in rd(live.P/'phone/answers.jsonl'): last.pop((a['file'],a['mask']),None) if a.get('undo') else last.__setitem__((a['file'],a['mask']),a['answer'])
out=[]
for i,r in enumerate(live.ROWS):
    c,k=L.get(i,(None,'removed')); w=g.get(i); out.append(dict(still=r['file'],mask=int(r['mask']),sam=r['sam'],**{'class':c},state=k,removed_as=(w if w in('cant','no','merged') else last.get((r['file'],r['mask']))) if k=='removed' else None,group_answer=W.get(w,w),x=float(xy[i,0]),y=float(xy[i,1])))
json.dump(out,open(O/'rows.json','w')); print(len(out),np.load(O/'vectors.npy').shape,collections.Counter(o['state'] for o in out),collections.Counter(o['removed_as'] for o in out if o['state']=='removed'),collections.Counter(o['group_answer'] for o in out))
