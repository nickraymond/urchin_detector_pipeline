"""Read RF-DETR-Reef-Check (read only) into gathered.pkl: per still the approved animals (class, box, outline) and the places to paint out:
masks nobody approved (To check, suggested), and the ones answered Can't tell or Several merged."""
import sys,sqlite3,json,re,pickle,collections
from pathlib import Path
V=str(Path.home()/'UrchinDetector/v2-main'); sys.path.insert(0,V)
from app.annotate import spotcheck
from app.sam import classes,results
from app.export.writers import polygons
P=Path('/Volumes/Nick_R_SSD/NereusData/urchin_si_e2e/data3/projects/RF-DETR-Reef-Check'); OUT=Path(__file__).resolve().parent
dive=lambda f:(lambda m:m.group(0) if m else f)(re.match(r'.*?\d{2,4}-\d{1,2}-\d{1,2}',f))
def main():
    c=sqlite3.connect((P/'state.sqlite').as_uri()+'?mode=ro',uri=True,timeout=20); c.row_factory=sqlite3.Row; c.execute('BEGIN')
    files=sorted(p.name for p in (P/'frames').iterdir() if p.suffix=='.jpg' and p.name[0]!='.')
    got,_=spotcheck.masks(P,c,files,classes.read(P)['data']['classes']); last={}
    for l in (P/'phone/answers.jsonl').read_text().splitlines():
        if l.strip():
            x=json.loads(l)
            if 'mask' in x and 'answer' in x: last[x['file'],x['mask']]=x['answer']
    dele={(r['frame'],r['mask_id']) for r in c.execute('select frame,mask_id from mask_review where deleted=1')}
    by=collections.defaultdict(dict)
    for m in got: by[m['file']][m['mask']]=m
    out=[]; n=collections.Counter()
    for f in files:
        raw=results.read(P,f)
        if raw is None: continue
        ms={m['mask_id']:m for u in raw['units'].values() for m in u['masks']}
        s={'file':f,'dive':dive(f),'animals':[],'paint':[]}
        for i,m in ms.items():
            k=by[f].get(i); b=[int(v) for v in m['box']] if m.get('box') else None
            if k and k['kind']=='approved':
                if not b or 'rle' not in m: n['approved, no outline']+=1; (s['paint'].append(b) if b else None); continue
                s['wh']=m['rle']['size'][::-1]; s['animals'].append({'name':k['name'],'box':b,'poly':polygons(results.decode_box(m['rle'],b),b[0],b[1])})
            elif k: s['paint'].append(b); n[k['kind']+' painted']+=1
            elif (f,i) in dele and last.get((f,i)) in('cant','merged'): s['paint'].append(b); n[last[f,i]+' painted']+=1
            if 'rle' in m: s['wh']=m['rle']['size'][::-1]
        if s['animals']: out.append(s)
    pickle.dump(out,open(OUT/'gathered.pkl','wb')); print(len(out),'stills with approved animals',dict(n)); return out
if __name__=='__main__':
    import numpy as np
    o=main(); t=collections.defaultdict(list)
    for s in o:
        for a in s['animals']: t[s['dive'],tuple(s['wh']),a['name']].append(max(a['box'][2]-a['box'][0],a['box'][3]-a['box'][1]))
    for k,v in sorted(t.items()): print(k,len(v),'px p10/50/90',np.percentile(v,[10,50,90]).astype(int))
