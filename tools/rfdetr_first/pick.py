"""Every mask of the stills in gathered.pkl with its id and what Nick made of it -> places.json (app environment, reads the project only):
what = a class name, or "to check", "cant", "merged", "no" (Not an animal)."""
import json,pickle,sqlite3
import gather as g
c=sqlite3.connect((g.P/'state.sqlite').as_uri()+'?mode=ro',uri=True,timeout=20); c.row_factory=sqlite3.Row; c.execute('BEGIN')
S=pickle.load(open(g.OUT/'gathered.pkl','rb')); files=sorted(p.name for p in (g.P/'frames').iterdir() if p.suffix=='.jpg' and p.name[0]!='.')
got,_=g.spotcheck.masks(g.P,c,files,g.classes.read(g.P)['data']['classes']); k={(m['file'],m['mask']):m for m in got}; last={}
for l in (g.P/'phone/answers.jsonl').read_text().splitlines():
    if l.strip():
        x=json.loads(l)
        if 'mask' in x and 'answer' in x: last[x['file'],x['mask']]=x['answer']
dele={(r['frame'],r['mask_id']) for r in c.execute('select frame,mask_id from mask_review where deleted=1')}; out={}; n=g.collections.Counter()
for s in S:
    f=s['file']; r=out[f]=[]
    for u in (g.results.read(g.P,f) or {'units':{}})['units'].values():
        for m in u['masks']:
            q=(f,m['mask_id']); b=[int(v) for v in m['box']] if m.get('box') else None; x=k.get(q)
            if not b: continue
            if x and x['kind']=='approved': w=x['name'] if 'rle' in m else 'to check'
            elif x: w='to check'
            elif q in dele: w=last.get(q) if last.get(q) in('cant','merged') else 'no'
            else: continue
            d={'mask':q[1],'what':w,'box':b}
            if x and x['kind']=='approved' and 'rle' in m: d['poly']=g.polygons(g.results.decode_box(m['rle'],b),b[0],b[1])
            r.append(d); n[w]+=1
json.dump(out,open(g.OUT/'places.json','w')); print(len(out),dict(n))
