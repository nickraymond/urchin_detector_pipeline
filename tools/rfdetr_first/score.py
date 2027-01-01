"""Scores the finished training: picks the stage on Validate only, then scores Test once, then writes result.json (last, atomically).
Rule, written 2027-01-01 before stage 2 ended: the checkpoint with the highest Validate outline score (mAP 50-95) in rounds.jsonl wins,
averaged (EMA) or plain weights, either stage. Python: ~/nereus_ml/venvs/rfdetr/bin/python. Use: score.py choose | score.py run"""
import collections,datetime as dt,hashlib,json,os,sys
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_ENABLE_MPS_FALLBACK='1')
from pathlib import Path
B=Path(__file__).resolve().parent; C=json.loads((B/'settings.json').read_text()); N=C['classes']
def rounds(p): return [json.loads(l) for l in p.read_text().splitlines()] if p.is_file() else []
def choose():
    c=[]
    for n,d in((1,B),(2,B/'stage2')):
        for key,f in(('val/ema_segm_mAP_50_95','checkpoint_best_ema.pth'),('val/segm_mAP_50_95','checkpoint_best_regular.pth')):
            r=max(rounds(d/'rounds.jsonl'),key=lambda r:r.get(key,-1),default=None)
            if r and (d/'run'/f).is_file(): c.append(dict(stage=n,round=r['round'],weights='averaged' if 'ema' in key else 'plain',validate=r[key],checkpoint=str((d/'run'/f).relative_to(B))))
    return sorted(c,key=lambda x:-x['validate'])
def match(split,m,out):
    """Own count beside the library's score: every find of 0.05 and up, outlines matched at half overlap, best score first."""
    import numpy as np; from PIL import Image; from pycocotools.coco import COCO; from pycocotools import mask as M
    import torch
    g=COCO(str(B/'set'/split/'_annotations.coco.json')); ids=sorted(c['id'] for c in g.dataset['categories']); rows=[]; total=collections.Counter()
    for k,i in enumerate(g.getImgIds()):
        im=g.loadImgs(i)[0]; an=g.loadAnns(g.getAnnIds(i)); d=m.predict(Image.open(B/'set'/split/im['file_name']).convert('RGB'),threshold=.05)
        for a in an: total[ids.index(a['category_id'])]+=1
        for c in range(len(N)):
            t=[g.annToRLE(a) for a in an if ids.index(a['category_id'])==c]; w=[j for j in np.argsort(-d.confidence) if d.class_id[j]==c] if len(d) else []; used=set()
            iou=M.iou([M.encode(np.asfortranarray(d.mask[j].astype('uint8'))) for j in w],t,[0]*len(t)) if w and t else None
            for q,j in enumerate(w):
                best=max((z for z in range(len(t)) if z not in used and iou[q][z]>=.5),key=lambda z:iou[q][z],default=None) if t else None
                if best is not None: used.add(best)
                rows.append((c,float(d.confidence[j]),best is not None))
        if k%50==0: torch.mps.empty_cache()
        if k%500==0: print(split,k,dt.datetime.now().strftime('%H:%M'),flush=True)
    (B/out).write_text(json.dumps({'total':total,'finds':rows})); return rows,total
def at(rows,total,c,t):
    f=[r for r in rows if r[0]==c and r[1]>=t]; ok=sum(r[2] for r in f); return dict(labeled=total[c],found=ok,false=len(f)-ok)
def f1(x): return 2*x['found']/max(1,x['labeled']+x['found']+x['false'])
if __name__=='__main__':
    c=choose(); print(json.dumps(c,indent=1),flush=True)
    if sys.argv[1]!='run': sys.exit()
    if (B/'result.json').exists(): sys.exit('Test is scored already')
    import rfdetr; w=c[0]; P=B/w['checkpoint']; new=lambda: getattr(rfdetr,C['model'])(pretrain_weights=str(P),num_classes=len(N)); kw=dict(dataset_dir=str(B/'set'),output_dir=str(B/'score_out'),batch_size=2,num_workers=4,tensorboard=False)
    num=lambda d:{k:round(float(v),4) for k,v in d.items()}
    v=num(new().evaluate(split='val',**kw)); print('validate',v,flush=True); again=v.get('val/segm_mAP_50_95')
    if again is None or abs(again-w['validate'])>.01: sys.exit(f"Validate came out as {again}, not {w['validate']}: Test not scored")
    m=new(); rv,tv=match('valid',m,'finds_validate.json'); th={k:max((x/100 for x in range(5,96)),key=lambda t:f1(at(rv,tv,k,t))) for k in range(len(N))}; print('limits from Validate',th,flush=True)
    t=num(new().evaluate(split='test',**kw)); print('test',t,flush=True); rt,tt=match('test',m,'finds_test.json')
    counts={s:{N[k]:dict(limit=th[k],**at(r,n,k,th[k])) for k in range(len(N))} for s,r,n in(('validate',rv,tv),('test',rt,tt))}
    out=dict(stage=w['stage'],checkpoint=w['checkpoint'],sha256=hashlib.sha256(P.read_bytes()).hexdigest(),round=w['round'],weights=w['weights'],candidates=c,validate=v,test=t,counts_at_half_overlap=counts,note='Tiles, not whole stills: an animal on a tile edge can count twice. Unsettled animals are painted gray.',at=dt.datetime.now().isoformat(timespec='seconds'))
    (B/'result.tmp').write_text(json.dumps(out,indent=1)); os.replace(B/'result.tmp',B/'result.json'); print(json.dumps(counts,indent=1)); print('written')
