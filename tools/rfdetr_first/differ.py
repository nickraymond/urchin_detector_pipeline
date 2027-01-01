"""Where the chosen model and Nick's labels differ, per still: differ.py <valid|train|test> [cpu] [n stills] -> differ_<split>.json. Reads the project only.
The model looks at the original stills (nothing painted gray), tile by tile; finds of neighboring tiles are joined. Kinds:
  same    both agree (listed last)
  class   it found the animal and calls it something else        missed  a labeled animal without a find
  extra   a find where nothing is labeled                        A find on a mask still to check, or taken off as Can't tell or Several merged, is listed
  as "open"; on a mask taken off as Not an animal, or labeled kelp, it is an extra with "was". Each item has the still, dive, mask id, box, outline, score.
Limits per class come from result.json (chosen on Validate). Python: ~/nereus_ml/venvs/rfdetr/bin/python, after pick.py made places.json (app environment)."""
import collections,hashlib,json,os,pickle,sys
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_ENABLE_MPS_FALLBACK='1')
from pathlib import Path
import numpy as np; from PIL import Image; from pycocotools import mask as M
import build
B=Path(__file__).resolve().parent; N=build.CLASSES; HIT=.3; JOIN=.6
def finds(m,img,low):
    """The model's finds on a whole still, best first, each animal once: [(class, score, rle)]."""
    h,w=img.shape[:2]; t=round(h/1.8); got=[]
    for y in build.starts(h,t):
        for x in build.starts(w,t):
            d=m.predict(Image.fromarray(img[y:y+t,x:x+t]).resize((build.SIDE,build.SIDE),Image.BOX),threshold=low)
            for i in range(len(d)):
                k=np.asarray(Image.fromarray(d.mask[i].astype('uint8')).resize((t,t),0)); ys,xs=np.nonzero(k)
                if len(xs)<30: continue
                e=t*.01; cut=(xs.min()<e and x>0) or (ys.min()<e and y>0) or (xs.max()>t-1-e and x+t<w) or (ys.max()>t-1-e and y+t<h)
                z=np.zeros((h,w),np.uint8,order='F'); z[y:y+t,x:x+t]=k[:h-y,:w-x]; got.append((int(d.class_id[i]),float(d.confidence[i]),M.encode(z),cut))
    parts=[g for g in got if g[3]]; got=[g for g in got if not g[3]]; big=[]      # a large animal reaches over several tiles: its parts become one find
    for g in sorted(parts,key=lambda g:-g[1]):
        hit=[q for q in big if q[0]==g[0] and M.iou([q[2]],[g[2]],[0])[0][0]>0 and M.area(M.merge([q[2],g[2]],intersect=True))>=.15*min(M.area(q[2]),M.area(g[2]))]
        for q in hit: big.remove(q)
        big.append((g[0],max([g[1]]+[q[1] for q in hit]),M.merge([g[2]]+[q[2] for q in hit]),True))
    got+=big; got.sort(key=lambda g:(g[3],-g[1])); keep=[]          # whole animals first, then ones cut by a tile's edge
    for g in got:
        if keep:
            r=[k[2] for k in keep]; inter=M.iou(r,[g[2]],[1])[:,0]; back=M.iou([g[2]],r,[1]*len(r))[0]   # share of the one that lies in the other
            if max(inter.max(),back.max())>=JOIN: continue
        keep.append(g)
    return sorted([k[:3] for k in keep],key=lambda k:-k[1])
def poly(p,h,w): return M.merge(M.frPyObjects([list(map(float,q)) for q in p],h,w))
def main():
    split=sys.argv[1]; cpu='cpu' in sys.argv; R=json.loads((B/'result.json').read_text()) if (B/'result.json').exists() else None
    lim=[R['counts_at_half_overlap']['validate'][n]['limit'] for n in N] if R else [.5]*4; P=B/(R['checkpoint'] if R else 'run/checkpoint_best_ema.pth')
    import rfdetr,torch; m=rfdetr.RFDETRSegLarge(pretrain_weights=str(P),num_classes=4,**({'device':'cpu'} if cpu else {}))
    L=[s for s in pickle.load(open(B/'gathered.pkl','rb')) if build.SPLIT[s['dive']]==split and any(a['name'] in N for a in s['animals'])]; L=L[:int(sys.argv[3])] if len(sys.argv)>3 else L
    PL=json.loads((B/'places.json').read_text()); out=[]; c=collections.Counter()
    for n,s in enumerate(L):
        img=np.asarray(Image.open(build.FR/s['file']).convert('RGB')); h,w=img.shape[:2]; f=finds(m,img,.1); pl=PL[s['file']]
        an=[p for p in pl if p['what'] in N]; rest=[p for p in pl if p['what'] not in N]; r=[x[2] for x in f]; base={'still':s['file'],'dive':s['dive'],'split':split,'wh':[w,h]}
        A=[poly(a['poly'],h,w) for a in an]; I=M.iou(r,A,[0]*len(A)) if r and A else np.zeros((len(r),len(A))); used=set(); ok=set()
        for i,a in sorted(((i,a) for i in range(len(r)) for a in range(len(A)) if I[i,a]>=HIT and f[i][1]>=lim[f[i][0]]),key=lambda q:-I[q]):
            if i in used or a in ok: continue
            used.add(i); ok.add(a); same=N[f[i][0]]==an[a]['what']; c['same' if same else 'class']+=1
            out.append({**base,'kind':'same' if same else 'class','mask':an[a]['mask'],'yours':an[a]['what'],'model':N[f[i][0]],'score':f[i][1],'box':an[a]['box'],'rle':r[i],'iou':round(float(I[i,a]),4)})
        for a in set(range(len(A)))-ok:
            g=[f[i][1] for i in range(len(r)) if I[i,a]>=HIT]; c['missed']+=1; b=an[a]['box']
            out.append({**base,'kind':'missed','mask':an[a]['mask'],'yours':an[a]['what'],'model':None,'score':max(g,default=0),'box':b,'size':max(b[2]-b[0],b[3]-b[1])/h})
        for i in set(range(len(r)))-used:
            if f[i][1]<lim[f[i][0]] or (len(A) and I[i].max()>=HIT): continue
            if A and M.iou([r[i]],A,[1]*len(A))[0].max()>=JOIN: c['part of a label, left out']+=1; continue
            x,y,bw,bh=map(int,M.toBbox(r[i])); b=[x,y,x+bw,y+bh]; was=None
            if rest:
                q=M.iou([[x,y,bw,bh]],[[p['box'][0],p['box'][1],p['box'][2]-p['box'][0],p['box'][3]-p['box'][1]] for p in rest],[0]*len(rest))[0]; j=int(q.argmax()); was=rest[j] if q[j]>=HIT else None
            k='open' if was and was['what'] in('to check','cant','merged') else 'extra'; c[k]+=1
            out.append({**base,'kind':k,'mask':was and was['mask'],'was':was and was['what'],'yours':None,'model':N[f[i][0]],'score':f[i][1],'box':b,'rle':r[i],'size':max(bw,bh)/h})
        if n%20==0: print(n,'of',len(L),dict(c),flush=True); (torch.mps.empty_cache() if not cpu else None)
    for o in out:
        if 'rle' in o: o['rle']={'size':o['rle']['size'],'counts':o['rle']['counts'].decode()}
    strong=lambda o:-o['score'] if o['kind']=='same' else (1-o['score'])*min(1,o['size']*8) if o['kind']=='missed' else o['score']; out.sort(key=lambda o:-strong(o))      # the clearest differences first
    (B/f'differ_{split}{"_try" if cpu else ""}.json').write_text(json.dumps({'checkpoint':str(P.relative_to(B)),'sha256':hashlib.sha256(P.read_bytes()).hexdigest(),'split':split,'classes':N,'limits':dict(zip(N,lim)),'iou_limit':HIT,'stills':len(L),'still_files':[s['file'] for s in L],'counts':c,'items':out})); print(dict(c),len(out))
if __name__=='__main__': main()
