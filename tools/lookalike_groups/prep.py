"""Groups of look-alikes, likely anemones first (Nick, 2026-12-31: "group similar looking things together into smaller groups for me to review").
Part 1: "suggested" masks (the urchin spot check would approve them unseen). Part 2: masks waiting for review. Read only on the project."""
import json,os,pickle,sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
sys.path.insert(0,__import__('os').path.expanduser('~/UrchinDetector/v2-main'))
from look import jpg
P=Path(__import__('os').environ['URCHIN_PROJECT']); O=Path(__file__).resolve().parent; MOST=20
def pic(a):
    n,f,m=a; p=O/f'c/{n}.jpg'
    if not p.is_file(): t=O/f'c/{n}.tmp'; t.write_bytes(jpg(P,f,m,260,.7)); t.rename(p)
if __name__=='__main__':
    rows=pickle.load(open(O.parent/'dataset_map/rows.pkl','rb')); p=np.load(O/'p.npy'); e=np.load(O/'emb.npy').astype('f4'); e-=e.mean(0); e/=np.linalg.norm(e,axis=1,keepdims=True)
    kd=np.array([r['kind'] for r in rows]); rng=np.random.RandomState(1)
    def split(ix):
        if len(ix)<=MOST: return [ix]
        X=e[ix]; best=None
        for _ in range(6):                      # 2-means, balanced enough: cut at the middle of the axis between the centers
            a,b=X[rng.choice(len(ix),2,False)]
            for _ in range(15):
                s=X@a-X@b; g=s>0
                if g.all() or not g.any(): break
                a,b=X[g].mean(0),X[~g].mean(0); a/=np.linalg.norm(a); b/=np.linalg.norm(b)
            c=np.maximum(X@a,X@b).sum()
            if best is None or c>best[0]: best=(c,s)
        o=np.argsort(best[1]); n=len(ix); k=int((best[1]<=0).sum()); k=min(max(k,n//4),n-n//4)
        return split(ix[o[:k]])+split(ix[o[k:]])
    G=[]
    for part,ix in((1,np.where((kd=='suggested')&(p>.2))[0]),(2,np.where((kd=='to_check')&(p>.5))[0])):
        g=split(ix); g.sort(key=lambda x:-p[x].mean()); print('part',part,len(ix),'masks',len(g),'groups',sorted(map(len,g)))
        G+=[dict(part=part,masks=[dict(n=int(n),file=rows[n]['file'],mask=int(rows[n]['mask']),was=rows[n]['name'],kind=str(kd[n])) for n in x[np.argsort(-p[x])]]) for x in g]
    json.dump(G,open(O/'groups.json','w')); print(len(G),'groups',flush=True)
    os.nice(5)
    with ProcessPoolExecutor(5) as ex: list(ex.map(pic,[(m['n'],m['file'],m['mask']) for g in G for m in g['masks']],chunksize=8))
    print('PICTURES DONE',flush=True)
