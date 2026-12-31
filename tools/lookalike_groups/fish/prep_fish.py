import sys,json,pickle,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
O=Path(__file__).resolve().parent; sys.path.insert(0,str(O.parent)); from look import jpg
P=Path(__import__('os').environ['URCHIN_PROJECT'])
def pic(a):
    n,f,m=a; p=O/f'c/{n}.jpg'
    if not p.is_file(): p.write_bytes(jpg(P,f,m,260,.7))
if __name__=='__main__':
    (O/'c').mkdir(exist_ok=True); rows=pickle.load(open(O.parents[1]/'dataset_map/rows.pkl','rb')); e=np.load(O.parent/'emb.npy').astype('f4'); e-=e.mean(0); e/=np.linalg.norm(e,axis=1,keepdims=True); G=[]
    def split(ix):
        if len(ix)<=16: return [ix]
        X=e[ix]; u=np.linalg.svd(X-X.mean(0),full_matrices=False)[2][0]; o=np.argsort(X@u); k=len(ix)//2; return split(ix[o[:k]])+split(ix[o[k:]])
    for part,d in((1,'24-07-14-1347'),(2,'25-09-11')):
        ix=np.array([i for i,r in enumerate(rows) if d in r['file'] and r['name']=='fish' and r['kind']=='to_check']); g=split(ix); print(d,len(ix),len(g))
        G+=[dict(part=part,masks=[dict(n=int(n),file=rows[n]['file'],mask=int(rows[n]['mask']),was='fish',kind='to_check') for n in x]) for x in g]
    json.dump(G,open(O/'groups.json','w'))
    with ProcessPoolExecutor(4) as ex: list(ex.map(pic,[(m['n'],m['file'],m['mask']) for g in G for m in g['masks']]))
