"""How well the classes separate in the full fingerprints, on approved masks: the 15 most alike approved masks of OTHER videos vote, each class weighted by its size."""
import os; os.nice(15)
import sys,json,pickle,collections
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent; sys.path.insert(0,__import__('os').path.expanduser('~/UrchinDetector/v2-main'))
from live import labels
L=labels(); rows=pickle.load(open(O.parent/'dataset_map/rows.pkl','rb')); e=np.load(O.parent/'anemone_groups/emb.npy').astype('f4'); e-=e.mean(0); e/=np.linalg.norm(e,axis=1,keepdims=True)
print(collections.Counter(L.values()))
ix=np.array([i for i,(n,k) in L.items() if k=='approved']); y=np.array([L[i][0] for i in ix]); v=np.array([rows[i]['video'] for i in ix]); C=sorted(set(y))
S=e[ix]@e[ix].T; S[v[:,None]==v[None]]=-9; top=np.argsort(-S,1)[:,:15]; n={c:(y==c).sum() for c in C}; own=[(y[top]==c).sum(1) for c in C]
plain=np.array(C)[np.argmax(own,0)]; bal=np.array(C)[np.argmax([o/n[c]**.5 for o,c in zip(own,C)],0)]
for nm,p in(('plain vote',plain),('weighted',bal)):
    print(nm); [print('  ',c,n[c],'right',round(100*(p[y==c]==c).mean()),'% ',dict(collections.Counter(p[(y==c)&(p!=c)]).most_common(3)),' of those called',c,':',round(100*(y[p==c]==c).mean()) if (p==c).any() else '-','% right') for c in C]
