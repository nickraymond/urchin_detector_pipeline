import pickle,numpy as np,collections
from sheet import sheet
rows=pickle.load(open(__import__('os').path.expanduser('~/NereusData/urchin_detector_pipeline/dataset_map/rows.pkl'),'rb'))
e=np.load('emb.npy').astype('f4'); e-=e.mean(0); e/=np.linalg.norm(e,axis=1,keepdims=True)
kd=np.array([r['kind'] for r in rows]); nm=np.array([r['name'] for r in rows]); ok=kd=='approved'
an=ok&(nm=='anemone'); an[6663]=False; ot=ok&(nm!='anemone')
t=lambda M,n:np.sort(M,1)[:,-n:].mean(1)
sc=t(e@e[an].T,3)-t(e@e[ot].T,3); sc[an|ot]=-9
seed=np.argsort(-sc)[:60]; sheet(list(seed),'seed.jpg',None,12,110)
np.save('seed.npy',seed)
# logistic, numpy
pos=np.r_[np.where(an)[0],seed]; neg=np.r_[np.where(ot)[0],np.random.RandomState(0).choice(np.where(kd=='suggested')[0],3000,False)]
def fit(pos,neg):
    X=np.r_[e[pos],e[neg]]*8; y=np.r_[np.ones(len(pos)),np.zeros(len(neg))]; w=np.where(y==1,.5/len(pos),.5/len(neg)); W=np.zeros(768);b=0.
    for _ in range(1500):
        p=1/(1+np.exp(-(X@W+b))); g=(p-y)*w; W-=1.*(X.T@g+1e-4*W); b-=1.*g.sum()
    return 1/(1+np.exp(-(e*8@W+b)))
p=fit(pos,neg); 
neg=neg[p[neg]<.5]; p=fit(pos,neg); np.save('p.npy',p)
for c in(.9,.8,.7,.6,.5,.4,.3): print(c,collections.Counter(f'{a}:{b}' for a,b in zip(nm[p>c],kd[p>c])))
o=np.argsort(-p); o=o[~an[o]]
for a in(200,400,600,800,1000,1300): print(a,p[o[a]])
for n,a in enumerate((200,400,600,800,1100)): sheet(list(o[a:a+60]),f'b{a}.jpg',[f"{i} {nm[i][:2]}{kd[i][0]}" for i in o[a:a+60]],15,100)
