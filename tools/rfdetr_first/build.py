"""gathered.pkl -> set/ (COCO, train / valid / test): each still cut into tiles of its height / 1.8 with a fifth of overlap, saved at SIDE px.
Split by whole dives. Unapproved, Can't tell and Several merged animals are painted gray, approved animals on top stay visible."""
import json,pickle,random,shutil,sys,collections
from pathlib import Path
import cv2,numpy as np
from concurrent.futures import ProcessPoolExecutor
B=Path(__file__).resolve().parent; FR=Path('/Volumes/Nick_R_SSD/NereusData/urchin_si_e2e/data3/projects/RF-DETR-Reef-Check/frames')
CLASSES=['urchin','anemone','fish','sea star']; SIDE=640; EMPTY=.25; SEEN=.35     # an animal less than SEEN inside a tile is painted out there
SPLIT={'South_Wreck-24-07-14':'train','Mendocino-Headlands-25-08-29':'train','Caspar-South-Restoration-25-10-16':'train','South_Wreck-25-09-16':'train',
       'FullersResto-2022-10-15':'valid','South_Wreck-22-06-22':'valid','South_Wreck-25-09-11':'valid','South_Wreck-21-7-30':'test'}
def starts(n,t):
    k=1 if n<=t else int(np.ceil((n-t)/(t*.8)-1e-6))+1
    return [0] if k==1 else [round(i*(n-t)/(k-1)) for i in range(k)]
def still(a):
    s,out=a; an=[x for x in s['animals'] if x['name'] in CLASSES]
    if not an: return []
    img=cv2.imread(str(FR/s['file'])); h,w=img.shape[:2]; assert [w,h]==list(s['wh']),s['file']
    g=np.zeros((h,w),np.uint8)
    for b in s['paint']: g[max(b[1],0):b[3],max(b[0],0):b[2]]=1
    ps=[[np.array(p,np.float32).reshape(-1,2) for p in x['poly'] if len(p)>=6] for x in an]
    for p in ps: cv2.fillPoly(g,[q.round().astype(np.int32) for q in p],0)
    img[g>0]=114; t=round(h/1.8); r=[]; rnd=random.Random(s['file'])
    for y in starts(h,t):
        for x in starts(w,t):
            k=SIDE/t; keep=[]; cut=[]
            for a_,p in zip(an,ps):
                b=a_['box']; bw,bh=b[2]-b[0],b[3]-b[1]; x0,y0,x1,y1=max(b[0],x),max(b[1],y),min(b[2],x+t),min(b[3],y+t)
                if x1<=x0 or y1<=y0: continue
                if (x1-x0)*(y1-y0)<SEEN*bw*bh or not p: cut.append((x0-x,y0-y,x1-x,y1-y)); continue
                m=np.zeros((t,t),np.uint8); cv2.fillPoly(m,[(q-[x,y]).round().astype(np.int32) for q in p],1); ys,xs=np.nonzero(m)
                if len(xs)<30: cut.append((x0-x,y0-y,x1-x,y1-y)); continue
                cs=[c.reshape(-1,2) for c in cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0] if len(c)>=3]
                if not cs: continue
                bx=[float(v*k) for v in(xs.min(),ys.min(),xs.max()+1-xs.min(),ys.max()+1-ys.min())]
                keep.append({'category_id':CLASSES.index(a_['name'])+1,'bbox':bx,'area':float(len(xs)*k*k),'segmentation':[[float(v) for v in (c*k).ravel()] for c in cs],'iscrowd':0,'m':m})
            if not keep and rnd.random()>EMPTY: continue
            c=img[y:y+t,x:x+t].copy()
            if cut:
                z=np.zeros((t,t),bool)
                for q in cut: z[q[1]:q[3],q[0]:q[2]]=1
                for q in keep: z[q['m']>0]=0
                c[z]=114
            for q in keep: del q['m']
            n=f"{s['file'][:-4]}_{x}_{y}.jpg"; cv2.imwrite(str(out/n),cv2.resize(c,(SIDE,SIDE),interpolation=cv2.INTER_AREA),[1,92]); r.append((n,keep))
    return r
if __name__=='__main__':
    O=B/(sys.argv[1] if len(sys.argv)>1 else 'set'); assert not O.exists(),f'{O} exists; give another name'
    S=pickle.load(open(B/'gathered.pkl','rb')); cv2.setNumThreads(1); rep={}
    for sp in('train','valid','test'):
        d=O/sp; d.mkdir(parents=True); L=[s for s in S if SPLIT[s['dive']]==sp]; co={'images':[],'annotations':[],'categories':[{'id':i+1,'name':n,'supercategory':'animal'} for i,n in enumerate(CLASSES)]}
        used=set()
        with ProcessPoolExecutor(5) as ex:
            for s,r in zip(L,ex.map(still,[(s,d) for s in L],chunksize=4)):
                if r: used.add(s['file'])
                for n,an in r:
                    i=len(co['images'])+1; co['images'].append({'id':i,'file_name':n,'width':SIDE,'height':SIDE})
                    for a in an: co['annotations'].append({'id':len(co['annotations'])+1,'image_id':i,**a})
        json.dump(co,open(d/'_annotations.coco.json','w')); c=collections.Counter(); st=collections.Counter()
        for s in L:
            for n in CLASSES: k=sum(a['name']==n for a in s['animals']); c[n]+=k; st[n]+=k>0
        rep[sp]={'stills':len(used),'tiles':len(co['images']),'empty tiles':len(co['images'])-len({a['image_id'] for a in co['annotations']}),'animals':dict(c),'stills per class':dict(st)}
    json.dump(rep,open(O/'report.json','w'),indent=1); print(json.dumps(rep,indent=1))
