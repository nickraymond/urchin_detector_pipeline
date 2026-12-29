"""Prototype: precision and recall by score on the reefcheck_r1 validation frames (dive video, not the golden set), to give
another model cut-offs that match the nano's.

    python cutoffs.py <nano model_int8.tflite> <other model_int8.tflite>
"""
import json
import sys

import cv2
import numpy as np

from detect import LOOKS, open_model, overlaps

R='/Volumes/Nick_R_SSD/NereusData/urchin_detector_pipeline/projects/reefcheck_r1'
d=json.load(open(R+'/datasets/v1/detector_coco.json')); an={}
for a in d['annotations']: an.setdefault(a['image_id'],[]).append(a['bbox'])
ims=[i for i in d['images'] if i['split']=='valid']
for name,path in (('nano',sys.argv[1]),('other',sys.argv[2])):
    det=open_model(path,2); rows=[]; ngt=0
    for im in ims:
        f=cv2.imread(f"{R}/frames/{im['file_name']}"); s=1280/f.shape[1]
        f=cv2.resize(f,None,fx=s,fy=s,interpolation=cv2.INTER_AREA) if s!=1 else f
        y=(f.shape[0]-720)//2; f=f[y:y+720]
        g=np.array(an.get(im['id'],[]),float).reshape(-1,4)*s; g[:,2:]+=g[:,:2]; g[:,[1,3]]-=y
        g=g[((g[:,1]+g[:,3])/2>0)&((g[:,1]+g[:,3])/2<720)]; g[:,[1,3]]=g[:,[1,3]].clip(0,720); ngt+=len(g); used=set()
        for b in sorted(det.look(f,LOOKS['trained']).tolist(),key=lambda b:-b[4]):
            io=overlaps(np.array(b),g)[0] if len(g) else np.zeros(1); o=[j for j in np.argsort(-io) if io[j]>=.5 and j not in used]
            rows.append((b[4],bool(o))); used|=set(o[:1])
    r=np.array(rows,float); print(name,len(ims),'frames',ngt,'labeled urchins')
    for t in [*np.arange(.10,.16,.01),*np.arange(.28,.42,.01)]:
        k=r[:,0]>=t; print(f"  >={t:.2f} boxes {k.sum():4d} precision {r[k,1].mean():.3f} recall {r[k,1].sum()/ngt:.3f}")
