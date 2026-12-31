import pickle,sys,os
from concurrent.futures import ProcessPoolExecutor
from PIL import Image
import collections
rows=pickle.load(open(__import__('os').path.expanduser('~/NereusData/urchin_detector_pipeline/dataset_map/rows.pkl'),'rb'))
F=__import__('os').environ['URCHIN_PROJECT']+'/frames/'
by=collections.defaultdict(list)
for i,r in enumerate(rows): by[r['file']].append((i,r['box']))
def one(a):
    f,l=a; im=Image.open(F+f).convert('RGB'); n=0
    for i,b in l:
        s=max(b[2]-b[0],b[3]-b[1],40)*1.5/2; cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        im.crop([round(cx-s),round(cy-s),round(cx+s),round(cy+s)]).resize((224,224),Image.LANCZOS).save(f'crops/{i}.jpg',quality=90); n+=1
    return n
if __name__=='__main__':
    os.nice(10)
    with ProcessPoolExecutor(4) as ex: print(sum(ex.map(one,by.items(),chunksize=8)))
