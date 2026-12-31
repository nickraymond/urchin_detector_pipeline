import json,pickle,collections,sys
from PIL import Image,ImageDraw
# sheet of given row indices
def sheet(ix,out,labels=None,cols=10,s=150):
    W=Image.new('RGB',(cols*s,((len(ix)-1)//cols+1)*s))
    d=ImageDraw.Draw(W)
    for n,i in enumerate(ix):
        W.paste(Image.open(f'crops/{i}.jpg').resize((s,s)),(n%cols*s,n//cols*s)); d.text((n%cols*s+3,n//cols*s+3),str(labels[n] if labels else i),fill='yellow')
    W.save(out,quality=88)
if __name__=='__main__':
    rows=pickle.load(open(__import__('os').path.expanduser('~/NereusData/urchin_detector_pipeline/dataset_map/rows.pkl'),'rb'))
    a=[i for i,r in enumerate(rows) if r['name']=='anemone' and r['kind']=='approved']
    import os; a=[i for i in a if os.path.exists(f'crops/{i}.jpg')]; print(len(a)); sheet(a,'an_ok.jpg',[f"{i} {rows[i]['sam'][:4]}" for i in a],8,190)
