import torch,numpy as np,os,time
from PIL import Image
from transformers import AutoImageProcessor,AutoModel
n=len(os.listdir('crops')); m=AutoModel.from_pretrained('facebook/dinov2-base',use_safetensors=True,local_files_only=True).eval().to('mps')
mu=torch.tensor([.485,.456,.406],device='mps')[:,None,None]; sd=torch.tensor([.229,.224,.225],device='mps')[:,None,None]
o=[];t=time.time()
with torch.no_grad():
    for k in range(0,n,64):
        x=torch.from_numpy(np.stack([np.asarray(Image.open(f'crops/{i}.jpg')) for i in range(k,min(n,k+64))])).permute(0,3,1,2).to('mps').float()/255
        o.append(m(pixel_values=(x-mu)/sd).last_hidden_state[:,1:].mean(1).cpu().numpy())
np.save('emb.npy',np.concatenate(o)); print(n,time.time()-t)
