"""bench.py <batch> <accumulate> <empty the GPU cache every n steps, 0 = never> <steps>: seconds a step and GPU memory on the real Train tiles, nothing kept."""
import os,sys,time,json,tempfile
os.environ.update(HF_HUB_OFFLINE='1',PYTORCH_ENABLE_MPS_FALLBACK='1')
from pathlib import Path
B=Path(__file__).resolve().parent
if __name__=='__main__':
    bs,ac,ev,n=map(int,sys.argv[1:5]); C=json.loads((B/'settings.json').read_text()); import torch,rfdetr,rfdetr.training as tr,rfdetr.training.trainer as tt
    from pytorch_lightning import Callback
    class K(Callback):
        T=[];g=[]
        def on_train_batch_end(s,t,m,o,b,i):
            if ev and (i+1)%ev==0: torch.mps.empty_cache()
            s.T.append(time.time()); s.g.append(torch.mps.driver_allocated_memory()/1e9)
            if i+1==n:
                T=s.T; k=n//3; print(f'RESULT batch {bs} x{ac} empty {ev}: {(T[-1]-T[k])/(n-1-k)/bs:.3f} s a tile, {(T[-1]-T[k])/(n-1-k):.2f} s a step, last third {(T[-1]-T[2*k])/(n-1-2*k)/bs:.3f} s a tile, GPU max {max(s.g):.1f} GB, in use {torch.mps.current_allocated_memory()/1e9:.1f}, loss {float(o["loss"]) if isinstance(o,dict) else float(o):.2f}',flush=True); os._exit(0)
    old=tt.build_trainer
    def build(*a,**k): t=old(*a,**k); t.callbacks.insert(0,K()); return t
    for mod in list(sys.modules.values()):
        if getattr(mod,'__name__','').startswith('rfdetr') and getattr(mod,'build_trainer',None) is old: mod.build_trainer=build
    m=getattr(rfdetr,C['model'])(pretrain_weights=C['weights'],num_classes=4)
    m.train(dataset_dir=str(B/'set'),output_dir=tempfile.mkdtemp(),**{**C['train'],'batch_size':bs,'grad_accum_steps':ac})
