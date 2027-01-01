"""The first RF-DETR-Seg training on Nick's reviewed Reef Check set (urchin, anemone, fish, sea star). Settings: settings.json.
Order: gather.py, build.py set, freeze.py, train.py check, start.py.   Python: ~/nereus_ml/venvs/rfdetr/bin/python
train.py go <folder>: starts, or carries on from <folder>/run/last.ckpt (written after every round) when there is one.
Stops by itself when Validate has not improved for `patience` rounds, or at the last round. Exit 0 = finished (DONE is written)."""
import datetime as dt,hashlib,json,os,sys,time
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_ENABLE_MPS_FALLBACK='1')
from pathlib import Path
B=Path(__file__).resolve().parent
def check(R,C):
    bad=[]; W=Path(C['weights'])
    if not W.is_file(): bad.append(f'no starting weights at {W}')
    elif hashlib.md5(W.read_bytes()).hexdigest()!=C['weights_md5']: bad.append('the starting weights are not the published file')
    for s in('train','valid','test'):
        if not (R/'set'/s/'_annotations.coco.json').is_file(): bad.append(f'no set/{s}: run gather.py, then build.py set')
    return bad
def main(R):
    C=json.loads((R/'settings.json').read_text()); bad=check(R,C); print('\n'.join(bad) or 'ready',flush=True); return C,bad
if __name__=='__main__':
    what=sys.argv[1]; R=Path(sys.argv[2]).resolve() if len(sys.argv)>2 else B; C,bad=main(R)
    if bad or what!='go': sys.exit(2 if bad else 0)
    import torch,rfdetr,rfdetr.training as tr
    import rfdetr.training.trainer as tt
    from pytorch_lightning import Callback
    class Rounds(Callback):          # rounds.jsonl: one line per finished round, for the log and the time left
        def on_train_epoch_start(s,t,m): s.t=time.time(); print(dt.datetime.now().strftime('%m-%d %H:%M:%S'),'round',t.current_epoch+1,'of',t.max_epochs,flush=True)
        def on_train_batch_end(s,t,m,o,b,i):
            s.loss=getattr(s,'loss',[])[-199:]+[float(o['loss'] if isinstance(o,dict) else o)*C['train']['grad_accum_steps']]
            if (i+1)%C['empty_gpu_cache_every']==0: torch.mps.empty_cache()      # its pictures change size, and the cache grew to 30 GB and swapped
            if i+1 in(1,10) or (i+1)%100==0: print(f"  {i+1}/{t.num_training_batches} loss {sum(s.loss)/len(s.loss):.3f}, GPU {torch.mps.driver_allocated_memory()/1e9:.0f} GB, {time.time()-s.t:.0f} s",flush=True)
        def on_train_epoch_end(s,t,m):
            d={k:round(float(v),4) for k,v in t.callback_metrics.items() if k.startswith('val/') or k=='train/loss'}
            with (R/'rounds.jsonl').open('a') as h: h.write(json.dumps({'round':t.current_epoch+1,'seconds':round(time.time()-s.t),'at':dt.datetime.now().isoformat(timespec='seconds'),**d})+'\n')
    old=tt.build_trainer
    def build(*a,**k): t=old(*a,**k); t.callbacks.insert(0,Rounds()); return t
    for mod in list(sys.modules.values()):
        if getattr(mod,'__name__','').startswith('rfdetr') and getattr(mod,'build_trainer',None) is old: mod.build_trainer=build
    last=R/'run/last.ckpt'; kw={'resume':str(last)} if last.is_file() else {}
    print('carry on from' if kw else 'start',kw,flush=True)
    m=getattr(rfdetr,C['model'])(pretrain_weights=C['weights'],num_classes=len(C['classes']))
    m.train(dataset_dir=str(R/'set'),output_dir=str(R/'run'),**C['train'],**kw)
    (R/'DONE').write_text(dt.datetime.now().isoformat()); print('done',dt.datetime.now(),flush=True)
