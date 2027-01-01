"""Waits for stage 1. It finished by itself before its last round -> copies its best averaged weights here and starts stage 2. Paused or crashed (no DONE) -> does nothing."""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
S=Path(__file__).resolve().parent; B=S.parent
def on():
    try: os.kill(int((B/'run.pid').read_text()),0); return True
    except (OSError,ValueError): return False
while on(): time.sleep(20)
time.sleep(5); n=len((B/'rounds.jsonl').read_text().splitlines()); of=json.loads((B/'settings.json').read_text())['train']['epochs']
if not (B/'DONE').exists(): print('stage 1 did not finish (paused or crashed): stage 2 not started',time.ctime(),flush=True); sys.exit()
if n>=of: print('stage 1 ran all its rounds: no stage 2',time.ctime(),flush=True); sys.exit()
if (S/'run').exists() or (S/'run.pid').exists(): print('stage 2 is there already',flush=True); sys.exit()
shutil.copy2(B/'run/checkpoint_best_ema.pth',S/'start_weights.pth'); m=hashlib.md5((S/'start_weights.pth').read_bytes()).hexdigest()
c=json.loads((S/'settings.json').read_text()); c.update(weights_md5=m,weights_sha256=hashlib.sha256((S/'start_weights.pth').read_bytes()).hexdigest(),stage1_rounds=n); (S/'settings.json').write_text(json.dumps(c,indent=1))
print('stage 1 stopped after round',n,time.ctime(),flush=True); subprocess.run([sys.executable,str(S/'start.py')])
