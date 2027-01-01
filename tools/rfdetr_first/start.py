"""Starts train.py on its own (it goes on when this window or session closes) and carries on from the last finished round after a crash (at most 5
times; a crash within 5 minutes counts as stuck and stops it). The Mac must be kept awake by something else.
start.py = start or carry on; start.py pause = stop now (the round under way is lost); start.py status."""
import os,signal,subprocess,sys,time
from pathlib import Path
B=Path(__file__).resolve().parent; PID=B/'run.pid'; LOG=B/'train.log'; PY='/Volumes/UrchinStorage/nereus_ml/venvs/rfdetr/bin/python'
def alive():
    try: p=int(PID.read_text()); os.kill(p,0); return p
    except (OSError,ValueError): return 0
def loop():
    PID.write_text(str(os.getpid())); halt=[]
    signal.signal(signal.SIGTERM,lambda *a:halt.append(1))       # no waiting in the handler: it locks up with a wait outside it
    for n in range(6):
        t=time.time(); kid=subprocess.Popen([PY,str(B/'train.py'),'go',str(B)],stdin=subprocess.DEVNULL); asked=0
        while (r:=kid.poll()) is None:
            if halt and not asked: kid.terminate(); asked=time.time()
            if asked and time.time()-asked>40: kid.kill()         # writing a checkpoint takes a few seconds
            time.sleep(1)
        print('PAUSED' if halt else f'ended with {r}',time.ctime(),flush=True)
        if halt or r==0 or time.time()-t<300: break
    PID.unlink(missing_ok=True)
if __name__=='__main__':
    w=sys.argv[1] if len(sys.argv)>1 else 'start'; p=alive()
    if w=='loop': loop()
    elif w=='pause': print('stopping',p) if p else print('not running'); p and os.kill(p,signal.SIGTERM)
    elif w=='status': print('running' if p else 'not running',p)
    elif p: print('already running',p)
    elif (B/'DONE').exists(): print('finished already')
    else: subprocess.Popen([sys.executable,str(B/'start.py'),'loop'],stdin=subprocess.DEVNULL,stdout=LOG.open('a'),stderr=subprocess.STDOUT,start_new_session=True,cwd=B); print('started')
