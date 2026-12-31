"""Look-alike groups page: serve.py <project folder> <state folder> <port> <address>... Only at /<token>/.
Answers go to <state folder>/answers.jsonl. "Save" writes them into the project through the app's own review functions
(the same ones its phone review and label page use), one still at a time; a copy of state.sqlite and answers.jsonl is made first."""
import http.server,json,shutil,sys,threading,time,traceback
from pathlib import Path
from urllib.parse import unquote
sys.path[:0]=[__import__('os').path.expanduser('~/UrchinDetector/v2-main'),str(Path(__file__).resolve().parent)]
from app import db
from app.annotate import phone
from look import jpg
from app.review import state
from app.sam import classes
O=Path(__file__).resolve().parent; P,S,PORT=Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]); S.mkdir(exist_ok=True)
PAGE=Path(__file__).resolve().parent/'page.html'; TOK=(O/'token').read_text().strip(); G=json.load(open(O/'groups.json')); M={m['n']:m for g in G for m in g['masks']}; L=threading.RLock()
WHAT={'5':'anemone','1':'urchin','3':'sea star','cant':"can't tell",'no':'not an animal','merged':'several merged','skip':'skipped'}
A,D=S/'answers.jsonl',S/'saved.jsonl'; job={'on':False,'done':0,'of':0,'error':'','note':''}
rd=lambda p:[json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []
def answers():
    out=[]
    for a in rd(A): out.pop() if a.get('undo') else out.append(a)
    return out
def now(a):          # {n: its answer}: a later "fix" (Go back) stands
    return {n:x['what'] for x in a for n in x['keep']}
def saved(): return {x['n']:x['what'] for x in rd(D)}
def view():
    with L:
        a=answers(); done=now(a); sv=saved()
        r=[]
        for i,g in enumerate(G): r.append({'part':g['part'],'left':[m['n'] for m in g['masks'] if m['n'] not in done]})
        c={}
        for w in done.values(): c[w]=c.get(w,0)+1
        return {'groups':r,'counts':c,'answers':done,'all':[[m['n'] for m in g['masks']] for g in G],'unsaved':sum(w!='skip' and sv.get(n)!=w for n,w in done.items()),'undo':bool(a) and not any(sv.get(n)==a[-1]['what'] for n in a[-1]['keep']),'job':dict(job)}
def save():
    try:
        with L:
            sv=saved(); todo={}
            for n,w in now(answers()).items():
                if w!='skip' and sv.get(n)!=w: todo.setdefault(M[n]['file'],[]).append((n,w))
        job.update(of=sum(map(len,todo.values())),done=0,error='',note='')
        b=S/('backup_'+time.strftime('%Y%m%d_%H%M%S')); b.mkdir()
        shutil.copy2(P/'phone/answers.jsonl',b)
        conn=db.connect(P/'state.sqlite'); conn.execute('PRAGMA busy_timeout=30000')
        import sqlite3; c2=sqlite3.connect(b/'state.sqlite'); conn.backup(c2); c2.close()
        cl=classes.read(P)['data']['classes']; other=0
        for f,l in todo.items():
            rows=state.mask_rows(conn,f)
            for w in dict.fromkeys(w for _,w in l):
                ns=[n for n,x in l if x==w]; ok=[]
                for n in ns:
                    # answered in the app since the groups were made: his newer answer there stands
                    m=M[n]; r=rows.get(m['mask']); fresh=(r is None) if m['kind']=='to_check' else (r is not None and not r['deleted'] and r['class_id'] in(None,1,3))
                    if n in sv: fresh=r is not None and (not r['deleted'] and r['class_id']==int(sv[n]) if sv[n].isdigit() else bool(r['deleted']))   # as this page left it
                    if fresh: ok.append(m)
                    else: other+=1
                wait=[m for m in ok if m['kind']=='to_check' and m['n'] not in sv]; again=[m for m in ok if m not in wait]; sug=[m['mask'] for m in again]
                back=[i for i in sug if rows.get(i) and rows[i]['deleted']]
                for m in wait: phone.answer(conn,P,f,m['mask'],'other' if w.isdigit() else w,int(w) if w.isdigit() else None)
                if sug:
                    if w.isdigit():
                        state.set_class(conn,P,f,sug,int(w),cl)
                        for i in back: state._put_mask(conn,f,i,deleted=0)      # taken off before, now an animal after all
                        conn.commit()
                    else: state.delete(conn,P,f,sug)
                    for m in again:       # the app's own record of the answer, as its phone review writes it
                        if m['kind']=='to_check' or w=='merged': phone._append(P,{'file':f,'mask':m['mask'],'answer':'other' if w.isdigit() else w,**({'class_id':int(w)} if w.isdigit() else {})})
                after=state.mask_rows(conn,f)
                for m in ok:
                    r=after.get(m['mask']); assert r and (r['class_id']==int(w) and not r['deleted'] if w.isdigit() else r['deleted']),(f,m,w,r)
                with L,D.open('a') as h:
                    for n in ns: h.write(json.dumps({'n':n,'what':w,'at':time.strftime('%Y-%m-%dT%H:%M:%S')})+'\n')
                job['done']+=len(ns)
        conn.close(); job['note']=f'{other} already answered in the app, left as they were.' if other else ''
    except Exception as e: traceback.print_exc(); job['error']=f'Saving stopped: {type(e).__name__}. Your answers are kept. Press Save to try again.'
    finally: job['on']=False; print('save',job,flush=True)
class H(http.server.BaseHTTPRequestHandler):
    def out(s,b,t='application/json',cache='no-store',code=200):
        if not isinstance(b,bytes): b=json.dumps(b).encode()
        s.send_response(code); s.send_header('Content-Type',t); s.send_header('Content-Length',str(len(b))); s.send_header('Cache-Control',cache); s.end_headers(); s.wfile.write(b)
    def path_(s):
        p=unquote(s.path.split('?')[0]).split('/',2); return p[2] if len(p)==3 and p[1]==TOK else None
    def do_GET(s):
        p=s.path_()
        if p=='': return s.out(PAGE.read_bytes(),'text/html; charset=utf-8')
        if p=='state': return s.out(view())
        if p and p.endswith('.jpg'):
            n=p[2:-4]
            if n.isdigit() and int(n) in M:
                m=M[int(n)]
                if p[:2]=='c/': return s.out((O/f'c/{n}.jpg').read_bytes(),'image/jpeg','max-age=86400')
                if p[:2]=='w/': return s.out(jpg(P,m['file'],m['mask'],700,1.6),'image/jpeg','max-age=86400')
        s.send_error(404)
    def do_POST(s):
        p=s.path_(); b=json.loads(s.rfile.read(min(int(s.headers.get('Content-Length') or 0),20000)) or b'{}')
        with L:
            if p=='answer':
                g,w=b.get('g'),b.get('what'); left=view()['groups'][g]['left'] if isinstance(g,int) and 0<=g<len(G) else []
                keep=[n for n in b.get('keep',[]) if n in left]
                if w in WHAT and keep and not job['on']:
                    with A.open('a') as h: h.write(json.dumps({'g':g,'keep':keep,'what':w,'at':time.strftime('%Y-%m-%dT%H:%M:%S')})+'\n')
            elif p=='fix':
                w=b.get('what'); d=now(answers()); keep=[n for n in b.get('keep',[]) if n in d and d[n]!=w]
                if w in WHAT and w!='skip' and keep and not job['on']:
                    with A.open('a') as h: h.write(json.dumps({'fix':True,'keep':keep,'what':w,'at':time.strftime('%Y-%m-%dT%H:%M:%S')})+'\n')
            elif p=='undo':
                if view()['undo'] and not job['on']:
                    with A.open('a') as h: h.write('{"undo": true}\n')
            elif p=='save':
                if not job['on']: job['on']=True; threading.Thread(target=save).start()
            else: return s.send_error(404)
            s.out(view())
    def log_message(s,*a): pass
for a in sys.argv[4:]: threading.Thread(target=http.server.ThreadingHTTPServer((a,PORT),H).serve_forever).start()
print('up',sys.argv[1:],flush=True)
