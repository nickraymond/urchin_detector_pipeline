"""Class map page (read only): serve.py <port> <address>... Only at /<token>/. Classes are read from the project each time its labels changed."""
import http.server,json,sys,threading
from pathlib import Path
from urllib.parse import unquote
import numpy as np
O=Path(__file__).resolve().parent; sys.path[:0]=[__import__('os').path.expanduser('~/UrchinDetector/v2-main'),str(O),str(O.parent/'anemone_groups')]
import live
from look import jpg
TOK=(O/'token').read_text().strip(); XY=np.load(O/'xy.npy'); XY=((XY-XY.min(0))/(XY.max(0)-XY.min(0)).max()*10000).round().astype(int); L=threading.Lock(); C={}
CL=['urchin','anemone','sea star','fish','kelp']; K=['approved','suggested','to_check']
def stamp(): return tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in(live.P/'state.sqlite',live.P/'state.sqlite-wal'))
def points():
    with L:
        s=stamp()
        if C.get('s')!=s: C.update(b=json.dumps({'classes':CL,'p':[[int(XY[i,0]),int(XY[i,1]),CL.index(n),K.index(k),i] for i,(n,k) in live.labels().items() if n in CL]},separators=(',',':')).encode(),s=s)
        return C['b']
class H(http.server.BaseHTTPRequestHandler):
    def out(s,b,t,c='no-store'): s.send_response(200); s.send_header('Content-Type',t); s.send_header('Content-Length',str(len(b))); s.send_header('Cache-Control',c); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        p=unquote(s.path.split('?')[0]).split('/',2)
        if len(p)!=3 or p[1]!=TOK: return s.send_error(404)
        if p[2]=='': return s.out((O/'page.html').read_bytes(),'text/html; charset=utf-8')
        if p[2]=='points': return s.out(points(),'application/json')
        n=p[2][2:-4]
        if p[2][:2]=='c/' and n.isdigit() and int(n)<len(live.ROWS): r=live.ROWS[int(n)]; return s.out(jpg(live.P,r['file'],r['mask'],420,1.),'image/jpeg','max-age=86400')
        s.send_error(404)
    def log_message(s,*a): pass
if __name__=='__main__':
    T=[threading.Thread(target=http.server.ThreadingHTTPServer((a,int(sys.argv[1])),H).serve_forever) for a in sys.argv[2:]]; [t.start() for t in T]; print('up',sys.argv[1:],flush=True); [t.join() for t in T]
