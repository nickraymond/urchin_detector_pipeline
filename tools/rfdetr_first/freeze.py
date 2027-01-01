"""Documents the set the run uses: dataset/manifest.json (every still of the project: video, dive, split, approved masks per class, places ignored, why it is not
used, checksums), dataset/gathered.pkl (outlines and painted places, enough with build.py to make the same tiles), dataset/SUMMARY.md. Reads the project only."""
import collections,hashlib,json,os,pickle,re,shutil,sqlite3,sys,subprocess
from pathlib import Path
B=Path(__file__).resolve().parent; V=str(Path.home()/'UrchinDetector/v2-main'); sys.path[:0]=[V,str(B)]
from app.annotate import spotcheck
from app.sam import classes
import build
from gather import P,dive
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    O=B/'dataset'; O.mkdir(exist_ok=True); S={s['file']:s for s in pickle.load(open(B/'gathered.pkl','rb'))}; shutil.copy2(B/'gathered.pkl',O/'gathered.pkl')
    c=sqlite3.connect((P/'state.sqlite').as_uri()+'?mode=ro',uri=True,timeout=20); c.row_factory=sqlite3.Row
    files=sorted(p.name for p in (P/'frames').iterdir() if p.suffix=='.jpg' and p.name[0]!='.'); cl=classes.read(P)['data']['classes']; got,_=spotcheck.masks(P,c,files,cl)
    vid={r['path_code']:dict(r) for r in c.execute('select path,path_code,recording,duration_s,size_bytes,width,height,fps from videos')}; last={}
    for l in (P/'phone/answers.jsonl').read_text().splitlines():
        if l.strip():
            x=json.loads(l)
            if 'mask' in x and 'answer' in x: last[x['file'],x['mask']]=x['answer']
    gone=collections.defaultdict(collections.Counter); N={'cant':"Can't tell",'merged':'Several merged','no':'Not an animal'}
    for r in c.execute('select frame,mask_id from mask_review where deleted=1'): gone[r['frame']][N.get(last.get((r['frame'],r['mask_id'])),'removed before or by a rule')]+=1
    ap=collections.defaultdict(collections.Counter); tc=collections.defaultdict(collections.Counter)
    for m in got: (ap if m['kind']=='approved' else tc)[m['file']][m['name']]+=1
    tiles=collections.Counter(); ann={}
    for sp in('train','valid','test'):
        d=json.load(open(B/'set'/sp/'_annotations.coco.json')); ann[sp]={'sha256':sha(B/'set'/sp/'_annotations.coco.json'),'tiles':len(d['images']),'outlines':len(d['annotations'])}
        for i in d['images']: tiles[i['file_name'].rsplit('_',2)[0]+'.jpg']+=1
        h=hashlib.sha256()
        for i in sorted(x['file_name'] for x in d['images']): h.update(i.encode()+hashlib.sha256((B/'set'/sp/i).read_bytes()).digest())
        ann[sp]['tile_pictures_sha256']=h.hexdigest()
    rows=[]; bad=0
    for f in files:
        s=S.get(f); v=vid[f.rsplit('_',2)[1]]; a=dict(ap[f]); four={k:n for k,n in a.items() if k in build.CLASSES}
        if s: bad+=collections.Counter(x['name'] for x in s['animals'])!=ap[f]
        used=tiles[f]>0
        why='' if used else 'approved animals, but no tile was kept' if four else 'only kelp approved' if a else 'only masks still to check' if tc[f] and not gone[f] else \
            'nothing approved: some to check, the rest removed' if tc[f] else "nothing approved: answered Can't tell, Several merged or Not an animal" if any(k in gone[f] for k in N.values()) else 'no animal found'
        rows.append({'file':f,'sha256':sha(P/'frames'/f),'video':os.path.basename(v['path']),'video_code':v['path_code'],'dive':dive(f),'split':build.SPLIT[dive(f)],'used':used,'why_not':why,'tiles':tiles[f],
            'approved':a,'to_check':dict(tc[f]),'removed':dict(gone[f]),'painted_places':len(s['paint']) if s else 0})
    print('stills whose approved masks differ from the frozen ones:',bad)
    H={'rfdetr_first':{n:sha(B/n) for n in('gather.py','build.py','freeze.py','train.py','settings.json','gathered.pkl')}}
    man={'name':'Reef Check, first RF-DETR set','frozen_at':__import__('datetime').datetime.fromtimestamp((B/'gathered.pkl').stat().st_mtime).isoformat(timespec='seconds'),'project':P.name,
         'app_commit':subprocess.run(['git','-C',V,'log','-1','--format=%h'],capture_output=True,text=True).stdout.strip(),'classes':[{'model_output':i+1,'name':n,'app_class_id':next(x['id'] for x in cl if x['name']==n)} for i,n in enumerate(build.CLASSES)],
         'split_rule':'whole dives, chosen by hand; no dive is in two splits','dives':build.SPLIT,'tiling':{'tile':'still height / 1.8','overlap':.2,'saved_px':build.SIDE,'empty_tiles_kept':build.EMPTY,'cut_animals_painted_below':build.SEEN},
         'painted_gray':['to check',"Can't tell",'Several merged','animals mostly outside a tile'],'tile_sets':ann,'scripts_sha256':H,
         'videos':[{**v,'path':v['path']} for v in vid.values()],'stills':rows}
    man['hash']=hashlib.sha256(json.dumps([[r['file'],r['sha256'],r['split'],r['used'],r['approved']] for r in rows]+[ann],sort_keys=True).encode()).hexdigest()
    (O/'manifest.json').write_text(json.dumps(man,indent=1)); CL=build.CLASSES; T=[]
    w=T.append; w('# Reef Check, first RF-DETR set'); w(f"\nFrozen {man['frozen_at']} PT from project {P.name}. Hash `{man['hash'][:16]}`. Every still is in `manifest.json`.\n"); SP=(('train','Train'),('valid','Validate'),('test','Test'))
    w('| | Videos | Dives | Stills used | Tiles | '+' | '.join(x.capitalize() for x in CL)+' |\n|'+'---|'*(5+len(CL)))
    for k,n in SP:
        u=[r for r in rows if r['split']==k and r['used']]; w(f"| {n} | {len({r['video'] for r in u})} | {len({r['dive'] for r in u})} | {len(u)} | {ann[k]['tiles']:,} | "+' | '.join(f"{sum(r['approved'].get(x,0) for r in u):,}" for x in CL)+' |')
    u=[r for r in rows if r['used']]; w(f"| All | {len({r['video'] for r in u})} | {len({r['dive'] for r in u})} | {len(u)} | {sum(a['tiles'] for a in ann.values()):,} | "+' | '.join(f"{sum(r['approved'].get(x,0) for r in u):,}" for x in CL)+' |')
    w('\n## Dives\n\n| Dive | Split | Videos used | Stills used / in project | '+' | '.join(x.capitalize() for x in CL)+' |\n|'+'---|'*(4+len(CL)))
    for d,k in build.SPLIT.items():
        al=[r for r in rows if r['dive']==d]; q=[r for r in al if r['used']]; w(f"| {d} | {dict(SP)[k]} | {len({r['video'] for r in q})} of {len({r['video'] for r in al})} | {len(q)} / {len(al)} | "+' | '.join(f"{sum(r['approved'].get(x,0) for r in q):,}" for x in CL)+' |')
    w('\n## Ignored: painted gray in the used stills, so never taught as background\n\n| | Train | Validate | Test |\n|---|---|---|---|')
    for lab,get in(("Can't tell",lambda r:r['removed'].get("Can't tell",0)),('Several merged',lambda r:r['removed'].get('Several merged',0)),('Still to check',lambda r:sum(r['to_check'].values()))): w(f'| {lab} | '+' | '.join(f"{sum(get(r) for r in rows if r['used'] and r['split']==k):,}" for k,_ in SP)+' |')
    w('\nNot trained and not painted: '+f"{sum(r['approved'].get('kelp',0) for r in u)} approved kelp masks. Masks answered Not an animal ({sum(r['removed'].get('Not an animal',0) for r in u):,}) are background.")
    w('\n## Stills not used\n'); [w(f'- {n}: {y}') for y,n in collections.Counter(r['why_not'] for r in rows if not r['used']).most_common()]
    w("\n## How the split was made\n\nBy whole dives, chosen by hand, so no dive is in two splits and the scores come from dives the model never saw.\nEach still is cut into tiles of its height / 1.8 with a fifth of overlap, saved at 640 px. One in four tiles without an animal is kept. The same animal can be in two tiles.")
    (O/'SUMMARY.md').write_text('\n'.join(T)+'\n'); print('\n'.join(T))
if __name__=='__main__': main()
