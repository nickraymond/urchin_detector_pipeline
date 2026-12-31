"""The project's labels as saved now: {row: (class, approved / suggested / to_check)}. Read only."""
import json,pickle,sqlite3,sys
from pathlib import Path
sys.path.insert(0,__import__('os').path.expanduser('~/UrchinDetector/v2-main'))
from app.annotate import spotcheck
from app.sam import classes
P=Path(__import__('os').environ['URCHIN_PROJECT']); O=Path(__file__).resolve().parent
ROWS=pickle.load(open(O.parent/'dataset_map/rows.pkl','rb')); IX={(r['file'],r['mask']):i for i,r in enumerate(ROWS)}
def labels():
    c=sqlite3.connect((P/'state.sqlite').as_uri()+'?mode=ro',uri=True,timeout=10); c.row_factory=sqlite3.Row
    try: got=spotcheck.masks(P,c,sorted({r['file'] for r in ROWS}),classes.read(P)['data']['classes'])[0]
    finally: c.close()
    return {IX[m['file'],m['mask']]:(m['name'],m['kind']) for m in got if (m['file'],m['mask']) in IX}
