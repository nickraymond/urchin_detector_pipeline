"""A mask's close-up with its outline only (no tint: the color tells an anemone from an urchin)."""
import io,sys
sys.path.insert(0,__import__('os').path.expanduser('~/UrchinDetector/v2-main'))
from app import images
from app.annotate import cleanup
from app.sam import results
from app.stages import extract
from pathlib import Path
def jpg(P,f,mask,side,margin):
    raw=results.read(P,f); m=next(m for _,m in cleanup.object_masks(raw) if m['mask_id']==mask)
    im=images.open_upright(Path(extract.find_file(P,f))).convert('RGB'); d=cleanup.crops(im,m,side,margin)[1]; b=io.BytesIO(); d.save(b,'JPEG',quality=86); return b.getvalue()
