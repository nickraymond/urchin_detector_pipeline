"""2D layout of every Reef Check mask from its DINOv2 fingerprint: PCA to 50, then t-SNE. Classes play no part in it, so the labels can change without a new layout."""
import os; os.nice(15)
import numpy as np,time
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from pathlib import Path
O=Path(__file__).resolve().parent; e=np.load(O.parent/'anemone_groups/emb.npy').astype('f4'); e-=e.mean(0); e/=np.linalg.norm(e,axis=1,keepdims=True); t=time.time()
X=PCA(50,random_state=0).fit_transform(e); Y=TSNE(2,init='pca',perplexity=40,random_state=0,n_jobs=3).fit_transform(X); np.save(O/'xy.npy',Y.astype('f4')); print('LAYOUT DONE',Y.shape,round(time.time()-t),flush=True)
