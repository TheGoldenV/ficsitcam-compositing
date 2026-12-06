import cv2, numpy as np
from scipy.signal import find_peaks
from scipy.ndimage import median_filter
from config import WORK, W, H

def load_P(i): return cv2.imread(f'{WORK}/pooled/{i:04d}.png',0).astype(np.float32)
def largest(B):
    n,lab,stats,_=cv2.connectedComponentsWithStats(B.astype(np.uint8),8)
    if n<=1: return B
    k=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]); return lab==k
def profile(P):
    """lowest car pixel per column, sub-pixel (0.5 crossing of the pooled matte). NaN where no car."""
    B=largest(P>=128)
    has=B.any(0)
    last=H-1-np.argmax(B[::-1,:],axis=0)
    yb=np.full(W,np.nan)
    xs=np.where(has)[0]
    y=last[xs]; y1=np.minimum(y+1,H-1)
    p0=P[y,xs]; p1=P[y1,xs]
    frac=np.where(p0>p1,(p0-128)/np.maximum(p0-p1,1e-3),0.0)
    yb[xs]=y+np.clip(frac,0,1)
    top=np.argmax(B,axis=0).astype(float); top[~has]=np.nan
    return yb,top,B
def caps(yb, prom=12, dist=70):
    xs=np.where(~np.isnan(yb))[0]
    seg=yb.copy(); seg[np.isnan(seg)]=np.nanmin(yb)
    s=median_filter(seg,9)
    pk,pr=find_peaks(s,prominence=prom,distance=dist)
    pk=[p for p in pk if xs.min()<=p<=xs.max()]
    return pk, s
