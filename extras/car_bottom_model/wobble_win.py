import cv2, numpy as np, sys
from carmotion import Hs, WEAK
from config import N, W, H
# usage: wobble_win.py MATTE_DIR [LO-HI ...]   frame windows to measure (default: all), e.g. 2-174 282-403
# frames listed in SKIP (env CARMODEL_SKIP, e.g. 120-165: a motion-blur whip) are left out
import os
d=sys.argv[1]
wins=[tuple(map(int,x.split('-'))) for x in sys.argv[2:]] or [(2,N-1)]
sk=os.environ.get('CARMODEL_SKIP','')
SKIP=set(range(int(sk.split('-')[0]),int(sk.split('-')[1])+1)) if sk else set()
def m(i): return cv2.imread(f'{d}/{i:04d}.png',0).astype(np.float32)/255
for lo,hi in wins:
    name=f'frames {lo}-{hi}'
    r=[]
    for t in range(lo,hi+1):
        if t-1 in WEAK or t in WEAK or t in SKIP: continue
        a=m(t)>0.5
        q=(cv2.warpPerspective(m(t-1),Hs[t-1],(W,H))+cv2.warpPerspective(m(t+1),np.linalg.inv(Hs[t]),(W,H)))/2>0.5
        ys,xs=np.where(a); y1=ys.max(); hgt=y1-ys.min(); band=np.zeros_like(a); band[int(y1-0.30*hgt):,:]=True
        edge=cv2.morphologyEx(a.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))>0; edge[:,:3]=False
        x=a^q; x[:,:3]=False
        r.append(((x&band).sum()/max((edge&band).sum()/2,1),(x&~band).sum()/max((edge&~band).sum()/2,1)))
    r=np.array(r)
    print(f"  {name:22s} bottom: mean {r[:,0].mean():.2f} p90 {np.percentile(r[:,0],90):.2f} max {r[:,0].max():.2f} | rest: mean {r[:,1].mean():.2f} p90 {np.percentile(r[:,1],90):.2f}")
