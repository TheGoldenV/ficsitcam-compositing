# Motion-compensated temporal smoothing: average each frame's mask with its neighbours warped by the car motion.
import cv2, numpy as np, sys, os
from carmotion import T, chain_ok
from config import N, W, H
src,dst,K,sig=sys.argv[1],sys.argv[2],int(sys.argv[3]),float(sys.argv[4]); 
os.makedirs(dst,exist_ok=True)
M={i:cv2.imread(f'{src}/{i:04d}.png',0) for i in range(1,N+1)}
ones=np.full((H,W),255,np.uint8)
for t in range(1,N+1):
    acc=np.zeros((H,W),np.float32); wacc=np.zeros((H,W),np.float32)
    for j in range(max(1,t-K),min(N,t+K)+1):
        if not chain_ok(j,t): continue
        w=np.exp(-0.5*((j-t)/sig)**2)
        A=T(j,t)
        mw=cv2.warpPerspective(M[j],A,(W,H),flags=cv2.INTER_LINEAR,borderValue=0).astype(np.float32)
        vw=cv2.warpPerspective(ones,A,(W,H),flags=cv2.INTER_NEAREST,borderValue=0).astype(np.float32)/255
        acc+=w*mw*vw/255; wacc+=w*vw
    P=np.where(wacc>0,acc/np.maximum(wacc,1e-6),M[t]/255.)
    cv2.imwrite(f'{dst}/{t:04d}.png',np.clip(P*255+0.5,0,255).astype(np.uint8))
print('done',dst)
