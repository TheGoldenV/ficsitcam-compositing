# Per-frame image motion of the car body: H[i] maps frame i -> frame i+1 (1-based files).
import cv2, numpy as np
from config import WORK, FRAME, MASK, N

def gray(i): return cv2.cvtColor(cv2.imread(FRAME.format(i)),cv2.COLOR_BGR2GRAY)
def mask(i): return cv2.imread(MASK.format(i),0)
ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(41,41))
crit=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,0.01)
Hs=np.zeros((N,3,3)); st_out=[]
g0=gray(1)
for i in range(1,N):
    g1=gray(i+1)
    m=cv2.erode(mask(i),ker)
    p0=cv2.goodFeaturesToTrack(g0,3000,0.002,5,mask=m,blockSize=7)
    p1,s1,_=cv2.calcOpticalFlowPyrLK(g0,g1,p0,None,winSize=(25,25),maxLevel=4,criteria=crit)
    pb,s2,_=cv2.calcOpticalFlowPyrLK(g1,g0,p1,None,winSize=(25,25),maxLevel=4,criteria=crit)
    a=p0.reshape(-1,2); b=p1.reshape(-1,2); fb=np.linalg.norm(a-pb.reshape(-1,2),axis=1)
    ok=(s1.ravel()==1)&(s2.ravel()==1)&(fb<0.5)
    a,b=a[ok],b[ok]
    Hm,inl=cv2.findHomography(a,b,cv2.USAC_MAGSAC,1.0)
    inl=inl.ravel()==1
    pr=cv2.perspectiveTransform(a[inl][None],Hm)[0]; rms=np.sqrt(((pr-b[inl])**2).sum(1).mean())
    flow=np.median(np.linalg.norm(b[inl]-a[inl],axis=1))
    Hs[i]=Hm; st_out.append((i,len(p0),ok.sum(),inl.sum(),rms,flow))
    g0=g1
np.save(f'{WORK}/H_car.npy',Hs)
s=np.array(st_out); np.save(f'{WORK}/H_stats.npy',s)
print("features: median detected %d, tracked %d, inliers %d"%tuple(np.median(s[:,1:4],0)))
print("inlier count min %d at frame %d"%(s[:,3].min(), s[np.argmin(s[:,3]),0]))
print("residual rms px: median %.2f p95 %.2f max %.2f (frame %d)"%(np.median(s[:,4]),np.percentile(s[:,4],95),s[:,4].max(),s[np.argmax(s[:,4]),0]))
print("car image motion px/frame: median %.1f max %.1f (frame %d)"%(np.median(s[:,5]),s[:,5].max(),s[np.argmax(s[:,5]),0]))
low=[int(r[0]) for r in s if r[3]<60 or r[4]>0.8]; print("weak frames (inliers<60 or rms>0.8):",low)
