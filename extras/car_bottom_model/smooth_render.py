# Temporal smoothing of the bottom model in car-relative coordinates, then render the v2 alpha matte.
import os, json; import numpy as np, cv2
from carmotion import T, chain_ok
from matte_profile import load_P, profile
from bottom_model import cap_y
from config import WORK, N, H
K=8; SIG=4.0
fits={int(k):v for k,v in json.load(open(f'{WORK}/fits.json')).items()}
def mp(A,x,y):
    v=A@np.array([x,y,1.0]); return v[0]/v[2],v[1]/v[2]
KP,SP=8,3.0      # position: +-8 frames, sigma 3
KS,SS=20,8.0     # shape (width, height, tread offset): +-20 frames, sigma 8, weighted median
def wmedian(v,w):
    o=np.argsort(v); c=np.cumsum(w[o]); return v[o][np.searchsorted(c,0.5*c[-1])]
def anchor(n,p):
    cx,yc,a,b,dx,dy=p
    return (cx-a if n in ('R','F') else cx+dx+a), yc+b      # reliable edge point at contact height
def smooth_caps(t):
    out={}; xmin_t=fits[t]['xmin']
    for n in ('R','F','X'):
        own=fits[t]['caps'].get(n)
        pos=[]; shp=[]
        for j in range(max(1,t-KS),min(N,t+KS)+1):
            cj=fits[j]['caps'].get(n)
            if cj is None or cj['rms']>2.5 or not chain_ok(j,t): continue
            A=T(j,t); cx,yc,a,b,dx,dy=cj['p']
            ax,ay=anchor(n,cj['p']); X1,Y1=mp(A,ax,ay)
            e=mp(A,ax+1,ay); sc=np.hypot(e[0]-X1,e[1]-Y1)
            shp.append((np.exp(-0.5*((j-t)/SS)**2),a*sc,b*sc,dx*sc))
            if abs(j-t)<=KP: pos.append((np.exp(-0.5*((j-t)/SP)**2),X1,Y1))
        if own is None and len(pos)<3: continue                  # not detected here and not enough neighbours
        if len(pos)<1 or len(shp)<1:
            if own is not None and own['rms']<=4: out[n]=own['p']
            continue
        P_=np.array(pos); w=P_[:,0]; med=np.median(P_[:,1:],0)
        keep=np.linalg.norm(P_[:,1:]-med,axis=1)<4.0
        if keep.sum()<1: keep[:]=True
        ax,ay=(w[keep,None]*P_[keep,1:]).sum(0)/w[keep].sum()
        S_=np.array(shp); a,b,dx=(wmedian(S_[:,k],S_[:,0]) for k in (1,2,3))
        cx=ax+a if n in ('R','F') else ax-a-dx
        p=[cx,ay-b,a,b,dx,0.0]
        if p[0]+p[4]+p[2]<xmin_t+5: continue                     # propagated tire already left the frame
        out[n]=p
    return out
def smooth_lines(t,caps,yb):
    out={}
    for ln,(m0,c0,xs0,xr0) in fits[t]['lines'].items():
        l,r={'S':('R','F'),'L':('F','X')}[ln]
        both_t=(l in fits[t]['caps']) and (r in fits[t]['caps'])
        ests=[]
        for j in range(max(1,t-60),min(N,t+60)+1):
            lj=fits[j]['lines'].get(ln)
            if lj is None or not chain_ok(j,t): continue
            reliable=(l in fits[j]['caps']) and (r in fits[j]['caps'])
            if not reliable and abs(j-t)>8: continue
            m,c,xs,xr=lj; A=T(j,t)
            p1=mp(A,xs,m*xs+c); p2=mp(A,xr,m*xr+c)
            if abs(p2[0]-p1[0])<5: continue
            mm=(p2[1]-p1[1])/(p2[0]-p1[0]); cc=p1[1]-mm*p1[0]
            ests.append((j,reliable,mm,cc))
        if not ests: continue
        E=np.array([(e[0],e[1],e[2],e[3]) for e in ests],float)
        rel=E[:,1]>0
        if both_t or rel.sum()<3:
            near=np.abs(E[:,0]-t)<=8
            if (near&rel).sum()>=2: near&=rel          # don't let border-only fits from neighbours pollute a good line
            E2=E[near]
            w=np.exp(-0.5*((E2[:,0]-t)/4.0)**2)
            xa,xb=float(xs0),float(xr0); ya=E2[:,2]*xa+E2[:,3]; yb_=E2[:,2]*xb+E2[:,3]
            k=(abs(ya-np.median(ya))<3)&(abs(yb_-np.median(yb_))<3)
            if k.sum()<1: k[:]=True
            ya=(w[k]*ya[k]).sum()/w[k].sum(); yb_=(w[k]*yb_[k]).sum()/w[k].sum()
            mm=(yb_-ya)/max(xb-xa,1); out[ln]=(mm,ya-mm*xa,xs0,xr0)
        else:
            # one tire out of frame: take the slope from nearby frames where both tires were visible,
            # fit only the height on this frame's outline
            Er=E[rel]; w=np.exp(-0.5*((Er[:,0]-t)/20.0)**2); mm=wmedian(Er[:,2],w)
            # height from the gap between the two tires only (never from a tire cut by the border)
            x_lo=caps[l][0]+caps[l][4]+caps[l][2]+5 if l in caps else max(int(xs0),fits[t]['xmin']+3)
            x_hi=caps[r][0]-caps[r][2]-5 if r in caps else xr0
            xk=np.arange(int(max(x_lo,fits[t]['xmin']+3)),int(x_hi)); xk=xk[~np.isnan(yb[xk])] if len(xk) else xk
            if len(xk)<15: continue
            cc=np.median(yb[xk]-mm*xk)
            out[ln]=(mm,cc,xs0,xr0)
    return out
def bottom_curve(t,caps,lines,xmin,xmax):
    xs=np.arange(xmin,xmax+1).astype(float)
    y=np.full(xs.shape,-np.inf); cover=np.zeros(xs.shape,bool)
    def ctr(n): p=caps[n]; return p[0]+p[4]/2
    for ln,(m,c,xs0,xr0) in lines.items():
        l,r={'S':('R','F'),'L':('F','X')}[ln]
        x0=ctr(l) if l in caps else xs0
        x1=ctr(r) if r in caps else xr0
        sel=(xs>=x0)&(xs<=x1); y[sel]=np.maximum(y[sel],m*xs[sel]+c); cover|=sel
    lim={}
    for n,p in caps.items():
        cx,yc,a,b,dx,dy=p
        x0,x1=cx-0.968*a,cx+dx+0.968*a          # outer arcs used down from 0.25 b below the hub
        sel=(xs>=x0)&(xs<=x1); y[sel]=np.maximum(y[sel],cap_y(xs[sel],p)); cover|=sel; lim[n]=(x0,x1)
    return xs,y,cover
os.makedirs(f'{WORK}/alpha',exist_ok=True)
Y=np.arange(H,dtype=np.float32)[:,None]
model_log={}
for t in range(1,N+1):
    P=load_P(t); yb,top,B=profile(P)
    xmin,xmax=fits[t]['xmin'],fits[t]['xmax']
    caps=smooth_caps(t); lines=smooth_lines(t,caps,yb)
    model_log[t]=dict(caps=caps,lines={k:list(v) for k,v in lines.items()})
    alpha=np.clip((P/255.0-0.5)/0.3+0.5,0,1).astype(np.float32)
    xs,ym,cover=bottom_curve(t,caps,lines,xmin,xmax)
    xs=xs[cover].astype(int); ym=ym[cover]
    if len(xs):
        # cross-fade to the smoothed outline over 12 px at both ends of the modelled stretch (and at gaps)
        w=np.ones(len(xs))
        brk=np.where(np.diff(xs)>1)[0]
        starts=np.r_[0,brk+1]; ends=np.r_[brk,len(xs)-1]
        for s_,e_ in zip(starts,ends):
            n_=e_-s_+1; r=np.arange(n_)
            w[s_:e_+1]=np.minimum(1,np.minimum((r+1)/12.0,(n_-r)/12.0))
            if xs[s_]<=xmin+1: w[s_:e_+1]=np.minimum(1,(n_-r)/12.0)        # running into the frame border: no fade on that side
        ybp=yb[xs]; ok=~np.isnan(ybp)
        yfin=np.where(ok,w*ym+(1-w)*np.nan_to_num(ybp),ym)
        tp=np.nan_to_num(top[xs],nan=0)
        col=np.clip(yfin[None,:]+0.5-Y,0,1)
        col=np.where(Y<=tp[None,:]+3,alpha[:,xs],col)
        alpha[:,xs]=col
    alpha=cv2.GaussianBlur(alpha,(0,0),0.6)
    cv2.imwrite(f'{WORK}/alpha/{t:04d}.png',np.clip(alpha*255+0.5,0,255).astype(np.uint8))
json.dump({k:v for k,v in model_log.items()},open(f'{WORK}/model_smoothed.json','w'))
print('rendered',N)
