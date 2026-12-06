# Bottom-edge model. Each tire = two equal ellipses (near and far sidewall) offset by the tread width, with a flat
# bottom between them ("squished half circle"); sill and bumper lip = straight lines between the tires.
import numpy as np
from scipy.optimize import least_squares
from matte_profile import profile, caps
from skimage.measure import find_contours

TW=0.225/0.317   # tread width / tire radius (225/45R17 ~ 0.634 m diameter)
def _arc(x,cx,yc,a,b):
    u=(x-cx)/a; inside=np.abs(u)<=1
    y=np.where(inside,yc+b*np.sqrt(np.clip(1-u*u,0,None)),yc-8.0*(np.abs(x-cx)-a))
    return y
def cap_y(x,p):
    cx,yc,a,b,dx,dy=p; x=np.asarray(x,float)
    y1=_arc(x,cx,yc,a,b); y2=_arc(x,cx+dx,yc+dy,a,b)
    seg=np.where((x>=cx)&(x<=cx+dx),(yc+b)+np.clip((x-cx)/max(dx,1e-6),0,1)*dy,-1e9)
    return np.maximum(np.maximum(y1,y2),seg)
def robust_line(x,y):
    p0=np.polyfit(x,y,1)
    return least_squares(lambda p:p[0]*x+p[1]-y,p0,loss='soft_l1',f_scale=1.0).x
def rob(r,c=2.0):
    return np.sign(r)*c*np.sqrt(np.log1p((r/c)**2))
def cap_dist(x,y,p):
    """signed distance-like residual to the tire outline (positive = outside the tire)"""
    cx,yc,a,b,dx,dy=p
    e1=(np.sqrt(((x-cx)/a)**2+((y-yc)/b)**2)-1)*np.sqrt(a*b)
    e2=(np.sqrt(((x-cx-dx)/a)**2+((y-yc)/b)**2)-1)*np.sqrt(a*b)
    seg=y-(yc+b)
    return np.where(x<=cx,e1,np.where(x>=cx+dx,e2,seg))
def fit_cap(px_,py_,rel,pk,pyk,bp,shape=None):
    """rel=True: outline points on the tire's outer side + contact point, fitted both ways.
    rel=False: inner side (often shadow under the car): only an upper bound - the tire may not extend past the
    SAM2 edge there, but SAM2 is allowed to be wider. Tread offset defaults to 0.4x the thin-disc value."""
    def unpack(q):
        if shape is None: return q[0],q[1],q[2],q[3],q[4]
        return q[0],q[1],shape[0],shape[1],shape[2]
    def resid(q):
        cx,yc,a,b,dx=unpack(q)
        d=cap_dist(px_,py_,(cx,yc,a,b,dx,0.0))
        r=np.where(rel,d,np.minimum(d,0.0))
        out=[rob(r,1.5)]
        if shape is None:
            out.append([(b-bp)/(0.08*bp),(dx-0.4*TW*np.sqrt(max(b*b-a*a,0.0)))/(0.15*bp)])
        return np.concatenate(out)
    if shape is None:
        lb=[pk-1.6*bp,pyk-1.3*bp,0.25*bp,0.85*bp,0.0]; ub=[pk+0.6*bp,pyk-0.6*bp,1.05*bp,1.2*bp,0.75*bp]
        starts=[[pk-sh*bp,pyk-bp,a0*bp,bp,d0*bp] for a0 in (0.45,0.75,0.95) for sh in (0.0,0.25) for d0 in (0.05,0.3)]
    else:
        lb=[pk-1.6*bp,pyk-1.3*bp]; ub=[pk+0.6*bp,pyk-0.6*bp]
        starts=[[pk-sh*bp,pyk-shape[1]] for sh in (0.0,0.25,0.5)]
    lb=np.array(lb); ub=np.array(ub); best=None
    for q0 in starts:
        r=least_squares(resid,np.clip(q0,lb+1e-3,ub-1e-3),bounds=(lb,ub))
        if best is None or r.cost<best.cost: best=r
    cx,yc,a,b,dx=unpack(best.x)
    d=cap_dist(px_,py_,(cx,yc,a,b,dx,0.0)); r=np.where(rel,d,np.minimum(d,0.0))
    return [cx,yc,a,b,dx,0.0],float(np.sqrt(np.median(r**2))),float(rel.mean())
def fit_frame(P,gray=None):
    yb,top,B=profile(P)
    pk,_=caps(yb)
    xs=np.where(~np.isnan(yb))[0]; xmin,xmax=int(xs.min()),int(xs.max())
    hcar=np.nanmax(yb)-np.nanmin(top[xs]); bp=0.223*hcar
    names={3:['R','F','X'],2:['F','X'],1:['X']}.get(len(pk),[])
    cap={n:int(p) for n,p in zip(names,pk)}
    out={'bp':float(bp),'xmin':xmin,'xmax':xmax,'caps':{},'lines':{}}
    for ln,(l,r) in {'S':('R','F'),'L':('F','X')}.items():
        if r not in cap: continue
        xr=cap[r]
        if l in cap:
            xl=cap[l]; d=xr-xl; lo,hi=xl+0.28*d,xr-0.28*d
        else:
            if ln=='L' and 'F' in cap: continue
            xl=xmin; lo,hi=max(xmin+5,xr-2.6*bp),xr-1.1*bp   # left tire out of frame: sample only near the visible tire
        xk=np.arange(int(lo),int(hi)); xk=xk[(xk>=xmin)&(xk<=xmax)]; xk=xk[~np.isnan(yb[xk])]
        if len(xk)<30: continue
        m,c=robust_line(xk.astype(float),yb[xk])
        xs_=int(xl)
        if l not in cap:   # walk left from the samples until the profile leaves the line (cut tire at the border)
            run=0; x=int(xk.min())-1
            while x>=xmin and not np.isnan(yb[x]):
                run=run+1 if abs(yb[x]-(m*x+c))>3 else 0
                if run>=8: break
                x-=1
            xs_=x+run+1 if run>=8 else xmin
        out['lines'][ln]=(float(m),float(c),int(xs_),int(xr))
    def line_y(ln,x):
        m,c,_,_=out['lines'][ln]; return m*x+c
    cs=find_contours(P,128.0); c=max(cs,key=len); ox,oy=c[:,1],c[:,0]
    names=[k for k in ('R','F','X') if k in cap]
    for i,n in enumerate(names):
        pk=cap[n]; pyk=yb[pk]
        lo=pk-1.4*bp if i==0 else max(pk-1.4*bp,(cap[names[i-1]]+pk)/2)
        hi=pk+1.4*bp if i==len(names)-1 else min(pk+1.4*bp,(cap[names[i+1]]+pk)/2)
        lref={'R':'S','F':'S','X':'L'}[n]; rref={'R':'S','F':'L','X':'L'}[n]
        def ref(x,ln):
            return line_y(ln,x) if ln in out['lines'] else np.full_like(x,pyk-0.95*bp)
        sel=(ox>=lo)&(ox<=hi)&(oy<=pyk+6)&(ox>xmin+1)&(ox<xmax-1)
        sel&=np.where(ox<pk,oy>ref(ox,lref)+1.5,oy>ref(ox,rref)+1.5)
        if sel.sum()<30: continue
        shape=None
        if n=='X' and 'F' in out['caps'] and out['caps']['F']['rms']<2.5:
            fp=out['caps']['F']['p']; shape=(fp[2],0.97*fp[3],fp[4])  # same tire, same steering
        outer=-1 if n in ('R','F') else 1                      # reliable side: R,F left (outer/sill side), X right
        rel=((ox[sel]-pk)*outer>=0)|(np.abs(ox[sel]-pk)<=12)   # outer side + contact point: fitted both ways
        p,rms,relf=fit_cap(ox[sel],oy[sel],rel,pk,pyk,bp,shape)
        out['caps'][n]=dict(p=[float(v) for v in p],rms=rms,rel=relf,n=int(sel.sum()),shared=shape is not None)
    return out,yb
