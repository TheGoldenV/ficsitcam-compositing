import json, cv2
import numpy as np
from config import WORK, FRAME, N
from matte_profile import load_P
from bottom_model import fit_frame
fits={}
for i in range(1,N+1):
    m,yb=fit_frame(load_P(i),cv2.imread(FRAME.format(i),0)); fits[i]=m
json.dump(fits,open(f'{WORK}/fits.json','w'))
for n in 'RFX':
    r=np.array([fits[i]['caps'][n]['rms'] for i in fits if n in fits[i]['caps']])
    print(n,'frames',len(r),'rms median %.2f p90 %.2f  >4 px: %d'%(np.median(r),np.percentile(r,90),(r>4).sum()))
print('lines S',sum('S' in fits[i]['lines'] for i in fits),'L',sum('L' in fits[i]['lines'] for i in fits))
