# Shared helpers: chained car-body homographies. Hs[i] maps frame i -> i+1 (1-based frames).
import numpy as np
from config import WORK
Hs=np.load(f'{WORK}/H_car.npy')
st=np.load(f'{WORK}/H_stats.npy')
WEAK=set(int(r[0]) for r in st if r[3]<25 or r[4]>1.0)
def T(i,j):
    """3x3 map from frame i coordinates to frame j coordinates."""
    M=np.eye(3)
    if j>i:
        for k in range(i,j): M=Hs[k]@M
    elif j<i:
        for k in range(i-1,j-1,-1): M=np.linalg.inv(Hs[k])@M
    return M
def chain_ok(i,j):
    a,b=min(i,j),max(i,j)
    return not any(k in WEAK for k in range(a,b))
