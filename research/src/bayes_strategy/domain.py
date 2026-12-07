"""Fixed physical domains, canonical coordinates and feasible constraints."""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class Domain:
    bounds: tuple[tuple[float, float], ...]
    decimals: tuple[int, ...]
    ordered_ma: bool = False

    def __post_init__(self):
        b = np.asarray(self.bounds, dtype=float)
        if b.ndim != 2 or b.shape[1] != 2 or not np.isfinite(b).all() or np.any(b[:,0] >= b[:,1]):
            raise ValueError('Invalid bounds')
        if len(self.decimals) != len(b) or any(not isinstance(d,int) or d<0 for d in self.decimals):
            raise ValueError('Invalid precision')

    @property
    def dim(self): return len(self.bounds)
    @property
    def lower(self): return np.array(self.bounds)[:,0]
    @property
    def upper(self): return np.array(self.bounds)[:,1]

    def canonical(self, x):
        a = np.asarray(x, dtype=float)
        if a.shape != (self.dim,) or not np.isfinite(a).all() or np.any(a < self.lower) or np.any(a > self.upper):
            raise ValueError('Invalid coordinates')
        p = tuple(round(float(v), d) for v,d in zip(a,self.decimals))
        if np.any(np.array(p)<self.lower) or np.any(np.array(p)>self.upper):
            raise ValueError('Rounded point outside domain')
        if self.ordered_ma and p[0] >= p[1]: raise ValueError('fast must be strictly less than slow')
        return p

    def from_unit(self, u):
        a = np.asarray(u,dtype=float)
        if a.shape != (self.dim,) or not np.isfinite(a).all() or np.any(a<0) or np.any(a>1):
            raise ValueError('Invalid unit coordinates')
        return self.canonical(self.lower + a*(self.upper-self.lower))

    def scale(self, x):
        return (np.asarray(x,dtype=float)-self.lower)/(self.upper-self.lower)

STRATEGY = Domain(((5,50),(20,100),(50,75)),(0,0,2),True)
BRANIN = Domain(((-5,10),(0,15)),(12,12))
