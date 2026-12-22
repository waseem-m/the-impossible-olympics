"""Paired inference helpers for experiments with repeated practice seeds and common starts."""
import numpy as np


def weighted(table,rows,columns):
    """Mean over matched seeds and starts. Keep paired courses inside the cell mean."""
    return np.einsum("bs,dsk,bk->bd",rows,table,columns,optimize=True)/(table.shape[1]*table.shape[2])


def intervals(effects,draws,seed,tail):
    """Return crossed bootstrap means and bounds for several predeclared contrasts.

    Effects have axes [contrast, independent training set, reset key].
    The training row and reset multiplicities for a draw apply to all policies.
    """
    table = np.asarray(effects,dtype=np.float64)
    assert table.ndim==3 and min(table.shape)>0 and np.isfinite(table).all()
    assert 0.<tail<.5 and draws>0
    _,n,k = table.shape
    rng = np.random.default_rng(seed)
    values = []
    for start in range(0,draws,256):
        batch = min(draws-start,256)
        rows = rng.multinomial(n,np.full(n,1./n),size=batch)
        columns = rng.multinomial(k,np.full(k,1./k),size=batch)
        values.append(weighted(table,rows,columns))
    lo,hi = np.quantile(np.concatenate(values,axis=0),[tail,1.-tail],axis=0)
    return [dict(estimate=m,lower=l,upper=u) for m,l,u in zip(table.mean((1,2)),lo,hi,strict=True)]
