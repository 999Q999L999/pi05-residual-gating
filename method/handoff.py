"""Local counterfactual supervision in the policy's normalized action coordinates."""
import numpy as np

def select_pair(success, actions, horizon=5, tol=1e-5):
    """success [2,K], normalized common candidates [K,T,D] in identical start frames."""
    ok = np.asarray(success)
    a = np.asarray(actions, dtype=np.float32)
    if ok.ndim!=2 or ok.shape[0]!=2 or not np.isin(ok,[0,1]).all():
        raise ValueError("expected two rows of binary outcomes")
    if a.ndim!=3 or len(a)!=ok.shape[1] or a.shape[1]<horizon or a.shape[2]<2 or not np.isfinite(a).all():
        raise ValueError("invalid action candidates")
    if (ok.sum(1)==0).any():
        return None, "infeasible"
    if ok.all(0).any():
        return None, "shared_solution"
    i,j=np.where(ok[0,:,None].astype(bool)&ok[1,None,:].astype(bool))
    xy=a[:,:horizon,:2].mean(axis=1)
    deltas=xy[j]-xy[i]
    axis=deltas.mean(0)
    length=np.linalg.norm(axis)
    if length<=tol:
        return None, "weak_signal"
    axis/=length
    p=deltas@axis
    if p.min()<=tol:
        return None, "direction_conflict"
    # This is a relaxation of the tested offsets, not proof all intermediate actions succeed.
    return dict(axis=axis,lo=float(p.min()),hi=float(p.max()),pairs=np.stack([i,j],axis=1)), "selected"

def interval_loss(v_left,v_right,axis,lo,hi,mask,xp=np,horizon=5):
    """Batchwise t=1 auxiliary penalty. Use jax.numpy as xp for autodiff."""
    delta=(v_left[:,:horizon,:2]-v_right[:,:horizon,:2]).mean(axis=1)
    d=(delta*axis).sum(axis=-1)
    e=xp.maximum(lo-d,0)**2+xp.maximum(d-hi,0)**2
    return (e*mask).sum()/xp.maximum(mask.sum(),1)
