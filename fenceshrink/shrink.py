"""FenceShrink: shrink a two-hidden-layer ReLU controller exactly, using a region it never leaves (the fence)."""
import time
import numpy as np
from scipy.optimize import linprog, milp, LinearConstraint, Bounds

relu = lambda z: np.maximum(z, 0)

def lpmax(c,H,h):
    r=linprog(-c,A_ub=H,b_ub=h,bounds=(None,None),method="highs"); return -r.fun if r.status==0 else np.inf

def net(P,z): W1,b1,W2,b2,W3,b3=P; return relu(relu(z@W1.T+b1)@W2.T+b2)@W3.T+b3

def sample(H,h,k,r):
    out=[];n=H.shape[1];c=0
    while c<k: z=r.uniform(-1,1,(200000,n)); z=z[(z@H.T<=h).all(1)]; out.append(z); c+=len(z)
    z=np.concatenate(out)[:k]; return np.vstack([z,z/np.maximum((z@H.T/h).max(1),1e-9)[:,None]*(1-1e-12)])   # interior + edge points

def status(P,H,h,S,tol=1e-6,tl=5.,info=None):
    """-1 always off, 1 always on, 0 other. Layer 1: LP. Layer 2: exact MILP, accepted only on the solver's PROVEN bound.
    An 'infeasible' answer is never evidence: every model contains the states of the fence, so it signals a numerical failure and the neuron is kept."""
    W1,b1,W2,b2,_,_=P; n=H.shape[1]; w1,w2=len(b1),len(b2); info={} if info is None else info; info.update(bad=0,dropped=0)
    hi=np.array([lpmax(W1[i],H,h)+b1[i] for i in range(w1)]); lo=np.array([-lpmax(-W1[i],H,h)+b1[i] for i in range(w1)])
    Y1=S@W1.T+b1; ok1=np.isfinite(hi)&np.isfinite(lo)&(Y1.max(0)<=hi+1e-6)&(Y1.min(0)>=lo-1e-6); rad=np.abs(W1).sum(1); hi=np.where(ok1,hi+1e-7,b1+rad); lo=np.where(ok1,lo-1e-7,b1-rad); info["bad"]+=int((~ok1).sum())   # fall back to safe box bounds
    s1=np.where(hi<=-tol,-1,np.where(lo>=tol,1,0)); u=np.where((s1==0)&(hi>0)&(lo<0))[0]; on=(s1==1)|((s1==0)&(lo>=0)); k=len(u)
    z2=relu(Y1)@W2.T+b2; smin,smax=z2.min(0),z2.max(0); s2=np.zeros(w2,int); unk=0
    I,Z=np.eye(k),np.zeros((k,k)); L,U=lo[u],hi[u]
    A=np.vstack([np.hstack([H,np.zeros((len(h),2*k))]),np.hstack([W1[u],-I,Z]),np.hstack([-W1[u],I,np.diag(-L)]),np.hstack([np.zeros((k,n)),I,np.diag(-U)])])
    ub=np.r_[h,-b1[u],b1[u]-L,np.zeros(k)]; bd=Bounds(np.r_[-np.ones(n),np.zeros(2*k)],np.r_[np.ones(n),U,np.ones(k)]); near=(s1==0)&(hi<=0)
    slack=1e-7*np.abs(W2[:,near]).sum(1)
    for j in range(w2):
        if smin[j]<0<smax[j]: continue
        sg=1 if smax[j]<=0 else -1; c=-sg*np.r_[W2[j,on]@W1[on],W2[j,u],np.zeros(k)]; c0=sg*(W2[j,on]@b1[on]+b2[j])+slack[j]; seen=(sg*z2[:,j]).max(); good=False
        for integ in (np.zeros(n+2*k),np.r_[np.zeros(n+k),np.ones(k)]):
            for pre in (True,False):
                r=milp(c,constraints=LinearConstraint(A,-np.inf,ub),integrality=integ,bounds=bd,options=dict(time_limit=tl,presolve=pre,mip_rel_gap=1e-6))
                if r.status in (0,1): break
                info["bad"]+=1
            if r.status not in (0,1): continue
            bound=(-r.fun if (not integ.any() and r.status==0) else (-r.mip_dual_bound if r.mip_dual_bound is not None else np.inf))+c0
            if bound<seen-1e-6: info["bad"]+=1; continue        # contradicts a simulated state: numerical failure
            if bound<=-tol: good=True; break
            if integ.any() or (r.status==0 and False): break
        s2[j]=-sg if good else 0; unk+=not good
    return s1,s2,unk

def reduce_net(P,s1,s2):
    """exact on the region: drop always-off units, fold always-on units into at most n (layer 1) or 1 (layer 2)"""
    W1,b1,W2,b2,W3,b3=P; n=W1.shape[1]; k=s2>=0; W2k,b2k,W3k,s2k=W2[k],b2[k].copy(),W3[:,k],s2[k]
    u,o=s1==0,s1==1; R1,c1,A,c2=W1[u],b1[u],W2k[:,u],b2k
    if o.sum()>n: M=W2k[:,o]@W1[o]; R1=np.vstack([R1,np.eye(n)]); c1=np.r_[c1,np.ones(n)]; A=np.hstack([A,M]); c2=c2+W2k[:,o]@b1[o]-M.sum(1)   # z>=-1
    elif o.any(): R1=np.vstack([R1,W1[o]]); c1=np.r_[c1,b1[o]]; A=np.hstack([A,W2k[:,o]])
    u,o=s2k==0,s2k==1; R2,d2,R3,d3=A[u],c2[u],W3k[:,u],b3.copy()
    if o.sum()>1:
        M=W3k[:,o]@A[o]; mb=W3k[:,o]@c2[o]; top=relu(np.abs(R1).sum(1)+c1); sh=1+np.abs(mb)+np.abs(M)@top
        R2=np.vstack([R2,M]); d2=np.r_[d2,mb+sh]; R3=np.hstack([R3,np.eye(1)]); d3=d3-sh
    elif o.any(): R2=np.vstack([R2,A[o]]); d2=np.r_[d2,c2[o]]; R3=np.hstack([R3,W3k[:,o]])
    return [R1,c1,R2,d2,R3,d3]

def shrink(P, H, h, samples=20000, seed=0, time_limit=3.):
    """P=[W1,b1,W2,b2,W3,b3] (one output); fence {z : H z <= h} inside [-1,1]^n. Returns the smaller network and a report."""
    t = time.time(); S = sample(H, h, samples, np.random.default_rng(seed))
    s1, s2, unsettled = status(P, H, h, S, tl=time_limit); Q = reduce_net(P, s1, s2)
    return Q, dict(before=len(P[1]) + len(P[3]), after=len(Q[1]) + len(Q[3]), always_off=int((s1 == -1).sum() + (s2 == -1).sum()),
                   always_on=int((s1 == 1).sum() + (s2 == 1).sum()), unsettled=int(unsettled), seconds=time.time() - t)
