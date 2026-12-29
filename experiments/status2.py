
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
