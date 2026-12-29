
import numpy as np, itertools, time
relu=lambda z:np.maximum(z,0)
def combos(m,k):
    return np.fromiter(itertools.chain.from_iterable(itertools.combinations(range(m),k)),dtype=np.int32).reshape(-1,k)
def verts(E,e,H,h,tol=1e-9):
    """all points inside {Hx<=h} where n of the planes {Ex=e} and {Hx=h} meet"""
    n=H.shape[1]; A=np.vstack([E,H]); c=np.concatenate([e,h]); s=np.linalg.norm(A,axis=1); A=A/s[:,None]; c=c/s
    I=combos(len(A),n); out=[]
    for q in np.array_split(I,max(1,len(I)//200000)):
        M=A[q]; d=np.linalg.det(M); q=q[np.abs(d)>1e-9]
        if len(q)==0: continue
        x=np.linalg.solve(A[q],c[q][...,None])[...,0]
        out.append(x[(x@H.T<=h+tol).all(1)])
    return np.concatenate(out)
def box(n,r=1.): return np.vstack([np.eye(n),-np.eye(n)]),np.full(2*n,float(r))
def prune(H,h):
    V=verts(H[:0],h[:0],H,h); keep=(np.abs(V@H.T-h)<1e-7).sum(0)>=1
    return H[keep],h[keep],V[(V@H.T<=h+1e-9).all(1)]
# ---- plants, all in scaled states z=x/limit and scaled control v=u/umax: z+ = A z + B v + sum_j d_j G_j, |d_j|<=1 ----
def plant(name):
    if name=="cruise":   # gap error, relative speed, own acceleration (0.5 s lag); lead car may brake/accelerate up to 0.5 m/s2
        dt=.1; lim=np.array([20.,6.,3.]); um=3.; A=np.array([[1,dt,0],[0,1,-dt],[0,0,1-2*dt]]); B=np.array([0,0,2*dt]); G=[np.array([0,dt*.5,0])]
        f=lambda x,u,w: x@A.T+u[:,None]*B+w[:,None]*np.array([0,dt*.5,0])
        Q=np.diag([1/lim[0]**2,1/lim[1]**2,.1/lim[2]**2]); R=.5/um**2
    if name=="pendulum": # angle from upright, angular speed; l=0.5 m, m=0.5 kg, damping 0.1
        dt=.02; lim=np.array([.5,2.]); um=3.; g,l,m,b=9.81,.5,.5,.1; J=m*l*l
        A=np.array([[1,dt],[dt*g/l,1-dt*b/J]]); B=np.array([0,dt/J]); th=np.linspace(-.5,.5,20001)
        G=[np.array([0,dt*g/l*(np.abs(np.sin(th)-th).max()+1e-4)])]
        f=lambda x,u,w: np.stack([x[:,0]+dt*x[:,1],x[:,1]+dt*(g/l*np.sin(x[:,0])+(u-b*x[:,1])/J)],1)
        Q=np.diag(1/lim**2); R=.5/um**2
    if name=="cartpole": # position, speed, angle, angular speed; standard 1 kg cart, 0.1 kg pole, 0.5 m half-length
        dt=.02; lim=np.array([2.4,3.,.21,2.]); um=10.; g,mp,mt,l=9.8,.1,1.1,.5
        def acc(x,u):
            s,c=np.sin(x[:,2]),np.cos(x[:,2]); t=(u+mp*l*x[:,3]**2*s)/mt; ta=(g*s-c*t)/(l*(4/3-mp*c*c/mt)); return t-mp*l*ta*c/mt,ta
        def f(x,u,w): xa,ta=acc(x,u); return np.stack([x[:,0]+dt*x[:,1],x[:,1]+dt*xa,x[:,2]+dt*x[:,3],x[:,3]+dt*ta],1)
        D0=l*(4/3-mp/mt); a0,b0=g/D0,-1/(mt*D0); xa0,xb0=-mp*l*a0/mt,1/mt-mp*l*b0/mt
        A=np.eye(4)+dt*np.array([[0,1,0,0],[0,0,xa0,0],[0,0,0,1],[0,0,a0,0]]); B=dt*np.array([0,xb0,0,b0])
        t=np.linspace(-.21,.21,20001); s,c=np.sin(t),np.cos(t); D=l*(4/3-mp*c*c/mt)
        al,be,ga=g*s/D,-c/(mt*D),-c*mp*l*s/(mt*D)     # angular accel = al + be*u + ga*w^2 ; the 3 gaps to linear are functions of angle only
        r4=(np.abs(al-a0*t)+np.abs(be-b0)*um+np.abs(ga)*4).max()+1e-3
        k=-mp*l*c/mt; r2=(np.abs(k*al-xa0*t)+np.abs(1/mt+k*be-xb0)*um+np.abs(mp*l*s/mt+k*ga)*4).max()+1e-3
        G=[np.array([0,dt*r2,0,0]),np.array([0,0,0,dt*r4])]; Q=np.diag([.5,.1,1,.1]/lim**2); R=.5/um**2
    if name=="lane":     # sideways offset, heading, steering angle (0.2 s lag); 20 m/s, 2.7 m wheelbase
        dt=.05; lim=np.array([1.5,.3,.15]); um=.15; v,Lw=20.,2.7
        A=np.array([[1,dt*v,0],[0,1,dt*v/Lw],[0,0,1-5*dt]]); B=np.array([0,0,5*dt]); G=[np.array([dt*v*(.3-np.sin(.3)),0,0]),np.array([0,dt*v/Lw*(np.tan(.15)-.15),0])]
        f=lambda x,u,w: np.stack([x[:,0]+dt*v*np.sin(x[:,1]),x[:,1]+dt*v/Lw*np.tan(x[:,2]),x[:,2]+5*dt*(u-x[:,2])],1); Q=np.diag([1,.3,.1]/lim**2); R=.5/um**2
    if name=="drone":    # height error, climb speed, thrust acceleration (0.1 s lag); wind up to 0.5 m/s2
        dt=.02; lim=np.array([2.,2.,4.]); um=4.; A=np.array([[1,dt,0],[0,1,dt],[0,0,1-10*dt]]); B=np.array([0,0,10*dt]); G=[np.array([0,dt*.5,0])]
        f=lambda x,u,w: x@A.T+u[:,None]*B+w[:,None]*np.array([0,dt*.5,0]); Q=np.diag([1,.3,.1]/lim**2); R=.5/um**2
    if name=="pitch":    # aircraft angle of attack, pitch rate, pitch angle; textbook linear airliner model, elevator control
        dt=.05; lim=np.array([.3,.01,.35]); um=.4; A=np.eye(3)+dt*np.array([[-.313,56.7,0],[-.0139,-.426,0],[0,56.7,0]]); B=dt*np.array([.232,.0203,0]); G=[]
        f=lambda x,u,w: x@A.T+u[:,None]*B; Q=np.diag([.1,.3,1]/lim**2); R=.5/um**2
    P=Q.copy()
    for _ in range(20000): K=-(B@P@A)/(R+B@P@B); P=Q+A.T@P@A+np.outer(A.T@P@B,K)
    n=len(lim); Az=A*lim/lim[:,None]; Bz=B*um/lim; Kz=K*lim/um; Gz=[q/lim for q in G]
    return dict(name=name,n=n,lim=lim,um=um,A=Az,B=Bz,K=Kz,G=Gz,f=f)
EPS=.1   # allowed control error of the trained network, as share of full control
def support(H,p,eps=EPS): return sum(np.abs(H@g) for g in p["G"])+np.abs(H@p["B"])*eps
def is_inv(H,h,p): 
    V=prune(H,h)[2]; return ((V@(p["A"]+np.outer(p["B"],p["K"])).T@H.T).max(0)+support(H,p)-h).max()
def fence(p,itmax=400):
    """largest polytope inside the limits that the linear loop + worst-case error, disturbance and nonlinearity never leaves"""
    Ac=p["A"]+np.outer(p["B"],p["K"]); H,h=box(p["n"]); H=np.vstack([H,p["K"],-p["K"]]); h=np.r_[h,.9,.9]; H,h,V=prune(H,h)
    for it in range(itmax):
        Hn=H@Ac; hn=h-support(H,p); viol=(V@Hn.T).max(0)-hn>1e-9
        if not viol.any(): return H,h,V,it
        H=np.vstack([H,Hn[viol]]); h=np.r_[h,hn[viol]]
        if (h<=0).any(): return None
        H,h,V=prune(H,h)
    return None

from scipy.optimize import linprog
def lpmax(c,H,h):
    r=linprog(-c,A_ub=H,b_ub=h,bounds=(None,None),method="highs"); return -r.fun if r.status==0 else np.inf
def prune_lp(H,h):
    keep=list(range(len(h)))
    for i in range(len(h)-1,-1,-1):
        o=[j for j in keep if j!=i]
        if lpmax(H[i],H[o],h[o])<=h[i]+1e-9: keep=o
    return H[keep],h[keep]
def fence_lp(p,T=2000,eps=EPS,size=1.):
    Ac=p["A"]+np.outer(p["B"],p["K"]); H0,h0=box(p["n"],size); H0=np.vstack([H0,p["K"],-p["K"]]); h0=np.r_[h0,.9,.9]
    H,h=prune_lp(H0,h0); R,r=H0.copy(),h0.copy()
    for t in range(T):
        r=r-support(R,p,eps); R=R@Ac
        if (r<=0).any(): return None
        new=[i for i in range(len(r)) if lpmax(R[i],H,h)>r[i]+1e-9]
        if not new:
            m=inv_margin(H,h,p,eps)
            if m<=1e-8: return H,h,t,m
            continue
        H,h=prune_lp(np.vstack([H,R[new]]),np.r_[h,r[new]])
    return None
def inv_margin(H,h,p,eps=EPS):   # <=0 means proven: worst case after one step never crosses any side
    Ac=p["A"]+np.outer(p["B"],p["K"]); s=support(H,p,eps); return max(lpmax(H[i]@Ac,H,h)+s[i]-h[i] for i in range(len(h)))

from scipy.optimize import milp, LinearConstraint, Bounds
def target(p,z): return np.clip(z@p["K"],-1,1)[:,None]
def train(p,w,seed,steps=8000,bs=512,lr0=2e-3,reg=0.,region=None):
    n=p["n"]; r=np.random.default_rng([seed,w,n]); P=[]
    for i,o in [(n,w),(w,w),(w,1)]: b=1/np.sqrt(i); P+=[r.uniform(-b,b,(o,i)),r.uniform(-b,b,o)]
    m=[0*q for q in P]; v=[0*q for q in P]
    for t in range(1,steps+1):
        z=r.uniform(-1,1,(bs,n)); W1,b1,W2,b2,W3,b3=P
        z1=z@W1.T+b1; h1=relu(z1); z2=h1@W2.T+b2; h2=relu(z2); e=(h2@W3.T+b3-target(p,z))*2/bs
        g2=(e@W3)*(z2>0); g1=(g2@W2)*(z1>0)
        G=[g1.T@z,g1.sum(0),g2.T@h1,g2.sum(0),e.T@h2,e.sum(0)]
        if reg: extra(P,G,z,z1,h1,z2,reg,region)
        lr=lr0*.5*(1+np.cos(np.pi*t/steps))+1e-5
        for k in range(6):
            m[k]=.9*m[k]+.1*G[k]; v[k]=.999*v[k]+.001*G[k]**2; P[k]=P[k]-lr*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1e-8)
    return P
def net(P,z): W1,b1,W2,b2,W3,b3=P; return relu(relu(z@W1.T+b1)@W2.T+b2)@W3.T+b3
def sample(H,h,k,r):
    out=[];n=H.shape[1];c=0
    while c<k: z=r.uniform(-1,1,(200000,n)); z=z[(z@H.T<=h).all(1)]; out.append(z); c+=len(z)
    z=np.concatenate(out)[:k]; return np.vstack([z,z/np.maximum((z@H.T/h).max(1),1e-9)[:,None]*(1-1e-12)])   # interior + edge points
def status(P,H,h,S,tol=1e-6,tl=5.):
    """-1 always off, 1 always on, 0 other; layer 1 by LP, layer 2 by LP relaxation then exact MILP. Unproven counts as 0."""
    W1,b1,W2,b2,_,_=P; n=H.shape[1]; w1,w2=len(b1),len(b2)
    hi=np.array([lpmax(W1[i],H,h)+b1[i] for i in range(w1)]); lo=np.array([-lpmax(-W1[i],H,h)+b1[i] for i in range(w1)])
    s1=np.where(hi<=-tol,-1,np.where(lo>=tol,1,0)); u=np.where(s1==0)[0]; o=s1==1; k=len(u)
    z2=relu(S@W1.T+b1)@W2.T+b2; smin,smax=z2.min(0),z2.max(0); s2=np.zeros(w2,int); unk=0
    # variables: x, y (unstable layer-1 outputs), d (binaries)
    I,Z=np.eye(k),np.zeros((k,k)); L,U=lo[u],hi[u]
    A=np.vstack([np.hstack([H,np.zeros((len(h),2*k))]),np.hstack([W1[u],-I,Z]),np.hstack([-W1[u],I,np.diag(-L)]),np.hstack([np.zeros((k,n)),I,np.diag(-U)])])
    ub=np.r_[h,-b1[u],b1[u]-L,np.zeros(k)]; bd=Bounds(np.r_[-np.ones(n),np.zeros(2*k)],np.r_[np.ones(n),U,np.ones(k)])
    for j in range(w2):
        if smin[j]<0<smax[j]: continue
        sg=1 if smax[j]<=0 else -1    # want: max of sg*z2 <= -tol
        c=-sg*np.r_[W2[j,o]@W1[o],W2[j,u],np.zeros(k)]; c0=sg*(W2[j,o]@b1[o]+b2[j]); ok=False
        r=milp(c,constraints=LinearConstraint(A,-np.inf,ub),integrality=np.zeros(n+2*k),bounds=bd,options=dict(time_limit=tl))
        ok=r.status==0 and -r.fun+c0<=-tol
        if not ok:
            r=milp(0*c,constraints=LinearConstraint(np.vstack([A,c]),-np.inf,np.r_[ub,c0+tol]),integrality=np.r_[np.zeros(n+k),np.ones(k)],bounds=bd,options=dict(time_limit=tl))
            ok=r.status==2
        s2[j]=-sg if ok else 0; unk+=not ok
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
def relax(l,u):
    on,off=l>=0,u<=0; un=~(on|off); d=np.where(un,u-l,1.); su=np.where(on,1.,np.where(un,u/d,0.)); iu=np.where(un,-u*l/d,0.); sl=np.where(on|(un&(u>-l)),1.,0.); return su,iu,sl
def crown(P,K,c,r):
    W1,b1,W2,b2,W3,b3=P; m=c@W1.T+b1; q=r@np.abs(W1).T; su,iu,sl=relax(m-q,m+q); p2,n2=relu(W2),-relu(-W2)
    def lin(Cp,Cn,k,hi):   # bound Cp,Cn (pos,neg parts, batch x rows x w1) through layer 1
        a,b=(su,sl) if hi else (sl,su); X=(Cp*a[:,None]+Cn*b[:,None]); k=k+((Cp if hi else Cn)*iu[:,None]).sum(2)+X@b1; return X@W1,k
    X,k=lin(p2[None],n2[None],b2[None],True); U=(X*c[:,None]).sum(2)+(np.abs(X)*r[:,None]).sum(2)+k
    X,k=lin(p2[None],n2[None],b2[None],False); L=(X*c[:,None]).sum(2)-(np.abs(X)*r[:,None]).sum(2)+k
    tu,ju,tl=relax(L,U); w3=W3[0]; pp,nn=relu(w3),-relu(-w3); out=[]
    for hi in (True,False):
        a,b=(tu,tl) if hi else (tl,tu); Y=pp*a+nn*b; k=((pp if hi else nn)*ju).sum(1)+Y@b2+b3[0]; Q=Y@W2
        X,k=lin(relu(Q)[:,None],-relu(-Q)[:,None],k[:,None],hi); X=X[:,0]-K; k=k[:,0]
        out.append(((X*c).sum(1)+(1 if hi else -1)*(np.abs(X)*r).sum(1)+k,X))
    return out[1],out[0]
def prove(P,p,H,h,eps=EPS,limit=60.):
    """prove |network - K z| <= eps on the whole fence by branch and bound; returns verdict, seconds, boxes"""
    n=p["n"]; K=p["K"]; C=np.zeros((1,n)); R=np.ones((1,n)); t=time.time(); boxes=0; aH=np.abs(H)
    while len(C):
        nc,nr=[],[]
        for c,r in zip(np.array_split(C,max(1,len(C)//500)),np.array_split(R,max(1,len(C)//500))):
            if time.time()-t>limit: return None,time.time()-t,boxes
            k=(c@H.T-r@aH.T<=h+1e-9).all(1); c,r=c[k],r[k]
            if not len(c): continue
            boxes+=len(c); (lo,X1),(hi,X2)=crown(P,K,c,r); bad=(lo<-eps)|(hi>eps)
            if not bad.any(): continue
            c,r=c[bad],r[bad]; g=np.abs(net(P,c)[:,0]-c@K)>eps
            if (g&(c@H.T<=h).all(1)).any(): return False,time.time()-t,boxes
            j=np.argmax(r,1); i=np.arange(len(c)); r2=r.copy(); r2[i,j]/=2
            for s in (-1,1): c2=c.copy(); c2[i,j]+=s*r2[i,j]; nc.append(c2); nr.append(r2)
        C,R=(np.concatenate(nc),np.concatenate(nr)) if nc else (C[:0],R[:0])
    return True,time.time()-t,boxes
def regions(p):
    H,h,_,m=fence_lp(p); T=fence_lp(p,size=.5)     # tight fence: same method with half the limits
    return dict(full=box(p["n"]),fence=(H,h),tight=T and T[:2]),dict(margin=m,margin_tight=T and T[3],rows=len(h))
def study(name,w,seed,REG,reg=0.,region=None,want=("full","fence","tight"),keep=False,cheap=False):
    p=plant(name); t=time.time(); P=train(p,w,seed,reg=reg,region=None if region is None else REG[region]); r=np.random.default_rng(99); out=dict(system=name,width=w,seed=seed,reg=reg,region=region,t_train=time.time()-t)
    z=r.uniform(-1,1,(50000,p["n"])); out["rmse"]=float(np.sqrt(((net(P,z)-target(p,z))**2).mean())); HF,hf=REG["fence"]
    v,s,b=prove(P,p,HF,hf); out.update(orig_proven=v,orig_s=s,orig_boxes=b); nets={"orig":P}
    for k in want:
        H,h=REG[k]; S=sample(H,h,50000,r); t=time.time(); s1,s2,unk=status(P,H,h,S); Q=reduce_net(P,s1,s2)
        out.update({k+"_off":int((s1==-1).sum()+(s2==-1).sum()),k+"_on":int((s1==1).sum()+(s2==1).sum()),k+"_size":len(Q[1])+len(Q[3]),k+"_unk":unk,k+"_t":time.time()-t,k+"_maxdiff":float(np.abs(net(P,S)-net(Q,S)).max())}); nets[k]=Q
        if k=="fence" or (k=="full" and not cheap): v,s,b=prove(Q,p,HF,hf); out.update({k+"_proven":v,k+"_s":s,k+"_boxes":b})
    x=sample(*REG["fence"],500,r); a,b=x.copy(),x.copy(); gap=0; ins=True     # true nonlinear motion, random disturbance
    if "fence" in nets:
        for _ in range(300):
            d=r.uniform(-1,1,len(a)); f=lambda q,N: p["f"](q*p["lim"],net(N,q)[:,0]*p["um"],d)/p["lim"]
            a,b=f(a,P),f(b,nets["fence"]); gap=max(gap,np.abs(a-b).max()); ins&=bool((a@HF.T<=hf+1e-9).all())
        out.update(path_gap=float(gap),path_inside=ins)
    return (out,nets) if keep else out

POOL={}
def extra(P,G,z,z1,h1,z2,reg,region):
    """push each neuron's rarer side to zero on points of the region, so it becomes always-on or always-off there"""
    key=id(region[1])
    if key not in POOL: S=sample(region[0],region[1],60000,np.random.default_rng(5)); POOL[key]=(S,np.random.default_rng(6))
    S,r=POOL[key]; q=S[r.integers(0,len(S),512)]; W1,b1,W2,b2,_,_=P; bs=len(q)
    a=q@W1.T+b1; h=relu(a); c=h@W2.T+b2
    side=lambda u: np.where(relu(u).mean(0)<=relu(-u).mean(0),(u>0)*1.,-1.*(u<0))/bs*reg
    g2=side(c); g1=side(a)+(g2@W2)*(a>0)
    G[0]+=g1.T@q; G[1]+=g1.sum(0); G[2]+=g2.T@h; G[3]+=g2.sum(0)
