
import os,sys,pickle,json,time
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
os.environ["XLA_FLAGS"]="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/fence_lib.py").read())
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64",True)
REGS=pickle.load(open(W+"/regs.pkl","rb"))
# Learned policy: no linear target. Cost over a horizon on the plant model: state cost + ABSOLUTE control effort (fuel) + penalty for leaving the fence or |u|>1.
def learn(p,REG,w,seed,arm="none",reg=0.,steps=3000,bs=256,T=40,lr0=2e-3,fuel=.3):
    n=p["n"]; H,h=REG["fence"]; r=np.random.default_rng([seed,w,n,7]); P=[]
    for i,o in [(n,w),(w,w),(w,1)]: b=1/np.sqrt(i); P+=[r.uniform(-b,b,(o,i)),r.uniform(-b,b,o)]
    P=[jnp.array(q) for q in P]; A,B=jnp.array(p["A"]),jnp.array(p["B"]); G=[jnp.array(g) for g in p["G"]]; Hs,hs=jnp.array(H),jnp.array(h)
    dw=sum(jnp.abs(Hs@g) for g in G) if G else 0.; S=sample(H,h,40000,np.random.default_rng(5)); K=jnp.array(p["K"])
    SR=S if arm in("none","fence") else np.random.default_rng(6).uniform(-1,1,(80000,n))
    def net_(P,z):
        a=z@P[0].T+P[1]; b=jax.nn.relu(a)@P[2].T+P[3]; return (jax.nn.relu(b)@P[4].T+P[5])[:,0],a,b
    q=jnp.array([1.]+[.2]*(n-1))
    if p["name"]=="cartpole": q=jnp.array([1.,.1,1.,.1])
    if p["name"]=="pitch": q=jnp.array([.1,.2,1.])
    def warm(P,z): return ((net_(P,z)[0]-z@K)**2).mean()
    def loss(P,z,zr,d,k):
        J=0.; x=z
        def body(x,dt):
            u,_,_=net_(P,x); xn=x@A.T+jnp.clip(u,-1,1)[:,None]*B+sum(dt[i][:,None]*g for i,g in enumerate(G)) if G else x@A.T+jnp.clip(u,-1,1)[:,None]*B
            nom=x@A.T+u[:,None]*B
            v=jax.nn.relu(nom@Hs.T+dw-hs*(1-.02)).max(1); s=jax.nn.relu(jnp.abs(u)-.97)
            return xn,((xn**2*q).sum(1)+fuel*jnp.sqrt(u*u+1e-4)).mean()+30*(v+10*v*v).mean()+10*s.mean()+20*v.max()*.1
        _,js=jax.lax.scan(body,x,d); J=js.mean()
        _,a,b=net_(P,zr); f=lambda c: jnp.minimum(jax.nn.relu(c).mean(0),jax.nn.relu(-c).mean(0)).sum()
        return J+k*(f(a)+f(b))
    gw=jax.grad(warm); gl=jax.grad(loss)
    @jax.jit
    def upd(P,m,v,t,z,zr,d,k,wm):
        g=jax.lax.cond(wm,lambda _:gw(P,z),lambda _:gl(P,z,zr,d,k),0); nrm=jnp.sqrt(sum((x**2).sum() for x in g)); g=[x*jnp.minimum(1,1/nrm) for x in g]
        lr=lr0*.5*(1+jnp.cos(jnp.pi*t/steps))+2e-5
        m=[.9*a+.1*b for a,b in zip(m,g)]; v=[.999*a+.001*b*b for a,b in zip(v,g)]
        return [a-lr*(b/(1-.9**t))/(jnp.sqrt(c/(1-.999**t))+1e-8) for a,b,c in zip(P,m,v)],m,v
    m=[0*x for x in P]; v=[0*x for x in P]; pol=[]
    for t in range(1,steps+1):
        z=S[r.integers(0,len(S),bs)]; zr=SR[r.integers(0,len(SR),512)]; d=r.choice([-1.,1.],(T,max(1,len(G)),bs))*r.uniform(0,1,(1,1,bs))
        P,m,v=upd(P,m,v,float(t),z,zr,d,reg*min(1,t/(steps*.5)),t<=200)
    return [np.array(x) for x in P]
def cost(P,p,REG,q0=None,T=300,fuel=.3):
    n=p["n"]; x=sample(*REG["fence"],1000,np.random.default_rng(77)); q=np.array({"cartpole":[1.,.1,1.,.1],"pitch":[.1,.2,1.]}.get(p["name"],[1.]+[.2]*(n-1))); r=np.random.default_rng(78); c=0; out=0
    for _ in range(T):
        u=net(P,x)[:,0] if P is not None else x@p["K"]; c+=((x**2)@q+fuel*np.abs(u)).mean(); x=p["f"](x*p["lim"],u*p["um"],r.uniform(-1,1,len(x)))/p["lim"]; out=max(out,(x@REG["fence"][0].T-REG["fence"][1]).max())
    return c/T,out
def curvature(P,REG):
    z=sample(*REG["fence"],20000,np.random.default_rng(55)); y=net(P,z)[:,0]; M=np.c_[z,np.ones(len(z))]; f=M@np.linalg.lstsq(M,y,rcond=None)[0]; return float(1-((y-f)**2).sum()/((y-y.mean())**2).sum()),float(np.abs(y-f).max())
# direct proof on the network: every next state stays inside the fence (worst disturbance) and |u|<=1, for all states in the fence
def prove_safe(P,p,H,h,limit=120.):
    n=p["n"]; g=H@p["B"]; HA=H@p["A"]; dw=support(H,p,0.); rhs=h-dw; C=np.zeros((1,n)); R=np.ones((1,n)); t=time.time(); boxes=0; aH=np.abs(H); Z=np.zeros(n)
    while len(C):
        nc,nr=[],[]
        for c,r in zip(np.array_split(C,max(1,len(C)//300)),np.array_split(R,max(1,len(C)//300))):
            if time.time()-t>limit: return None,time.time()-t,boxes
            k=(c@H.T-r@aH.T<=h+1e-9).all(1); c,r=c[k],r[k]
            if not len(c): continue
            boxes+=len(c); u,X=bounds_lin(P,c,r); (lo,kl,Xl),(hi,ku,Xu)=u,X
            # next-state bound for each side i: HA_i z + g_i u, with u replaced by its linear upper/lower bound
            Q=HA[None]+np.where(g[None,:,None]>0,g[None,:,None]*Xu[:,None],g[None,:,None]*Xl[:,None]); k0=np.where(g[None]>0,g[None]*ku[:,None],g[None]*kl[:,None])
            top=(Q*c[:,None]).sum(2)+(np.abs(Q)*r[:,None]).sum(2)+k0
            # inside a fence cell each row may also use z's own fence rows: subtract multiplier 1*(H_i z<=h_i) when helpful
            Q2=Q-H[None]*.9; top2=(Q2*c[:,None]).sum(2)+(np.abs(Q2)*r[:,None]).sum(2)+k0+.9*h
            bad=(np.minimum(top,top2)>rhs-1e-9).any(1)|(hi>1)|(lo<-1)
            if not bad.any(): continue
            c,r=c[bad],r[bad]; y=net(P,c)[:,0]; ins=(c@H.T<=h).all(1); viol=((c@HA.T+y[:,None]*g>rhs).any(1)|(np.abs(y)>1))&ins
            if viol.any(): return False,time.time()-t,boxes
            j=np.argmax(r,1); i=np.arange(len(c)); r2=r.copy(); r2[i,j]/=2
            for s in (-1,1): c2=c.copy(); c2[i,j]+=s*r2[i,j]; nc.append(c2); nr.append(r2)
        C,R=(np.concatenate(nc),np.concatenate(nr)) if nc else (C[:0],R[:0])
        if len(C)>3000000: return None,time.time()-t,boxes
    return True,time.time()-t,boxes
def bounds_lin(P,c,r):
    n=c.shape[1]; W1,b1,W2,b2,W3,b3=P; m=c@W1.T+b1; q=r@np.abs(W1).T; su,iu,sl=relax(m-q,m+q); p2,n2=relu(W2),-relu(-W2)
    def lin(Cp,Cn,k,hi):
        a,b=(su,sl) if hi else (sl,su); X=(Cp*a[:,None]+Cn*b[:,None]); k=k+((Cp if hi else Cn)*iu[:,None]).sum(2)+X@b1; return X@W1,k
    X,k=lin(p2[None],n2[None],b2[None],True); U=(X*c[:,None]).sum(2)+(np.abs(X)*r[:,None]).sum(2)+k
    X,k=lin(p2[None],n2[None],b2[None],False); L=(X*c[:,None]).sum(2)-(np.abs(X)*r[:,None]).sum(2)+k
    tu,ju,tl=relax(L,U); w3=W3[0]; pp,nn=relu(w3),-relu(-w3); out=[]
    for hi in (True,False):
        a,b=(tu,tl) if hi else (tl,tu); Y=pp*a+nn*b; k=((pp if hi else nn)*ju).sum(1)+Y@b2+b3[0]; Q=Y@W2
        X,k=lin(relu(Q)[:,None],-relu(-Q)[:,None],k[:,None],hi); X=X[:,0]; k=k[:,0]
        out.append(((X*c).sum(1)+(1 if hi else -1)*(np.abs(X)*r).sum(1)+k,k,X))
    return out[1],out[0]
def bbox(REG):
    H,h=REG["fence"]; n=H.shape[1]; I=np.eye(n); return np.vstack([I,-I]),np.array([lpmax(v,H,h) for v in np.vstack([I,-I])])
