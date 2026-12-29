
import os
exec(open(os.path.dirname(os.path.abspath(__file__))+"/learn_lib.py").read())
exec(open(os.path.dirname(os.path.abspath(__file__))+"/prove2.py").read())
GAIN=json.load(open(os.path.dirname(os.path.abspath(__file__))+'/gain.json')) if os.path.exists(os.path.dirname(os.path.abspath(__file__))+'/gain.json') else {}
def filt(p,REG,R=None):
    """expert: high-gain LQR (cheap control), saturated, then clipped to the controls that keep the next state inside the fence"""
    H,h=REG["fence"]; g=H@p["B"]; HA=H@p["A"]; rhs=h-support(H,p,0.); A,B=p["A"],p["B"]; n=p["n"]
    Q=np.eye(n); R=R or GAIN.get(p['name'],.02); P=Q.copy()
    for _ in range(20000): K=-(B@P@A)/(R+B@P@B); P=Q+A.T@P@A+np.outer(A.T@P@B,K)
    up,dn=g>1e-9,g<-1e-9
    def f(z,m=.05):
        s=(rhs-z@HA.T)
        hi=np.minimum((s[:,up]/g[up]).min(1) if up.any() else 1.,1.)-m; lo=np.maximum((s[:,dn]/g[dn]).max(1) if dn.any() else -1.,-1.)+m
        return np.clip(np.clip(z@K,-.95,.95),lo,np.maximum(lo,hi)),lo,hi
    f.K=K; return f
def distil(p,REG,w,seed,arm="none",reg=0.,steps=12000,bs=768,lr0=3e-3,rounds=3,quiet=True,init=None):
    n=p["n"]; H,h=REG["fence"]; ex=filt(p,REG); r=np.random.default_rng([seed,w,n,11]); P=[]
    for i,o in [(n,w),(w,w),(w,1)]: b=1/np.sqrt(i); P+=[r.uniform(-b,b,(o,i)),r.uniform(-b,b,o)]
    P=[jnp.array(q) for q in P]; S=sample(H,h,100000,np.random.default_rng([5,seed])); Y,LO,HI=ex(S); LO-=.03;HI+=.03     # margin kept: 0.02
    SR=(S if arm in("none","fence") else np.random.default_rng(6).uniform(-1,1,(100000,n)))
    def net_(P,z): a=z@P[0].T+P[1]; b=jax.nn.relu(a)@P[2].T+P[3]; return (jax.nn.relu(b)@P[4].T+P[5])[:,0],a,b
    def loss(P,z,y,lo,hi,zr,k):
        u,_,_=net_(P,z); _,a,b=net_(P,zr); f=lambda c: jnp.minimum(jax.nn.relu(c).mean(0),jax.nn.relu(-c).mean(0)).sum()
        v=jax.nn.relu(u-hi)+jax.nn.relu(lo-u); return ((u-y)**2).mean()+2*v.mean()+20*(v*v).mean()+k*(f(a)+f(b))
    @jax.jit
    def upd(P,m,v,t,z,y,lo,hi,zr,k,lr):
        g=jax.grad(loss)(P,z,y,lo,hi,zr,k); m=[.9*a+.1*b for a,b in zip(m,g)]; v=[.999*a+.001*b*b for a,b in zip(v,g)]
        return [a-lr*(b/(1-.9**t))/(jnp.sqrt(c/(1-.999**t))+1e-8) for a,b,c in zip(P,m,v)],m,v
    m=[0*x for x in P]; v=[0*x for x in P]; hard=np.arange(len(S)); big=S; t=0; HZ,HY,HL,HU=S[:1],Y[:1],LO[:1],HI[:1]
    for rd in range(rounds+1):
        N=steps if rd==0 else steps//2
        for s in range(1,N+1):
            t+=1
            if s%500==0 or t==1:
                u=net([np.array(x) for x in P],S)[:,0]; bad=np.maximum(u-HI,LO-u); hard=np.argsort(-bad)[:3000]
            i=r.integers(0,len(S),bs//2); j=hard[r.integers(0,len(hard),bs//4)]; k=r.integers(0,len(HZ),bs//4)
            z=np.concatenate([S[i],S[j],HZ[k]]); y=np.concatenate([Y[i],Y[j],HY[k]]); lo=np.concatenate([LO[i],LO[j],HL[k]]); hi=np.concatenate([HI[i],HI[j],HU[k]])
            lr=(lr0 if rd==0 else lr0*.3)*.5*(1+np.cos(np.pi*s/N))+2e-5
            P,m,v=upd(P,m,v,float(t),z,y,lo,hi,SR[r.integers(0,len(SR),512)],reg*(min(1,2*s/N) if rd==0 else 1.),lr)
        Q=[np.array(x) for x in P]; res=prove_safe(Q,p,H,h,limit=60.)
        if not quiet: print("   round",rd,res,flush=True)
        if res[0] is not False: break
        # counterexample search: fresh points; keep the worst for the next round
        z=sample(H,h,150000,np.random.default_rng([rd,seed,9])); y,lo,hi=ex(z); lo-=.03;hi+=.03; u=net(Q,z)[:,0]; bad=np.argsort(-np.maximum(u-hi,lo-u))[:4000]
        z=z[bad]; HZ=np.concatenate([HZ,z]); HY=np.concatenate([HY,y[bad]]); HL=np.concatenate([HL,lo[bad]]); HU=np.concatenate([HU,hi[bad]])
    return Q,res,rd
