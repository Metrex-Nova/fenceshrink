import sympy as sp,math
src=open(W+"/learn_lib.py").read(); exec(src[src.index("def bounds_lin"):src.index("def bbox")])
if "relax" not in globals():
    s=open(W+"/fence_lib.py").read(); exec(s[s.index("def relax"):s.index("def ",s.index("def relax")+5)])
class Iv:
    """interval arithmetic on numpy arrays"""
    __array_ufunc__=None
    def __init__(s,a,b): s.a,s.b=a,b
    def _c(o): return o if isinstance(o,Iv) else Iv(float(o),float(o))
    def __add__(s,o): o=Iv._c(o); return Iv(s.a+o.a,s.b+o.b)
    __radd__=__add__
    def __neg__(s): return Iv(-s.b,-s.a)
    def __sub__(s,o): return s+(-Iv._c(o))
    def __rsub__(s,o): return Iv._c(o)+(-s)
    def __mul__(s,o):
        o=Iv._c(o); p=[s.a*o.a,s.a*o.b,s.b*o.a,s.b*o.b]; return Iv(np.minimum(np.minimum(p[0],p[1]),np.minimum(p[2],p[3])),np.maximum(np.maximum(p[0],p[1]),np.maximum(p[2],p[3])))
    __rmul__=__mul__
    def __pow__(s,k):
        k=int(k); lo,hi=s.a**k,s.b**k
        if k%2: return Iv(lo,hi)
        m=np.where((s.a<=0)&(s.b>=0),0.,np.minimum(lo,hi)); return Iv(m,np.maximum(lo,hi))
def isin(v):
    v=Iv._c(v); a,b=v.a,v.b; lo,hi=np.minimum(np.sin(a),np.sin(b)),np.maximum(np.sin(a),np.sin(b)); q=np.floor((b-np.pi/2)/(2*np.pi))*2*np.pi+np.pi/2; hi=np.where(q>=a,1.,hi); q=np.floor((b+np.pi/2)/(2*np.pi))*2*np.pi-np.pi/2; lo=np.where(q>=a,-1.,lo); return Iv(lo,hi)
def icos(v): return isin(Iv._c(v)+math.pi/2) if True else None
def model(b,K=4):
    n=len(INIT[b]); x=sp.symbols(f"x0:{n}"); u=sp.Symbol("u"); f={"B1":[x[1],u*x[1]**2-x[0]],"B2":[x[1]-x[0]**3,u]} .get(b)
    if b=="B3": f=[-x[0]*(sp.Rational(1,10)+(x[0]+x[1])**2),(u+x[0])*(sp.Rational(1,10)+(x[0]+x[1])**2)]
    if b=="B4": f=[-x[0]+x[1]-x[2],-x[0]*(x[2]+1)-x[1],-x[0]+u]
    if b=="Pend": f=[x[1],2*sp.sin(x[0])+8*u]
    L=[list(x)]
    for i in range(K+1): L.append([sum(sp.diff(g,xi)*fi for xi,fi in zip(x,f)) for g in L[-1]])
    h=sp.Float(DT[b]); p=[sum(L[i][j]*h**i/math.factorial(i) for i in range(K+1)) for j in range(n)]; rem=[L[K+1][j]*h**(K+1)/math.factorial(K+1) for j in range(n)]
    lam=lambda e:sp.lambdify([*x,u],e,modules=[{"sin":isin,"cos":icos}],cse=True); 
    J=[[sp.horner(sp.expand(sp.diff(q,v))) if b!="Pend" else sp.diff(q,v) for v in (*x,u)] for q in p]
    return dict(n=n,f=lam(f),p=lam(p),rem=lam(rem),J=lam(J),pt=sp.lambdify([*x,u],p,"numpy"),h=DT[b])
def full(v,m): return (np.broadcast_to(v.a,(m,)),np.broadcast_to(v.b,(m,))) if isinstance(v,Iv) else (np.full(m,float(v)),)*2
def prove(b,Q,af,H,h,o,S,M,limit=120.,cap=4000000):
    """for every state of the fence the exact sampled-data successor stays inside. Returns verdict, seconds, boxes."""
    n=M["n"]; C=np.zeros((1,n)); R=np.ones((1,n)); t=time.time(); boxes=0; aH=np.abs(H); Hs=H/S
    vs=HalfspaceIntersection(np.c_[H,-h],np.zeros(n)); keepv=np.isfinite(vs.intersections).all(1); VV=vs.intersections[keepv]; VR=np.array([list(q)[:n] for q in vs.dual_facets])[keepv]; VI=np.linalg.pinv(np.transpose(H[VR],(0,2,1)))
    while len(C):
        nc,nr=[],[]; k=max(1,len(C)//2000)
        for c,r in zip(np.array_split(C,k),np.array_split(R,k)):
            if time.time()-t>limit: return None,time.time()-t,boxes
            keep=(c@H.T-r@aH.T<=h+1e-12).all(1); c,r=c[keep],r[keep]
            if not len(c): continue
            m=len(c); boxes+=m; (lo,kl,Xl),(hi,ku,Xu)=bounds_lin(Q,c,r); lo=np.minimum(lo,hi)
            if af is not None:
                a,i,l=relax(lo,hi); Xu=Xu*a[:,None]; ku=ku*a+i; Xl=Xl*l[:,None]; kl=kl*l; hi=relu(hi); lo=relu(lo); ku=(ku-af[0])*af[1]; kl=(kl-af[0])*af[1]; Xu=Xu*af[1]; Xl=Xl*af[1]; lo=(lo-af[0])*af[1]; hi=(hi-af[0])*af[1]
            x=[Iv(o[j]+S[j]*(c[:,j]-r[:,j]),o[j]+S[j]*(c[:,j]+r[:,j])) for j in range(n)]; U=Iv(lo,hi); uc=(lo+hi)/2; du=(hi-lo)/2
            B=x; hh=Iv(0.,M["h"]); ok=np.zeros(m,bool)
            for _ in range(40):
                F=M["f"](*B,U); N=[x[j]+hh*F[j] for j in range(n)]; ok=np.logical_and.reduce([(N[j].a>=B[j].a)&(N[j].b<=B[j].b) for j in range(n)])
                if ok.all(): break
                B=[Iv(N[j].a-1e-6-.03*(N[j].b-N[j].a),N[j].b+1e-6+.03*(N[j].b-N[j].a)) for j in range(n)]
            E=M["rem"](*B,U); E=[full(e,m) for e in E]; J=M["J"](*x,U); Jl=np.stack([np.stack([full(J[i][j],m)[0] for j in range(n+1)],1) for i in range(n)],1); Jh=np.stack([np.stack([full(J[i][j],m)[1] for j in range(n+1)],1) for i in range(n)],1)
            Jm,Jr=(Jl+Jh)/2,(Jh-Jl)/2; xc=o+S*c; p=np.stack([np.broadcast_to(q,(m,)) for q in M["pt"](*xc.T,uc)],1); em=np.stack([(e[0]+e[1])/2 for e in E],1); er=np.stack([(e[1]-e[0])/2 for e in E],1)
            aHs=np.abs(Hs); G=np.einsum("ij,bjk->bik",Hs,Jm); Gr=np.einsum("ij,bjk->bik",aHs,Jr); g=G[:,:,n]
            base=(p+em-o)@Hs.T+er@aHs.T+(Gr[:,:,:n]*(S*r)[:,None]).sum(2)+Gr[:,:,n]*du[:,None]        # value at the centre plus everything uncertain
            up=g>0; Lz=G[:,:,:n]*S+g[:,:,None]*np.where(up[:,:,None],Xu[:,None],Xl[:,None]); cst=base-(G[:,:,:n]*(S*c)[:,None]).sum(2)+g*(np.where(up,ku[:,None],kl[:,None])-uc[:,None]); bad=np.ones((m,len(h)),bool)
            for a in (0.,.5,.8,.95,1.):
                D=Lz-a*H[None]; bad&=(D*c[:,None]).sum(2)+(np.abs(D)*r[:,None]).sum(2)+cst+a*h>h-1e-9
            # vertex multipliers: for each open row take the fence vertex that maximises it and the n sides meeting there (nonnegative part only, so always sound)
            bi,ri=np.where(bad&ok[:,None])
            if len(bi):
                v=Lz[bi,ri]; q=np.argmax(v@VV.T,1); la=np.maximum(np.einsum("bij,bj->bi",VI[q],v),0); D=v-np.einsum("bi,bij->bj",la,H[VR[q]]); val=(D*c[bi]).sum(1)+(np.abs(D)*r[bi]).sum(1)+cst[bi,ri]+(la*h[VR[q]]).sum(1); good=val<=h[ri]-1e-9; bad[bi[good],ri[good]]=False
            b_=bad.any(1)|~ok
            if not b_.any(): continue
            c,r=c[b_],r[b_]; ins=(c@H.T<=h).all(1); q=o+S*c; y=raw(Q,c)[:,0]; y=y if af is None else (relu(y)-af[0])*af[1]; nx=(step(b,q,y,20)-o)/S; v=((nx@H.T-h).max(1)>1e-7)&ins
            if v.any(): return False,time.time()-t,boxes
            j=np.argmax(r,1); i=np.arange(len(c)); r2=r.copy(); r2[i,j]/=2
            for sg in (-1,1): c2=c.copy(); c2[i,j]+=sg*r2[i,j]; nc.append(c2); nr.append(r2)
        C,R=(np.concatenate(nc),np.concatenate(nr)) if nc else (C[:0],R[:0])
        if len(C)>cap: return None,time.time()-t,boxes
    return True,time.time()-t,boxes
