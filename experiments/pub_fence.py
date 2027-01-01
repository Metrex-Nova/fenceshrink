
import os; W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/pub_lib.py").read())
exec(open(W+"/fence_lib.py").read()); exec(open(W+"/status2.py").read())
from scipy.spatial import HalfspaceIntersection,ConvexHull
def dirs(n,m):
    if n==2: a=2*np.pi*np.arange(m)/m; return np.c_[np.cos(a),np.sin(a)]
    i=np.arange(m)+.5; ph=np.arccos(1-2*i/m); th=np.pi*(1+5**.5)*i; return np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]
def candidate(b,m,eps,itmax=400,N=40000,centre=None,floor=0.):
    """template polytope around the published start set, grown until every sampled successor is inside with a margin"""
    P,af=load(b); I=np.array(INIT[b]); n=len(I); r=np.random.default_rng(1); x=r.uniform(I[:,0],I[:,1],(500,n)); T=[x]
    for t in range(300): x=step(b,x,ctrl(P,af,x),6); T.append(x)
    x0=x.mean(0) if centre is None else centre; T=np.concatenate(T); s=np.abs(T-x0).max(0); D=dirs(n,m); C=np.array(np.meshgrid(*I)).reshape(n,-1).T
    z=lambda q:(q-x0)/s; h=(z(C)@D.T).max(0); h=np.maximum(h,(z(T)@D.T).max(0))*(1+eps); h=np.maximum(h,floor)
    for it in range(itmax):
        V=HalfspaceIntersection(np.c_[D,-h],np.zeros(n)).intersections; V=V[np.isfinite(V).all(1)]; h=np.minimum(h,(V@D.T).max(0)+1e-12); w=r.dirichlet(np.full(n+1,.6),N); hull=ConvexHull(V)
        f=hull.simplices; pts=np.concatenate([V]+[np.einsum("ij,ijk->ik",r.dirichlet(np.ones(n),N),V[f[r.integers(0,len(f),N)]]),(pts0:=np.einsum("ij,ijk->ik",r.dirichlet(np.ones(n),N),V[f[r.integers(0,len(f),N)]]))*r.random((N,1))])
        q=pts*s+x0; y=(z(step(b,q,ctrl(P,af,q),6))@D.T).max(0)*(1+eps); bad=y>h+1e-9
        if not bad.any(): return dict(b=b,D=D,h=h,x0=x0,s=s,it=it,V=V)
        h=np.maximum(h,y)
        if h.max()>40: return None
    return None
def scaled(P,x0,s,H,h,V):
    """rescale the state so that the fence's own bounding box is [-1,1]^n: z=(x-c)/r"""
    lo,hi=V.min(0),V.max(0); c=(lo+hi)/2; r=(hi-lo)/2; S=s*r; o=x0+s*c; Q=[q.copy() for q in P]; Q[1]=P[0]@o+P[1]; Q[0]=P[0]*S; Hn=H*r; hn=h-H@c; k=np.linalg.norm(Hn,axis=1); return Q,Hn/k[:,None],hn/k,o,S

# B3 drifts slowly to (0, -0.1118): centre the template there and give it a minimum size:
# candidate("B3", 32, .002, itmax=3000, N=4000, centre=np.array([0., -.1118]), floor=.15)
