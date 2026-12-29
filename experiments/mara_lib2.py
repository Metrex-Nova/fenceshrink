
import os,pickle,time,sys,json
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
import os; W=os.path.dirname(os.path.abspath(__file__))
exec(open(W+"/fence_lib.py").read()); exec(open(W+"/prove2.py").read())
from maraboupy import Marabou, MarabouCore, MarabouNetwork, MarabouUtils
REGS=pickle.load(open(W+"/regs.pkl","rb"))
def query(P,H,h,c,d,limit):
    """is there z in the fence with c.z + d[0]*N(z) >= d[1] ?  unsat = property proven"""
    W1,b1,W2,b2,W3,b3=P; n=W1.shape[1]; a,b=len(b1),len(b2); N=MarabouNetwork.MarabouNetwork(); I=[N.getNewVariable() for _ in range(n+2*a+2*b+1)]
    x=I[:n]; p1=I[n:n+a]; q1=I[n+a:n+2*a]; p2=I[n+2*a:n+2*a+b]; q2=I[n+2*a+b:n+2*a+2*b]; u=I[-1]
    for i in x: N.setLowerBound(i,-1.); N.setUpperBound(i,1.)
    def eq(vs,cs,s): N.addEquality(vs,cs,s)
    for i in range(a): eq(list(x)+[p1[i]],list(map(float,W1[i]))+[-1.],float(-b1[i])); N.addRelu(p1[i],q1[i])
    for i in range(b): eq(list(q1)+[p2[i]],list(map(float,W2[i]))+[-1.],float(-b2[i])); N.addRelu(p2[i],q2[i])
    eq(list(q2)+[u],list(map(float,W3[0]))+[-1.],float(-b3[0]))
    for r,s in zip(H,h): N.addInequality(list(x),list(map(float,r)),float(s))
    N.addInequality(list(x)+[u],list(map(float,-c))+[-float(d[0])],-float(d[1]))
    N.inputVars=[np.array(x)]; N.outputVars=[np.array([u])]
    t=time.time(); res=N.solve(verbose=False,options=Marabou.createOptions(verbosity=0,timeoutInSeconds=int(limit),numWorkers=1)); return (res[0],time.time()-t,(np.array([res[1][i] for i in x]),res[1][u]) if res[0]=='sat' else None)

def full_check(P,p,R,limit):
    """every network-dependent fence row plus |u|<=1. A claimed counterexample counts only if the real network confirms it; otherwise the query is asked again. All time is counted."""
    H,h=R["fence"]; q=prep(p,H,h); T=0; bad=0; Q=[(q["HA"][i],(q["g"][i],q["rhs"][i])) for i in range(q["rows"])]+[(0*q["HA"][0],(1.,1.)),(0*q["HA"][0],(-1.,1.))]
    for c,d in Q:
        while True:
            if T>=limit: return "TIMEOUT",T,bad
            a,t,w=query(P,H,h,c,d,max(1,limit-T)); T+=t
            if a=="unsat": break
            if a=="sat":
                z,_=w; u=net(P,z[None])[0,0]
                if c@z+d[0]*u>=d[1]-1e-7 and (H@z<=h+1e-6).all(): return "sat",T,bad
                bad+=1; continue
            return "TIMEOUT",T,bad
    return "unsat",T,bad
