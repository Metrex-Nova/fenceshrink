import numpy as np,os
W=os.path.dirname(os.path.abspath(__file__)); X=W+"/ext-data/"
relu=lambda z:np.maximum(z,0)
def load(b):
    if b=="Pend":
        L=[l.strip().rstrip(",") for l in open(X+"benchmark_closedloop_verification/controller_files/controller_single_pendulum.nnet") if not l.startswith("//")]
        sz=[int(v) for v in L[1].split(",")]; rows=[np.array([float(v) for v in l.split(",")]) for l in L[7:] if l]; P=[];k=0
        for i,o in zip(sz,sz[1:]): P+=[np.array(rows[k:k+o]).reshape(o,i),np.array([r[0] for r in rows[k+o:k+2*o]])]; k+=2*o
        assert k==len(rows); return P,None
    v=[float(l) for l in open(X+f"ReachNNStar/ReachNN/Bernstein_Polynomial_Approximation/nn/nn_{b[1]}_relu") if l.strip()]; n,m,L=map(int,v[:3]); sz=[n]+[int(q) for q in v[3:3+L]]+[m]; k=3+L; P=[]
    for i,o in zip(sz,sz[1:]): M=np.array(v[k:k+o*(i+1)]).reshape(o,i+1); k+=o*(i+1); P+=[M[:,:i],M[:,i]]
    assert k+2==len(v); return P,(v[-2],v[-1])
def raw(P,x): return relu(relu(x@P[0].T+P[1])@P[2].T+P[3])@P[4].T+P[5]
def ctrl(P,af,x):
    y=raw(P,x)[:,0]; return y if af is None else (relu(y)-af[0])*af[1]
ODE={"B1":lambda x,u:[x[1],u*x[1]**2-x[0]],"B2":lambda x,u:[x[1]-x[0]**3,u],"B3":lambda x,u:[-x[0]*(.1+(x[0]+x[1])**2),(u+x[0])*(.1+(x[0]+x[1])**2)],"B4":lambda x,u:[-x[0]+x[1]-x[2],-x[0]*(x[2]+1)-x[1],-x[0]+u],"Pend":None}
DT={"B1":.2,"B2":.2,"B3":.1,"B4":.1,"Pend":.05}
INIT={"B1":[(.8,.9),(.5,.6)],"B2":[(.7,.9),(.7,.9)],"B3":[(.8,.9),(.4,.5)],"B4":[(.25,.27),(.08,.1),(.25,.27)],"Pend":[(1.,1.2),(0.,.2)]}
ODE["Pend"]=lambda x,u:[x[1],2.*np.sin(x[0])+8.*u]     # g=1, L=0.5, m=0.5, no friction (benchmark defaults)
def step(b,x,u,k=10):
    f=lambda y:np.stack(ODE[b](y.T,u),1); h=DT[b]/k
    for _ in range(k): a=f(x);c=f(x+h/2*a);d=f(x+h/2*c);e=f(x+h*d); x=x+h/6*(a+2*c+2*d+e)
    return x
