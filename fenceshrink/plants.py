"""Benchmark plants and their fences (robust never-leave polytopes)."""
import numpy as np
from .shrink import lpmax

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

def box(n,r=1.): return np.vstack([np.eye(n),-np.eye(n)]),np.full(2*n,float(r))

def support(H,p,eps=.1): return sum(np.abs(H@g) for g in p["G"])+np.abs(H@p["B"])*eps

def prune_lp(H,h):
    keep=list(range(len(h)))
    for i in range(len(h)-1,-1,-1):
        o=[j for j in keep if j!=i]
        if lpmax(H[i],H[o],h[o])<=h[i]+1e-9: keep=o
    return H[keep],h[keep]

def inv_margin(H,h,p,eps=.1):   # <=0 means proven: worst case after one step never crosses any side
    Ac=p["A"]+np.outer(p["B"],p["K"]); s=support(H,p,eps); return max(lpmax(H[i]@Ac,H,h)+s[i]-h[i] for i in range(len(h)))

def fence_lp(p,T=2000,eps=.1,size=1.):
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
