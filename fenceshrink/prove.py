"""One-step safety proof: from every state in the fence the next state is in the fence and |u|<=1. Branch and bound on linear bounds."""
import time
import numpy as np
from scipy.optimize import linprog
from .shrink import relu, net, lpmax
from .plants import support

def relax(l,u):
    on,off=l>=0,u<=0; un=~(on|off); d=np.where(un,u-l,1.); su=np.where(on,1.,np.where(un,u/d,0.)); iu=np.where(un,-u*l/d,0.); sl=np.where(on|(un&(u>-l)),1.,0.); return su,iu,sl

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

def prep(p,H,h):
    """network-free facts: rows that hold for every |u|<=1 are dropped; for the others, LP multipliers L_i>=0 with L_i H = H_i(A+BK)"""
    g=H@p["B"]; HA=H@p["A"]; rhs=h-support(H,p,0.); K=p["K"]; keep=[];L=[]
    for i in range(len(h)):
        if lpmax(HA[i],H,h)+abs(g[i])<=rhs[i]+1e-9: continue
        r=linprog(h,A_eq=H.T,b_eq=HA[i]+g[i]*K,bounds=(0,None),method="highs"); keep.append(i); L.append(r.x)
    return dict(H=H,h=h,g=g[keep],HA=HA[keep],rhs=rhs[keep],LH=np.array(L)@H,Lh=np.array(L)@h,rows=len(keep))
def prove_safe(P,p,H,h,limit=120.,pre=None,cap=6000000):
    q=pre or prep(p,H,h); g,HA,rhs,LH,Lh=q["g"],q["HA"],q["rhs"],q["LH"],q["Lh"]; n=p["n"]; C=np.zeros((1,n)); R=np.ones((1,n)); t=time.time(); boxes=0; aH=np.abs(H)
    while len(C):
        nc,nr=[],[]; m=max(1,len(C)//400)
        for c,r in zip(np.array_split(C,m),np.array_split(R,m)):
            if time.time()-t>limit: return None,time.time()-t,boxes
            k=(c@H.T-r@aH.T<=h+1e-9).all(1); c,r=c[k],r[k]
            if not len(c): continue
            boxes+=len(c); (lo,kl,Xl),(hi,ku,Xu)=bounds_lin(P,c,r); up=g>0
            Q=HA[None]+g[None,:,None]*np.where(up[None,:,None],Xu[:,None],Xl[:,None]); k0=g[None]*np.where(up[None],ku[:,None],kl[:,None]); bad=np.ones((len(c),len(g)),bool)
            for a in (0.,1.,.5):
                D=Q-a*LH[None]; bad&=(D*c[:,None]).sum(2)+(np.abs(D)*r[:,None]).sum(2)+k0+a*Lh>rhs
            b=bad.any(1)|(hi>1)|(lo<-1)
            if not b.any(): continue
            c,r=c[b],r[b]; y=net(P,c)[:,0]; ins=(c@H.T<=h).all(1)
            if ((((c@HA.T+y[:,None]*g>rhs).any(1))|(np.abs(y)>1))&ins).any(): return False,time.time()-t,boxes
            j=np.argmax(r,1); i=np.arange(len(c)); r2=r.copy(); r2[i,j]/=2
            for s in (-1,1): c2=c.copy(); c2[i,j]+=s*r2[i,j]; nc.append(c2); nr.append(r2)
        C,R=(np.concatenate(nc),np.concatenate(nr)) if nc else (C[:0],R[:0])
        if len(C)>cap: return None,time.time()-t,boxes
    return True,time.time()-t,boxes
