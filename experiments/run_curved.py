
import os,sys
W0=os.path.dirname(os.path.abspath(__file__)); exec(open(W0+"/distil_lib.py").read())
from multiprocessing import get_context
def job(a):
    nm,arm,w,s=a; f=W+f"/nets/{nm}_{arm}_{w}_{s}.pkl"
    if os.path.exists(f): return
    p=plant(nm); R=REGS[nm]; ex=filt(p,R); HF,hf=R["fence"]; z=sample(HF,hf,20000,np.random.default_rng(1)); y,_,_=ex(z); r=np.random.default_rng([s,3])
    t=time.time(); P,v,rd=distil(p,R,w,s,arm,0. if arm=="none" else .003,rounds=6); o=dict(system=nm,arm=arm,width=w,seed=s,t_train=time.time()-t,rounds=rd,rmse=float(np.sqrt(((net(P,z)[:,0]-y)**2).mean())))
    c=curvature(P,R); o.update(r2_linear=c[0],max_dev_linear=c[1]); v=prove_safe(P,p,HF,hf,limit=60.); o.update(orig_safe=v[0],orig_s=v[1],boxes=v[2]); N={"orig":P}
    for k in ("full","fence"):
        H,h=R[k]; S=sample(H,h,20000,r); t=time.time(); s1,s2,u=status(P,H,h,S,tl=3.); Q=reduce_net(P,s1,s2); o.update({k+"_t":time.time()-t,k+"_left":len(Q[1])+len(Q[3]),k+"_switching":int((s1==0).sum()+(s2==0).sum()),k+"_unsettled":int(u),k+"_off":int((s1==-1).sum()+(s2==-1).sum()),k+"_on":int((s1==1).sum()+(s2==1).sum())})
        S2=sample(H,h,100000,np.random.default_rng([s,4])); o[k+"_maxdiff"]=float(np.abs(net(P,S2)-net(Q,S2)).max()); v=prove_safe(Q,p,HF,hf,limit=60.); o.update({k+"_safe":v[0],k+"_s":v[1]}); N[k]=Q
    x=sample(HF,hf,1000,r); a,b=x.copy(),x.copy(); gap=0; ins=-9.
    for _ in range(300):
        d=r.uniform(-1,1,len(a)); g=lambda q,M: p["f"](q*p["lim"],net(M,q)[:,0]*p["um"],d)/p["lim"]; a,b=g(a,P),g(b,N["fence"]); gap=max(gap,np.abs(a-b).max()); ins=max(ins,(a@HF.T-hf).max())
    o.update(path_gap=float(gap),path_worst=float(ins)); pickle.dump(N,open(f,"wb")); open(W+"/curved.jsonl","a").write(json.dumps(o,default=float)+"\n")
if __name__=="__main__":
    SY=("pendulum","cruise","lane","drone","pitch","cartpole")
    J=[(nm,a,64,s) for s in range(100,110) for nm in SY for a in ("none","full")]+[(nm,a,w,s) for s in range(100,105) for nm in SY[:5] for a,w in (("full",128),("fence",64))]
    with get_context("spawn").Pool(2) as q: list(q.imap_unordered(job,J,chunksize=1))
    open(W+"/curved.done","w").write("ok")
