"""Train, shrink and prove the fifteen 2x512 controllers."""
import os,sys
W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/distil_lib.py").read()); exec(open(W+"/status2.py").read())
os.makedirs(W+"/results/networks_512",exist_ok=True)
w=512
for s in (200,201,202):
    for nm in ("pendulum","cruise","lane","drone","pitch"):
        f=W+f"/results/networks_512/{nm}_{s}.pkl"
        if os.path.exists(f): continue
        p=plant(nm); R=REGS[nm]; HF,hf=R["fence"]; r=np.random.default_rng([s,3]); t=time.time(); P,v,rd=distil(p,R,w,s,"full",.003,rounds=6); o=dict(system=nm,width=w,seed=s,t_train=time.time()-t,rounds=rd)
        ex=filt(p,R); z=sample(HF,hf,20000,np.random.default_rng(1)); y,_,_=ex(z); o["rmse"]=float(np.sqrt(((net(P,z)[:,0]-y)**2).mean())); o["r2_linear"],o["max_dev_linear"]=curvature(P,R)
        v=prove_safe(P,p,HF,hf,limit=60.); o.update(orig_safe=v[0],orig_s=v[1]); N={"orig":P}
        for k in ("full","fence"):
            H,h=R[k]; S=sample(H,h,20000,r); t=time.time(); info={}; s1,s2,u=status(P,H,h,S,tl=3.,info=info); Q=reduce_net(P,s1,s2); o.update({k+"_t":time.time()-t,k+"_left":len(Q[1])+len(Q[3]),k+"_l1":int((s1==0).sum()),k+"_l2":int((s2==0).sum()),k+"_unsettled":int(u),k+"_solver_failures":info["bad"]})
            S2=sample(H,h,100000,np.random.default_rng([s,4])); o[k+"_maxdiff"]=float(np.abs(net(P,S2)-net(Q,S2)).max()); v=prove_safe(Q,p,HF,hf,limit=60.); o.update({k+"_safe":v[0],k+"_s":v[1]}); N[k]=Q
        pickle.dump(N,open(f,"wb")); open(W+"/results/wide.jsonl","a").write(json.dumps(o,default=float)+"\n"); print(nm,s,flush=True)
