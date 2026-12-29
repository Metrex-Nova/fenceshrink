
import os,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
W=os.path.dirname(os.path.abspath(__file__)); import json,pickle,time
exec(open(W+"/fence_lib.py").read()); old_status=status; exec(open(W+"/status2.py").read())
src=open(W+"/learn_lib.py").read(); exec(src[src.index("def bounds_lin"):src.index("def bbox")]); exec(open(W+"/prove2.py").read())
from multiprocessing import get_context
REGS=pickle.load(open(W+"/regs.pkl","rb"))
def job(d):
    nm=d["system"]; f=f"{nm}_{d['arm']}_{d['width']}_{d['seed']}.pkl"; N=pickle.load(open(W+"/nets/"+f,"rb")); P=N["orig"]; p=plant(nm); HF,hf=REGS[nm]["fence"]; r=np.random.default_rng([d["seed"],3]); M={"orig":P}
    for k in ("full","fence"):
        H,h=REGS[nm][k]; S=sample(H,h,20000,r); t=time.time(); info={}; s1,s2,u=status(P,H,h,S,tl=3.,info=info); Q=reduce_net(P,s1,s2); d[k+"_t"]=time.time()-t; same=len(Q[1])==len(N[k][1]) and len(Q[3])==len(N[k][3]) and all(np.array_equal(a,b) for a,b in zip(Q,N[k]))
        T=sample(H,h,300000,np.random.default_rng([d["seed"],4])); d.update({k+"_left_old":d[k+"_left"],k+"_left":len(Q[1])+len(Q[3]),k+"_unsettled":int(u),k+"_solver_failures":info["bad"],k+"_same":bool(same),k+"_maxdiff":float(np.abs(net(P,T)-net(Q,T)).max())})
        lim=60.
        if nm!="cartpole": v=prove_safe(Q,p,HF,hf,limit=lim); d.update({k+"_safe":v[0],k+"_s":v[1]})
        M[k]=Q
    x=sample(HF,hf,1000,r); a,b=x.copy(),x.copy(); gap=0
    for _ in range(300):
        e=r.uniform(-1,1,len(a)); g=lambda q,m: p["f"](q*p["lim"],net(m,q)[:,0]*p["um"],e)/p["lim"]; a,b=g(a,P),g(b,M["fence"]); gap=max(gap,np.abs(a-b).max())
    d["path_gap"]=float(gap); pickle.dump(M,open(W+"/nets2/"+f,"wb")); open(W+"/curved2.jsonl","a").write(json.dumps(d,default=float)+"\n")
if __name__=="__main__":
    os.makedirs(W+"/nets2",exist_ok=True); open(W+"/curved2.jsonl","w").close(); D=[json.loads(l) for l in open(W+"/curved.jsonl")]; D.sort(key=lambda d:(d["system"]=="cartpole",not(d["arm"]=="fence" and d["seed"]==103)))
    with get_context("spawn").Pool(2) as q: list(q.imap_unordered(job,D,chunksize=1))
    print("done",len(D))
