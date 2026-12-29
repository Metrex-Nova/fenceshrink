import warnings; warnings.simplefilter("ignore")
import os; W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/mara_lib.py").read())
from multiprocessing import get_context
def job(a):
    nm,w,s=a; p=plant(nm); R=REGS[nm]; N=pickle.load(open(W+f"/nets/{nm}_full_{w}_{s}.pkl","rb")); o=dict(system=nm,width=w,seed=s)
    for k in ("orig","full","fence"):
        v,t,n,m=full_check(N[k],p,R,120); o.update({k+"_verdict":v,k+"_s":t,k+"_queries":n}); 
    o["queries"]=m; open(W+"/mara.jsonl","a").write(json.dumps(o,default=float)+"\n")
if __name__=="__main__":
    SY=("pendulum","cruise","lane","drone","pitch","cartpole")
    J=[(nm,64,s) for s in range(100,110) for nm in SY[:5]]+[(nm,128,s) for s in range(100,105) for nm in SY[:5]]
    with get_context("spawn").Pool(2) as q: list(q.imap_unordered(job,J,chunksize=1))
