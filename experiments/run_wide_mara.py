"""Check all 2x512 networks with Marabou (300 s each)."""
import warnings; warnings.simplefilter("ignore")
import os; W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/mara_lib2.py").read())
from multiprocessing import get_context
def job(a):
    nm,s,k,lim=a; N=pickle.load(open(W+f"/results/networks_512/{nm}_{s}.pkl","rb")); v,t,b=full_check(N[k],plant(nm),REGS[nm],lim); open(W+"/results/wide_mara.jsonl","a").write(json.dumps(dict(system=nm,seed=s,net=k,limit=lim,verdict=v,s=t,false_alarms=b),default=float)+"\n")
if __name__=="__main__":
    open(W+"/results/wide_mara.jsonl","w").close(); SY=("pendulum","cruise","lane","drone","pitch")
    with get_context("spawn").Pool(2) as q: list(q.imap_unordered(job,[(nm,s,k,300) for k in ("fence","full","orig") for nm in SY for s in (200,201,202)],chunksize=1))
