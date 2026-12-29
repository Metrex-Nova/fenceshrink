
import warnings; warnings.simplefilter("ignore")
import os; W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/mara_lib2.py").read())
from multiprocessing import get_context
def job(a):
    nm,w,s,k=a; N=pickle.load(open(W+f"/nets/{nm}_full_{w}_{s}.pkl","rb")); v,t,b=full_check(N[k],plant(nm),REGS[nm],120)
    open(W+"/mara_fix.jsonl","a").write(json.dumps(dict(system=nm,width=w,seed=s,net=k,verdict=v,s=t,false_alarms=b),default=float)+"\n")
if __name__=="__main__":
    D=[json.loads(l) for l in open(W+"/mara.jsonl")]; J=[(d["system"],d["width"],d["seed"],k) for d in D for k in ("orig","full","fence") if d[k+"_verdict"]=="sat"]; print(len(D),"networks,",len(J),"alarms to recheck",flush=True)
    with get_context("spawn").Pool(2) as q: list(q.imap_unordered(job,J,chunksize=1))
