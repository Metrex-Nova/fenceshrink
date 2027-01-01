"""Give every original network 300 s and check counterexamples on all three networks."""
import os,sys
W=os.path.dirname(os.path.abspath(__file__)); exec(open(W+"/distil_lib.py").read())
from multiprocessing import get_context
src=open(W+"/prove2.py").read(); a="if ((((c@HA.T+y[:,None]*g>rhs).any(1))|(np.abs(y)>1))&ins).any(): return False,time.time()-t,boxes"
assert src.count(a)==1
exec(src.replace(a,"wv=(((c@HA.T+y[:,None]*g>rhs).any(1))|(np.abs(y)>1))&ins\n            if wv.any(): WIT.append(c[wv]); return False,time.time()-t,boxes"))
def job(a):
    nm,s=a; p=plant(nm); H,h=REGS[nm]["fence"]; N=pickle.load(open(W+f"/results/networks_512/{nm}_{s}.pkl","rb")); o=dict(system=nm,seed=s); global WIT
    WIT=[]; v=prove_safe(N["orig"],p,H,h,limit=300.); o.update(orig300=v[0],orig300_s=v[1])
    WIT=[]; v=prove_safe(N["fence"],p,H,h,limit=300.); o.update(fence300=v[0])
    if v[0] is False:
        z=WIT[0]; g=H@p["B"]; HA=H@p["A"]; rhs=h-support(H,p,0.); 
        for k in ("orig","full","fence"):
            y=net(N[k],z)[:,0]; ex=np.maximum((z@HA.T+y[:,None]*g-rhs).max(1),np.abs(y)-1); i=int(np.argmax(ex)); o[k+"_excess"]=float(ex[i]); o[k+"_u"]=float(y[i])
        o["witness"]=z[i].tolist(); o["fence_slack_at_witness"]=float((h-H@z[i]).min())
        # real nonlinear plant, worst disturbance sign
        x=z[i][None]*p["lim"]; o["real_step_excess"]=max(float(((p["f"](x,net(N["orig"],z[i][None])[:,0]*p["um"],np.array([d]))/p["lim"])@H.T-h).max()) for d in (-1.,1.))
    open(W+"/results/wide_fair.jsonl","a").write(json.dumps(o,default=float)+"\n")
if __name__=="__main__":
    open(W+"/results/wide_fair.jsonl","w").close()
    with get_context("spawn").Pool(2) as q: list(q.imap_unordered(job,[(nm,s) for nm in ("pendulum","cruise","lane","drone","pitch") for s in (200,201,202)],chunksize=1))
