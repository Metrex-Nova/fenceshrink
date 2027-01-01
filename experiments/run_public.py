"""Prove and shrink the public benchmark networks on their saved fences."""
import os,pickle,sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="1"
W=os.path.dirname(os.path.abspath(__file__))
exec(open(W+"/pub_fence.py").read()); exec(open(W+"/pub_prove.py").read())
for b,(Q,af,H,h,o,S) in pickle.load(open(W+"/results/pub_fences.pkl","rb")).items():
    n=len(o); M=model(b); box=(np.vstack([np.eye(n),-np.eye(n)]),np.ones(2*n)); nets={}
    for k,(A,d) in dict(box=box,fence=(H,h)).items():
        Y=np.random.default_rng(0).uniform(-1,1,(200000,n)); Y=Y[(Y@A.T<=d).all(1)][:20000]; s1,s2,u=status(Q,A,d,Y); nets[k]=reduce_net(Q,s1,s2)
    count=lambda N:len(N[1])+len(N[3])
    print(b,"neurons",count(Q),"box",count(nets["box"]),"fence",count(nets["fence"]),
          "proof original",prove(b,Q,af,H,h,o,S,M)[0],"proof shrunk",prove(b,nets["fence"],af,H,h,o,S,M)[0],flush=True)
