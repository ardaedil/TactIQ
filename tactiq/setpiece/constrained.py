"""Online safety filter for the existing delivery and assignment simulator."""
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from .dynamic import Params, advance, limit, delivery, roles, GOAL, POSTS


def audit(path, p=Params()):
    x=np.asarray(path,float)
    if not np.isfinite(x).all():
        raise ValueError("nonfinite state")
    i,j=np.triu_indices(x.shape[1],1)
    delta=x[:,i]-x[:,j]
    diff=np.diff(delta,axis=0)
    u=np.clip(-(delta[:-1]*diff).sum(-1)/np.maximum((diff**2).sum(-1),1e-12),0,1)
    gaps=np.linalg.norm(delta[:-1]+u[...,None]*diff,axis=-1)
    failures=[]
    def fail(kind,t,ids,error):
        failures.append(dict(type=kind,t=float(t*p.dt),ids=list(map(int,ids)),violation=float(error),
                             origin="initial" if t==0 else "movement"))
    for t,k in zip(*np.where(gaps<p.spacing-1e-6)):
        fail("overlap",t+u[t,k],[i[k],j[k]],p.spacing-gaps[t,k])
    wall=np.minimum(x,[105,68]-x).min(2)
    for t,k in zip(*np.where(wall< -1e-6)):
        fail("boundary",t,[k],-wall[t,k])
    v=np.diff(x,axis=0)/p.dt
    old=np.concatenate([np.zeros_like(v[:1]),v[:-1]])
    dv=v-old
    for key,err in [("speed",np.linalg.norm(v,axis=2)-p.speed),
                    ("accel",np.linalg.norm(dv,axis=2)/p.dt-np.where((dv*old).sum(2)<-1e-7,p.brake,p.accel))]:
        for t,k in zip(*np.where(err>1e-5)):
            fail(key,t+1,[k],err[t,k])
    return dict(passed=not failures,minimum=float(gaps.min()) if gaps.size else None,failures=failures)


def safe(x,v,w,nlock,p,method):
    # A feasible brake command contracts velocity by h each time step.
    h=min(.5,p.dt*min(p.accel,p.brake)/p.speed*.95)
    gamma=h/p.dt
    fallback=v*(1-h)
    i,j=np.triu_indices(len(x),1)
    dx=x[i]-x[j]
    gap=np.linalg.norm(dx,axis=1)
    r=dx/gap[:,None]
    lo=(p.spacing-gap)*gamma
    low=-x*gamma
    high=([105,68]-x)*gamma
    low[:nlock]=high[:nlock]=0
    if method=="local":
        for _ in range(3):
            fix=np.maximum(lo-((w[i]-w[j])*r).sum(1),0)
            for k in np.where(fix>0)[0]:
                q=fix[k]*r[k]/(1+(i[k]>=nlock))
                if i[k]>=nlock:w[i[k]]+=q
                w[j[k]]-=q
        w=limit(v+limit(w-v,p.accel*p.dt),p.speed)
    elif method=="joint":
        # Inscribed polygons bound speed and acceleration. Project all players together.
        N=x.size
        a=np.arange(12)*np.pi/6
        unit=np.column_stack([np.cos(a),np.sin(a)])
        B=sparse.kron(sparse.eye(len(x)),unit,format="csc")
        b=B@v.ravel()
        idx=np.arange(len(i))
        M=sparse.coo_matrix((np.c_[r,-r].ravel(),(idx.repeat(4),np.c_[2*i,2*i+1,2*j,2*j+1].ravel())),shape=(len(i),N))
        I=sparse.eye(N,format="csc")
        solver=osqp.OSQP()
        cap=np.minimum(p.speed,p.dt*min(p.accel,p.brake)+b/np.cos(np.pi/12))*np.cos(np.pi/12)
        solver.setup(I,-w.ravel(),sparse.vstack([I,M,B],format="csc"),
                     np.r_[low.ravel(),lo,np.full(len(b),-np.inf)],
                     np.r_[high.ravel(),np.full(len(lo),np.inf),cap],
                     verbose=False,eps_abs=1e-6,eps_rel=1e-6,max_iter=500)
        res=solver.solve(raise_error=False)
        if res.info.status_val!=1:return fallback
        w=res.x.reshape(x.shape)
    else:
        raise ValueError(method)
    w[:nlock]=0
    # Blend with feasible braking to remove residual numerical violations.
    def slack(z):
        return np.r_[((z[i]-z[j])*r).sum(1)-lo,(z-low).ravel(),(high-z).ravel()]
    z=slack(w)
    if z.min()<-1e-9:
        bad=z<0
        b=np.maximum(0,slack(fallback)[bad])
        w=fallback+(w-fallback)*np.min(b/(b-z[bad]))
    return w


def run(a,d,plan,scene,p=Params(),mode="responsive",method="joint",seed=0,noise=0):
    rng=np.random.default_rng(seed)
    ball,k=delivery(scene,p,rng,noise)
    x=np.vstack([d,a])+rng.normal(size=2)*noise*.4+noise*rng.normal(size=(len(d)+len(a),2))*.75
    start=x.copy()
    n=len(d)
    v=x*0
    check=audit([x,x],p)
    if not check["passed"]:return dict(check=check)
    goals=x[n:].copy()
    ii,jj=linear_sum_assignment(cdist(goals,np.vstack([ball[k],POSTS,[94,34]])))
    goals[ii]=np.vstack([ball[k],POSTS,[94,34]])[jj]
    if mode=="sampled":goals+=rng.normal(size=goals.shape)*1.5
    if mode=="permuted":
        # Exchange attacking runs, retaining the scenario's target set.
        goals=goals[rng.permutation(len(goals))]
    path=[x];prev=None;switch=0;assign=[]
    for t in range(1,len(ball)):
        d,a=x[:n],x[n:]
        chase=goals.copy()
        if mode=="responsive":chase+=limit(a-d[cdist(a,d).argmin(1)],1.2)
        q=ball[k]+[scene[2]*max(0,1-t/k),0.]
        if t>k+round(p.reaction/p.dt):q=ball[-1]
        target=start[:n].copy()
        if plan!="hold":
            slots,idx=roles("handoff" if plan=="greedy" else plan,a,d,q,None if plan=="greedy" else prev,p)
            if prev is not None:
                if plan in ("man","zone","hybrid","cover") or (plan!="greedy" and t%3):idx=prev
                switch+=int(sum(prev!=idx))
            prev=idx
            target[idx>=0]=slots[idx[idx>=0]]
            if plan=="cover":target[idx>=len(a),0]=103.
        assign.append(None if prev is None else prev.tolist())
        w=advance(x,v,np.vstack([target,chase]),p)[1]
        lock=n if plan=="hold" or (t-1)*p.dt<p.reaction else 0
        w[:lock]=0
        v=safe(x,v,w,lock,p,method)
        x=x+v*p.dt
        path.append(x)
    return measure(np.array(path),n,ball,k,p,switch,assign)


def measure(path,n,ball,k,p,switch,assign):
    risk=[];zone=[];side=[]
    for x in path:
        d,a=x[:n],x[n:]
        dist=cdist(a,d)
        side.append(np.mean(d[dist.argmin(1),0]>=a[:,0]))
        access=cdist(POSTS,d).min(1)
        zone.append(access)
        risk.append((np.exp(-np.linalg.norm(a-GOAL,axis=1)/10)*(dist.min(1)>2.5)).sum()+.25*np.maximum(access-3,0).sum())
    gaps=[np.linalg.norm(path[t,:n]-ball[t],axis=1).min() for t in [k,-1]]
    m=dict(first=float(gaps[0]),second=float(gaps[1]),integral=float(np.trapezoid(risk,dx=p.dt)),
           peak=float(max(risk)),movement=float(np.linalg.norm(np.diff(path[:,:n],axis=0),axis=2).sum()),
           switches=switch,wrong_side=float(1-np.mean(side)),
           new=int(sum((zone[-1]>3)&(zone[0]<=3))),recovery=float(max(zone[-1])))
    return dict(metrics=m,check=audit(path,p),path=path.tolist(),b=ball.tolist(),k=k,slots=assign)


def score(row):
    if not row["check"]["passed"]:return 2.
    m=row["metrics"]
    return sum(w*m[key]/(m[key]+scale) for key,scale,w in [
        ("first",2,.2),("second",2,.2),("integral",3,.15),("peak",2,.1),
        ("movement",30,.08),("switches",5,.07),("wrong_side",.5,.08),
        ("new",1,.06),("recovery",3,.06)])
