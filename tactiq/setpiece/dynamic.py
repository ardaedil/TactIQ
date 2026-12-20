"""Pre-release only. All ball coordinates are hypothetical ground projections."""
from dataclasses import dataclass
from itertools import product
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

GOAL = np.array([105.,34.])
POSTS = np.array([[102.,39.],[102.,34.],[102.,29.]])
PLANS = ("hold","man","zone","hybrid","contest","cover","handoff","balanced")
DEST = dict(redirect=[2,0,0], flick=[1,2,1], deflect=[0,1,2], clearance=[3,3,3])
SCENES = list(product(range(3), DEST, (-1,1)))


@dataclass(frozen=True)
class Params:
    dt: float=.1
    reaction: float=.3
    speed: float=6.
    accel: float=4.
    brake: float=5.
    turn: float=.25
    switch: float=1.5
    spacing: float=.8
    first: float=1.55
    second: float=.7


def setup(record):
    if record["frame"]!=390 or any(v[4]>390 for v in record["nodes"]):
        raise ValueError("only approved pre-kick graph")
    n=np.array(record["nodes"])
    return n[n[:,2]==1,:2],n[n[:,2]==0,:2]


def delivery(scene,p,rng,noise):
    i,kind,spin=scene
    q=np.array([[99.,39.],[99.,34.],[99.,29.]])[i]+rng.normal(size=2)*noise
    r=np.vstack((POSTS,[93.,36.]))[DEST[kind][i]]+rng.normal(size=2)*noise
    k=round(p.first/p.dt)
    j=round(p.second/p.dt)
    if min(k,j)<1:
        raise ValueError("invalid contact interval")
    u=np.linspace(0,1,k+1)[:,None]
    ball=(1-u)*[105.,68.]+u*q+4*u*(1-u)*[spin*2.,0.]
    return np.vstack([ball,np.linspace(q,r,j+1)[1:]]),k


def limit(v,m):
    return v*np.minimum(1,np.asarray(m)/np.maximum(1e-8,np.linalg.norm(v,axis=1)))[:,None]


def advance(x,v,target,p,active=True):
    offset=target-x
    speed=np.minimum(p.speed,np.sqrt(2*p.brake*np.linalg.norm(offset,axis=1)))
    turn=(offset*v).sum(1)<0
    desired=limit(offset/p.dt,speed*(1-turn*p.turn)) if active else np.zeros_like(v)
    change=desired-v
    dv=limit(change,p.dt*np.where((v*change).sum(1)<0,p.brake,p.accel))
    v=limit(v+dv,p.speed)
    return x+v*p.dt,v


def roles(plan,a,d,q,prior,p):
    # Three front zones, then slots for spot, second ball and line.
    marks=a+limit(GOAL-a,np.full(len(a),1.15))
    anchors=np.vstack((POSTS,[94,34],[91,40],[97,31],[97,37],[100,32],[100,36],[95,39]))
    if plan=="zone":
        slots=anchors[:len(d)]
    else:
        core={"man":[],"contest":[q,POSTS[1]],"cover":[POSTS[2],POSTS[1],POSTS[0]],
              "balanced":[q,*POSTS],"hybrid":list(POSTS),"handoff":list(POSTS)}[plan]
        slots=np.vstack([marks,np.asarray(core).reshape(-1,2)])
    cost=cdist(d,slots)
    if prior is not None:
        cost+=p.switch*(prior[:,None]!=np.arange(len(slots)))*(.25 if plan=="handoff" else 1.)
    idx=np.full(len(d),-1)
    ii,jj=linear_sum_assignment(cost)
    idx[ii]=jj
    return slots,idx


def simulate(a,d,plan,scene,p=Params(),responsive=False,seed=0,noise=0.):
    if plan not in PLANS or p.dt<=0 or p.reaction<0:
        raise ValueError("invalid policy")
    rng=np.random.default_rng(seed)
    ball,k=delivery(scene,p,rng,noise)
    shift=rng.normal(size=2)*noise*.4
    a,d=[x.copy()+shift+noise*rng.normal(size=x.shape)*.75 for x in (a,d)]
    va,vd=[noise*rng.normal(size=x.shape)*.5 for x in (a,d)]
    if plan=="hold":
        vd*=0
    initial=d.copy()
    # Attacker destinations are selected before the hypothetical second contact.
    runs=a.copy()
    ii,jj=linear_sum_assignment(cdist(a,np.vstack([ball[k],POSTS,[94,34]])))
    runs[ii]=np.vstack([ball[k],POSTS,[94,34]])[jj]
    trail=[]; prev=None; switches=0; clashes=0
    for t,b in enumerate(ball):
        if t:
            chase=runs.copy()
            if responsive:
                other=d[cdist(a,d).argmin(1)]
                chase+=limit(a-other,1.2)
            a,va=advance(a,va,chase,p)
            if plan!="hold":
                # Early flight is ambiguous. Revise the contest location as the arc develops.
                q=ball[k]+np.array([scene[2]*max(0,1-t/k),0.])
                if t>k+round(p.reaction/p.dt):
                    q=ball[-1]
                slots,idx=roles(plan,a,d,q,prev,p)
                if prev is not None and (plan in ("man","hybrid","cover","zone") or t%3):
                    idx=prev
                if prev is not None:
                    switches+=int(sum(idx!=prev))
                prev=idx
                target=initial.copy()
                target[idx>=0]=slots[idx[idx>=0]]
                if plan=="cover":
                    # Keep the post guards goal-side even as the contest shifts.
                    target[idx>=len(a),0]=103.
                future=d+vd*.32
                delta=future[:,None]-np.vstack([a+va*.32,future])
                norm=np.linalg.norm(delta,axis=2)
                avoid=(delta*np.clip(1.6-norm,0,None)[...,None]).sum(1)
                target+=limit(avoid*2,2.)
                trial,vel=advance(d,vd,target,p,(t-1)*p.dt>=p.reaction)
                # Brake at risk of a collision. Record unresolved violations, do not teleport.
                for _ in range(3):
                    gap=cdist(trial,np.vstack([a,trial]))
                    gap[np.arange(len(d)),len(a)+np.arange(len(d))]=np.inf
                    bad=(gap.min(1)<p.spacing)|((trial<0)|(trial>[105,68])).any(1)
                    if not bad.any():break
                    fallback,v0=advance(d,vd,d,p,False)
                    trial[bad]=fallback[bad];vel[bad]=v0[bad]
                d,vd=trial,vel
        dist=cdist(a,d)
        clashes+=int(min(pdist(d).min(),dist.min())<p.spacing)
        weight=np.exp(-np.linalg.norm(a-GOAL,axis=1)/10)
        uncovered=dist.min(1)>2.5
        access=cdist(POSTS,d).min(1)
        threat=float((weight*uncovered).sum()+.25*np.maximum(access-3,0).sum())
        trail.append(dict(a=a.tolist(),d=d.tolist(),b=b.tolist(),risk=threat,
                          side=float(np.mean(d[dist.argmin(1),0]>=a[:,0])),
                          open=int(sum(uncovered)),zones=access.tolist(),
                          closest=float(min(pdist(d).min(),dist.min())),dd=float(pdist(d).min()),
                          slots=None if prev is None else prev.tolist()))
    path=np.array([r["d"] for r in trail])
    gaps=[float(np.linalg.norm(path[t]-ball[t],axis=1).min()) for t in (k,-1)]
    risk=[r["risk"] for r in trail]
    # First and second margins compare nearest defender at launch against time available.
    margin=[k*p.dt-np.linalg.norm(path[0]-ball[k],axis=1).min()/p.speed-p.reaction,
            (len(ball)-1-k)*p.dt-np.linalg.norm(path[k]-ball[-1],axis=1).min()/p.speed-p.reaction]
    metrics=dict(first=gaps[0],second=gaps[1],first_margin=float(margin[0]),second_margin=float(margin[1]),
                 integral=float(np.trapezoid(risk,dx=p.dt)),peak=max(risk),switches=switches,
                 movement=float(np.linalg.norm(np.diff(path,axis=0),axis=2).sum()),
                 open_seconds=float(sum(r["open"] for r in trail[1:])*p.dt),
                 goal_side=float(np.mean([r["side"] for r in trail])),
                 new_zones=int(sum((np.array(trail[-1]["zones"])>3)&(np.array(trail[0]["zones"])<=3))),
                 conflicts=clashes,first_close=int(gaps[0]<=2),second_close=int(gaps[1]<=2))
    return dict(metrics=metrics,trail=trail,k=k,dt=p.dt)


def rank(rows):
    keys=["first","second","integral","peak","movement","switches","conflicts","new_zones"]
    x=np.array([[rows[name][key] for key in keys] for name in rows])
    z=(x-x.min(0))/np.maximum(np.ptp(x,axis=0),1e-8)
    scores=z@np.array([.17,.2,.16,.12,.06,.04,.19,.06])
    return sorted([(float(scores[i]),name,bool(not np.any((x<=v).all(1)&(x<v).any(1))))
                   for i,(name,v) in enumerate(zip(rows,x))])
