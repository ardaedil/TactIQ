"""Position-only corner hypotheses in metres. Attack points toward x=105, delivery from y=68."""
from itertools import combinations, product

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist, pdist

ZONES = ("near", "central", "far", "spot", "second", "edge")
CENTERS = np.array([[102,39],[102,34],[102,29],[94,34],[91,41],[88.5,34]])
IMPORTANCE = np.array([1.,1.,1.,.75,.5,.4])


def region(p):
    x,y = p
    if x >= 99.5:
        return 0 if y > 36.5 else 2 if y < 31.5 else 1
    if x <= 90:
        return 5
    return 3 if abs(y-34)<=5 else 4


def spatial(a,d,keeper,visible=None,quality=1.):
    """Compare ground access to representative points. No fitted outcome labels."""
    da,dd = cdist(CENTERS,a),cdist(CENTERS,d)
    g = np.linalg.norm(CENTERS-keeper,axis=1)
    margin = (np.minimum(dd.min(1),g+1)-da.min(1))/5
    runs = CENTERS-[105,68]
    t = np.clip(((d-[105,68])@runs.T)/(runs*runs).sum(1),0,1)
    path = np.linalg.norm(d[:,None]-[105,68]-t[...,None]*runs,axis=2).min(0)
    balance = (da<4).sum(1)-(dd<4).sum(1)
    risk = IMPORTANCE*(np.exp(-da.min(1)/5)+np.clip(.5+margin/2,0,1)
                       +np.clip(balance,0,2)/2+.25*np.minimum(path/3,1))
    if visible is not None:
        risk = np.where(visible,risk,np.nan)
    return dict(threat=risk, arrival=margin, overload=balance, lane=path,
                guard=dd.min(1),confidence=quality)


def assignment(a,d,mode):
    dist = cdist(a,d)
    if mode=="nearest":
        return dist.argmin(1)
    if mode not in ("unique","hybrid"):
        raise ValueError(mode)
    costs = dist
    if mode=="hybrid":
        # Three protected goalmouth slots. Unassigned defenders can remain free.
        costs = np.vstack([dist,cdist(CENTERS[:3],d)])
        dummy = np.repeat(np.r_[np.full(len(a),5.),np.full(3,9.)][:,None],len(costs),axis=1)
        costs = np.hstack([costs,dummy])
    i,j = linear_sum_assignment(costs)
    slots = np.full(len(costs),-1)
    slots[i] = np.where(j<len(d),j,-1)
    return slots


def metrics(a,d,g,mode="hybrid"):
    slots = assignment(a,d,mode)
    marks = slots[:len(a)]
    gaps = np.where(marks<0,6.,cdist(a,d)[np.arange(len(a)),marks])
    weights = 1/(3+np.linalg.norm(a-[105,34],axis=1))
    z = spatial(a,d,g)
    return dict(slots=slots.tolist(),gaps=gaps.tolist(),
                conflicts=int(len(marks[marks>=0])-len(set(marks[marks>=0]))),
                uncovered=int(sum(gaps>3)),weighted_gap=float(np.average(gaps,weights=weights)),
                high_covered=int(sum(z["guard"][:3]<=3)),worst_s=float(max(z["arrival"][:3])),
                rms=float(np.sqrt(((d-d.mean(0))**2).sum(1).mean())),
                threat=z["threat"].tolist(),guard=z["guard"].tolist())


def feasible(d,new,g,budget):
    travel=np.linalg.norm(new-d,axis=1)
    if max(travel)>budget+1e-8 or travel.sum()>2.5 or (new<0).any() or (new>[105,68]).any():
        return False
    for u in np.linspace(0,1,9):
        if (pdist(np.vstack([d+u*(new-d),g]))<np.minimum(.85,pdist(np.vstack([d,g])))-1e-7).any():
            return False
    return True


def propose(a,d,g,seconds):
    """Prospective search. Accept only pre-kick arrays and available time."""
    if not 0<seconds<=2:
        raise ValueError("invalid preparation time")
    budget=min(1.,max(0,seconds-.35)**2)
    original=metrics(a,d,g)
    targets=np.vstack([a,CENTERS[:3]])
    moves=[]
    for k,j in enumerate(original["slots"]):
        if j<0:
            continue
        v=targets[k]-d[j]
        length=np.linalg.norm(v)
        step=min(budget,length-(1.1 if k<len(a) else .2))
        if step>=.35:
            moves.append((j,v*step/length))
    best={}
    for pair in combinations(moves,2):
        for factor in product((.65,1.),repeat=2):
            new=d.copy()
            for (j,v),f in zip(pair,factor):
                new[j]+=v*f
            if not feasible(d,new,g,budget):
                continue
            if (cdist(new,a)<np.minimum(.85,cdist(d,a))-1e-6).any():
                continue
            score=metrics(a,new,g)
            if (score["uncovered"]>original["uncovered"] or score["high_covered"]<original["high_covered"]
                or score["worst_s"]>original["worst_s"]+.05
                or max(np.subtract(score["threat"],original["threat"]))>.16
                or max(np.subtract(score["guard"][:3],original["guard"][:3]))>.3
                or score["weighted_gap"]>original["weighted_gap"]+.05):
                continue
            cost=score["weighted_gap"]+.4*sum(score["threat"][:3])+.15*score["uncovered"]
            key=tuple(sorted(j for j,v in pair))
            if key not in best or cost<best[key][0]:
                best[key]=(cost,new)
    return [new for cost,new in sorted(best.values(),key=lambda x:x[0])]


def stress(a,d,g,new,sigma=.5,trials=250,seed=42):
    rng=np.random.default_rng(seed)
    delta=new-d
    gains=[]
    safe=0
    for _ in range(trials):
        aa,dd,gg=[p+rng.normal(0,sigma,p.shape) for p in (a,d,g)]
        before,after=metrics(aa,dd,gg),metrics(aa,dd+delta,gg)
        gains.append(before["weighted_gap"]-after["weighted_gap"])
        safe+=int(gains[-1]>0 and after["uncovered"]<=before["uncovered"]
                  and after["high_covered"]>=before["high_covered"]
                  and max(np.subtract(after["threat"],before["threat"]))<=.16
                  and feasible(dd,dd+delta,gg,1.)
                  and (cdist(dd+delta,aa)>=np.minimum(.85,cdist(dd,aa))-1e-6).all())
    return dict(trials=trials,narrower=int(sum(np.array(gains)>0)),joint=safe,
                percentiles=np.percentile(gains,[10,50,90]).tolist())
