"""Causal interaction experiment. Inputs are one pre-delivery snapshot and a launch."""
from itertools import product
from dataclasses import asdict
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
from .dynamic import Params,advance,roles,limit,POSTS,GOAL,PLANS
from .constrained import safe,audit
from .ball_physics import Flight,launch,swept,advance_ball,boundary,response,BODY

GRID=list(product((39.,34.,29.),(1.4,1.6,1.8),(1.2,1.85,2.5)))
POLICIES=PLANS+("greedy",)


def play(a,d,keeper,plan,scene,rep=0,step=.01,seconds=3.2):
    if plan not in POLICIES or not (0<step<=.02):raise ValueError("configuration")
    rng=np.random.default_rng(13000+100*scene+rep)
    def jitter(r):return rng.uniform(-r,r) if rep else 0.
    p=Params(speed=6+jitter(.7),reaction=.3+jitter(.1),accel=4+jitter(.6),switch=1.5+jitter(.6))
    f=Flight(drag=.025+jitter(.015),spin=jitter(.04),dt=step)
    reach=jitter(.14)
    angle=jitter(.65)
    power=1+jitter(.22)
    y,duration,z=GRID[scene]
    duration+=jitter(.09)
    target=np.array([99+jitter(.6),y+jitter(.7),z+jitter(.25)])
    ball,bv=launch(target,duration)
    # Linear drag compensation for the nominal flight. Spin remains uncertain.
    bv[:2]*=1+.5*f.drag*duration
    x=np.vstack([d,keeper,a]).astype(float)
    n=len(d);cut=n+1
    if rep:x+=rng.normal(size=2)*.12+rng.normal(size=x.shape)*.18
    start=x.copy()
    v=x*0
    # Unknown pre-kick momentum enters as bounded intended movement, not measured velocity.
    intent=rng.normal(size=a.shape)*.6 if rep else np.zeros_like(a)
    check=audit([x,x],p)
    out=dict(scene=scene,rep=rep,policy=plan,params=asdict(p),flight=asdict(f),reach=reach,
             angle=angle,power=power,cut=cut,events=[],steps=[],trace=[],check=check,
             duration=duration,target=target.tolist(),terminal="initial" if not check["passed"] else "horizon")
    if not check["passed"]:return out
    prev=None;switches=0;immune={};label="flight"
    def record(t,idx):
        a=x[cut:];d=x[:cut]
        dist=cdist(a,d);uncovered=dist.min(1)>2.5
        zones=cdist(POSTS,d).min(1)
        risk=float((np.exp(-np.linalg.norm(a-GOAL,axis=1)/10)*uncovered).sum()+.25*np.maximum(zones-3,0).sum())
        out["steps"].append(dict(t=t,x=x.tolist(),v=v.tolist(),b=ball.tolist(),bv=bv.tolist(),state=label,
            risk=risk,zones=zones.tolist(),slots=None if idx is None else idx.tolist(),
            open=np.flatnonzero(uncovered).tolist(),goal_side=float(np.mean(d[dist.argmin(1),0]>=a[:,0]))))
    record(0,None)
    stopped=False
    for frame in range(round(seconds/p.dt)):
        t=frame*p.dt
        a=x[cut:];d=x[:n]
        seen=[e for e in out["events"] if e["t"]+p.reaction<=t]
        if seen:
            e=seen[-1];q=np.array(e["xyz"][:2])+np.array(e["out"][:2])*min(.9,t-e["t"]+.32)
            q=np.clip(q,[87,20],[104,49])
        else:q=target[:2]
        goals=start[cut:].copy()+intent
        destinations=np.vstack([q,POSTS,[94,34]])
        ii,jj=linear_sum_assignment(cdist(start[cut:],destinations))
        goals[ii]=destinations[jj]+intent[ii]
        goals+=limit(a-d[cdist(a,d).argmin(1)],1.2)
        dest=start[:n].copy()
        if plan!="hold":
            slots,idx=roles("handoff" if plan=="greedy" else plan,a,d,q,None if plan=="greedy" else prev,p)
            if prev is not None:
                if plan in ("man","zone","hybrid","cover") or (plan!="greedy" and (frame+1)%3):idx=prev
                switches+=int(sum(idx!=prev))
            prev=idx
            dest[idx>=0]=slots[idx[idx>=0]]
            if plan=="cover":dest[idx>=len(a),0]=103.
        gk=np.clip(q,[101,30.5],[104.5,37.5])
        w=advance(x,v,np.vstack([dest,gk,goals]),p)[1]
        lock=cut if plan=="hold" or t<p.reaction else 0
        w[:lock]=0
        v=safe(x,v,w,lock,p,"joint")
        elapsed=0.
        while elapsed<p.dt-1e-9:
            h=min(step,p.dt-elapsed);now=t+elapsed
            last=x+elapsed*v
            end,vel,state=advance_ball(ball,bv,h,f)
            line=boundary(ball,end)
            candidates=swept(ball,end,last,last+h*v,n,reach,immune.keys())
            if candidates and (not line or candidates[0]["u"]<line[0]):
                u=candidates[0]["u"];h*=u
                ball,bv,state=advance_ball(ball,bv,h,f)
                eligible=[c for c in candidates if abs(c["u"]-u)<1e-7]
                # Simultaneous touches stay unresolved. No advantage by ID ordering.
                actor=eligible[0]["i"]
                spot=last+h*v
                rivals=np.flatnonzero((np.linalg.norm(spot-ball[:2],axis=1)<1.25)&
                                      ((np.arange(len(x))<cut)!=(actor<cut)))
                kind,after=response(bv,v[actor],actor<cut,eligible[0]["part"],angle,power)
                if len(eligible)>1 or len(out["events"])>=3:
                    kind="unresolved";after=bv.copy();stopped=True;out["terminal"]="unresolved"
                event=dict(t=float(now+h),xyz=ball.tolist(),incoming=bv.tolist(),out=after.tolist(),
                    actor=actor,part=eligible[0]["part"],kind=kind,eligible=eligible,opposition=rivals.tolist(),
                    xy=spot[actor].tolist(),motion=v[actor].tolist(),team="defense" if actor<cut else "attack")
                out["events"].append(event)
                bv=after;immune[actor]=now+h
                state="contact"
            elif line:
                # Bounce changes horizontal speed inside a chord. Locate the first crossing.
                lo,hi=0.,h
                for _ in range(24):
                    mid=(lo+hi)*.5
                    endpoint=advance_ball(ball,bv,mid,f)[0]
                    if boundary(ball,endpoint):hi=mid
                    else:lo=mid
                h=hi;last_ball=ball
                ball,bv,state=advance_ball(ball,bv,h,f)
                out["terminal"]=boundary(last_ball,ball)[1];stopped=True
            else:ball,bv=end,vel
            elapsed+=h
            for i in list(immune):
                if np.linalg.norm(last[i]+h*v[i]-ball[:2])>1.08:del immune[i]
            out["trace"].append([float(now+h),*ball.tolist(),*bv.tolist(),state])
            label=state
            if stopped:break
        x=x+v*p.dt
        record(t+p.dt,prev)
        if stopped:break
    path=np.array([s["x"] for s in out["steps"]])
    out["check"]=audit(path,p)
    out["switches"]=switches
    return out


def verify(r):
    """Reintegrate flight chords and independently check event geometry and player paths."""
    if not r["steps"]:return ["initial"]
    f=Flight(**r["flight"]);steps=r["steps"]
    path=np.array([z["x"] for z in steps])
    errors=[]
    if not audit(path,Params(**r["params"]))["passed"]:errors.append("motion")
    b=np.array(steps[0]["b"]);v=np.array(steps[0]["bv"]);t=0.;k=0
    for row in r["trace"]:
        h=row[0]-t
        if h<0 or h>f.dt+1e-7:errors.append("time");break
        b,v,state=advance_ball(b,v,h,f);t=row[0]
        if np.linalg.norm(b-row[1:4])>1e-6:errors.append("discontinuity")
        if row[-1]=="contact":
            if k>=len(r["events"]):return errors+["missing event"]
            e=r["events"][k];k+=1
            j=min(int(t/.1),len(path)-2);alpha=(t-.1*j)/.1
            actor=e["actor"];q=path[j,actor]*(1-alpha)+path[j+1,actor]*alpha
            if abs(t-e["t"])>1e-6 or np.linalg.norm(b-e["xyz"])>1e-6 or np.linalg.norm(v-e["incoming"])>1e-6:errors.append("event time/state")
            _,z0,z1,radius=next(u for u in BODY if u[0]==e["part"])
            if e["part"] in ("hands","head"):z1+=r["reach"]
            if np.linalg.norm(q-b[:2])>radius+.001 or not z0-.001<=b[2]<=z1+.001:errors.append("envelope")
            if e["part"]=="hands" and (actor!=r["cut"]-1 or b[0]<88.5 or abs(b[1]-34)>20.16):errors.append("hands")
            if e["kind"]!="unresolved":
                kind,v=response(v,(path[j+1,actor]-path[j,actor])/.1,actor<r["cut"],e["part"],r["angle"],r["power"])
                if e["kind"]!=kind:errors.append("response")
            if np.linalg.norm(v-e["out"])>1e-5:errors.append("outgoing")
        if np.linalg.norm(v-row[4:7])>1e-5 or np.linalg.norm(v)>45:errors.append("speed")
    if k!=len(r["events"]):errors.append("unused event")
    if r["terminal"] in ("out","goal-plane"):
        if min(abs(b[0]),abs(b[1]),abs(105-b[0]),abs(68-b[1]))>.002:errors.append("boundary")
        goal=min(abs(b[0]),abs(105-b[0]))<.002 and abs(b[1]-34)<=3.55 and b[2]<=2.33
        if goal!=(r["terminal"]=="goal-plane"):errors.append("goal")
    elif r["terminal"]=="unresolved":
        if not k or r["events"][-1]["kind"]!="unresolved":errors.append("terminal")
    elif r["terminal"]!="horizon":errors.append("terminal")
    return sorted(set(errors))


def metrics(r):
    issues=verify(r)
    events=r["events"]
    z=dict(errors=issues,terminal=r["terminal"],contacts=[e["team"]+" "+e["kind"] for e in events],
           contested=any(e["opposition"] for e in events),cost=2.)
    if issues:return z
    s=r["steps"];path=np.array([u["x"][:r["cut"]] for u in s])
    first=int(bool(events) and events[0]["team"]=="defense")
    second=int(len(events)>1 and events[1]["team"]=="defense")
    attacks=sum(e["team"]=="attack" for e in events)
    travel=float(np.linalg.norm(np.diff(path,axis=0),axis=2).sum())
    exposure=float(np.trapezoid([e["risk"] for e in s],dx=.1))
    new=int(sum((np.array(s[-1]["zones"])>3)&(np.array(s[0]["zones"])<=3)))
    danger=float(max(np.exp(-np.linalg.norm(np.array(b[1:3])-GOAL)/8) for b in r["trace"]))
    cost=.2*(1-first)+.1*(1-second)+.15*min(1,attacks/2)+.15*exposure/(exposure+3)+.1*travel/(travel+30)+.1*new/(1+new)+.1*danger+.1*r["switches"]/(5+r["switches"])
    z.update(first=first,second=second,attacks=attacks,travel=travel,exposure=exposure,new=new,
             switches=r["switches"],danger=danger,cost=float(cost))
    return z
