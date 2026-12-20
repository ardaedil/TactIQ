"""Hypothetical ball-center coordinates in metres. Player motion is piecewise linear."""
import numpy as np
from dataclasses import dataclass

R=.11
G=9.81
# Inclusive center envelopes. Heading includes a generic jump allowance.
BODY=(("foot",.11,.52,.86),("leg",.52,.99,.57),
      ("torso",.99,1.64,.38),("head",1.64,2.45,.45),("hands",.11,2.72,1.06))


@dataclass(frozen=True)
class Flight:
    drag:float=0.
    spin:float=0.
    bounce:float=.53
    friction:float=1.65
    dt:float=.01


def launch(target,duration):
    if duration<=0:raise ValueError("duration")
    x=np.array([104.8,67.85,R])
    return x,(np.asarray(target)-x)/duration+[0,0,G*duration/2]


def advance_ball(x,v,h,p=Flight()):
    v=v.copy()
    if x[2]<=R+1e-8 and v[2]<=0:
        speed=np.linalg.norm(v[:2])
        v[2]=0
        decel=min(speed,p.friction*h)
        if speed:
            x=x+v*min(h,speed/max(p.friction,1e-12))*(1-decel/(2*speed))
            v*=1-decel/speed
        return x,v,"roll"
    a=-p.drag*v+np.array([-v[1]*p.spin,v[0]*p.spin,-G])
    end=x+h*(v+.5*h*a)
    if end[2]<R:
        # Split at ground contact, then integrate the remainder.
        b=v[2]
        t=np.clip((-b-np.sqrt(max(0,b*b-2*a[2]*(x[2]-R))))/a[2],0,h)
        x=x+t*(v+.5*t*a);x[2]=R
        v=v+t*a;v[2]*=-p.bounce
        if v[2]<.45:v[2]=0
        v[:2]*=.83
        x,v,_=advance_ball(x,v,h-t,p) if h>t+1e-10 else (x,v,"bounce")
        return x,v,"bounce"
    return end,v+h*a,"flight"


def boundary(x,y):
    hits=[]
    for axis,limit in enumerate((105,68)):
        if y[axis]<0 or y[axis]>limit:
            u=((limit if y[axis]>limit else 0)-x[axis])/(y[axis]-x[axis])
            hits.append((u,axis))
    if not hits:return None
    u,axis=min(hits)
    q=x+u*(y-x)
    return float(u),"goal-plane" if axis==0 and abs(q[1]-34)<=3.66-R and q[2]<=2.44-R else "out"


def swept(x,y,players,next_players,keeper,reach,exclude=()):
    """Analytic intersection with upright cylinders on each integration chord."""
    dz=y[2]-x[2]
    low,high=sorted((x[2],y[2]))
    if low>2.72+reach or high<R:return []
    rel=x[:2]-players
    delta=y[:2]-next_players-rel
    aa=(delta**2).sum(1)
    bb=(rel*delta).sum(1)
    cc=(rel**2).sum(1)
    possible=cc<=(1.07+np.sqrt(aa))**2
    result={}
    for i in np.flatnonzero(possible):
        if i in exclude:continue
        for part,z0,z1,r in BODY:
            if part=="hands" and i!=keeper:continue
            if part in ("hands","head"):z1+=reach
            if low>z1 or high<z0:continue
            u,w=sorted(((z0-x[2])/dz,(z1-x[2])/dz)) if dz else (0.,1.)
            if aa[i]<1e-14:
                if cc[i]>r*r:continue
                a,b=0.,1.
            else:
                disc=bb[i]**2-aa[i]*(cc[i]-r*r)
                if disc<0:continue
                a,b=((-bb[i]-np.sqrt(disc))/aa[i],(-bb[i]+np.sqrt(disc))/aa[i])
            t=max(0.,a,u)
            if t>min(1.,b,w)+1e-10:continue
            q=x+(y-x)*t
            if part=="hands" and not (88.5<=q[0]<=105 and abs(q[1]-34)<=20.16):continue
            if i not in result or t<result[i]["u"]:
                result[i]=dict(i=int(i),part=part,u=float(t),vertical=float(z1-q[2]),
                               lateral=float(r-np.linalg.norm(rel[i]+t*delta[i])))
    return sorted(result.values(),key=lambda c:(c["u"],c["i"]))


def response(incoming,motion,defends,part,angle,power):
    """Branch by body surface and team. No specified recipient or target coordinates."""
    if part in ("torso","leg"):
        kind="deflection"
        v=np.r_[incoming[:2]*.38+motion*.65,abs(incoming[2])*.28]
    else:
        if defends:
            kind="punch" if part=="hands" else "defensive header" if part=="head" else "clearance"
            direction=np.array([-1.,np.sin(angle)*.7])
        else:
            kind="flick" if part=="head" else "foot"
            direction=np.array([.65,-.76]) if part=="head" else np.array([1.,0.])
            c,s=np.cos(angle),np.sin(angle)
            direction=np.array([[c,-s],[s,c]])@direction
        speed=np.clip(np.linalg.norm(incoming)*.67+2,5,18)*power
        v=np.r_[direction/np.linalg.norm(direction)*speed+.3*motion,
                speed*(.41 if defends else .08)]
    return kind,v
