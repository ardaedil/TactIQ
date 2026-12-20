"""Observed-only graph updates. All times in seconds, all distances in metres."""
from itertools import combinations
import numpy as np
from scipy.spatial.distance import cdist
from .collective import CENTERS, ZONES, region

GOAL=np.array([105.,34.])


def build(samples,teams,fps=30):
    history={k:[] for k in teams}
    result=[]
    for frame,row in sorted(samples.items()):
        nodes={}
        for k,team in teams.items():
            hist=history[k]
            p=row["ids"].get(k)
            age=(frame-hist[-1][0])/fps if hist else None
            node=dict(team=team,observed=p is not None,age=0 if p is not None else age,
                      xy=p,v=None,acc=None,confidence=None,uncertainty_m=None)
            nodes[k]=node
            if p is None:
                continue
            p=np.array(p)
            same=[v for v in row.get("obs",[]) if v[2]==team and np.linalg.norm(p-v[:2])<.02]
            node.update(zone=ZONES[region(p)],goal=float(np.linalg.norm(p-GOAL)),
                        zones=np.linalg.norm(p-CENTERS,axis=1).tolist(),
                        confidence=min(row["q"],same[0][3]) if same else None)
            if age and age>.13:
                hist.clear()
            old=[v for v in hist if .13<=(frame-v[0])/fps<=.35]
            if len(old)>=2:
                velocity=np.median([(p-x)*fps/(frame-t) for t,x,_ in old],axis=0)
                if np.linalg.norm(velocity)<=10:
                    node["v"]=velocity.tolist()
                    if old[0][2] is not None:
                        node["acc"]=((velocity-old[0][2])*fps/(frame-old[0][0])).tolist()
            hist.append((frame,p,node["v"]))
        active=[k for k in nodes if nodes[k]["observed"]]
        defenders=[k for k in active if teams[k]==0]
        attackers=[k for k in active if teams[k]==1]
        edges=[]
        def point(k):return np.array(nodes[k]["xy"])
        for i,j in combinations(active,2):
            delta=point(j)-point(i)
            gap=np.linalg.norm(delta)
            e=dict(pair=[i,j],type=["DD","AD","AA"][teams[i]+teams[j]],delta=delta.tolist(),
                   gap=float(gap),closing=None,relative_v=None,closest_next_half_s=None)
            if nodes[i]["v"] is not None and nodes[j]["v"] is not None:
                dv=np.subtract(nodes[j]["v"],nodes[i]["v"])
                t=np.clip(-delta@dv/max(dv@dv,.001),0,.5)
                e.update(relative_v=dv.tolist(),closing=float(-delta@dv/max(.01,gap)),
                         closest_next_half_s=float(np.linalg.norm(delta+t*dv)))
            edges.append(e)
        nearest={}
        for i in attackers:
            pairs=sorted((float(np.linalg.norm(point(i)-point(j))),j) for j in defenders)
            nodes[i]["candidates"]=[dict(id=j,gap=g,goal_side=bool(point(j)[0]>=point(i)[0]))
                                    for g,j in pairs if g<=5][:3]
            if pairs and pairs[0][0]<=4:
                nearest.setdefault(pairs[0][1],[]).append(i)
        occupancy=[]
        for z in CENTERS:
            occupancy.append([int(sum(np.linalg.norm(point(k)-z)<4 for k in group))
                              for group in (attackers,defenders)])
        xy=np.array([point(k) for k in defenders])
        result.append(dict(frame=frame,t=frame/fps,quality=row["q"],nodes=nodes,edges=edges,
                           shared={j:v for j,v in nearest.items() if len(v)>1},
                           occupancy=occupancy,n_def=len(defenders),
                           depth=float(np.ptp(xy[:,0])) if len(xy)>1 else None))
    return result


def patterns(graph):
    """Screen for candidates only. Missing or sparse rosters cannot establish a handoff."""
    events=[]
    def emit(kind,start,end,ids,zone,measure,alternative):
        events.append(dict(type=kind,start=start["t"],end=end["t"],ids=ids,region=zone,
                           frames=[start["frame"],end["frame"]],measurements=measure,
                           alternative=alternative,status="candidate",quality=min(start["quality"],end["quality"]),
                           rationale="Visible subset only. Camera fit is not identity confidence."))
    for i,r in enumerate(graph):
        if r["n_def"]<6:
            continue
        for d,aa in r["shared"].items():
            emit("competing",r,r,[d,*aa],r["nodes"][d]["zone"],
                 dict(gaps=[r["nodes"][a]["candidates"][0]["gap"] for a in aa],
                      backups=[len(r["nodes"][a]["candidates"])-1 for a in aa]),
                 "Zonal cover or an unseen marker")
        counts=np.array(r["occupancy"])
        for z in range(3):
            if counts[z,0] and not counts[z,1] and max(counts[:3,1])>=3:
                emit("imbalance",r,r,[],ZONES[z],dict(counts=r["occupancy"]),"Missing defender")
        if i<6 or r["t"]-graph[i-6]["t"]>.25:
            continue
        prev=graph[i-6]
        if prev["n_def"]<6:continue
        for a,x in r["nodes"].items():
            y=prev["nodes"][a]
            if not x["team"] or not x["observed"] or not y["observed"] or not y["candidates"]:continue
            orig=y["candidates"][0]
            if orig["gap"]>2.5 or not r["nodes"][orig["id"]]["observed"]:continue
            new=x["candidates"][0] if x["candidates"] else None
            dist=float(np.linalg.norm(np.subtract(x["xy"],y["xy"])))
            if dist>.45 and (not new or new["id"]!=orig["id"] or new["gap"]>3):
                kind="handoff" if new and new["gap"]<=2.5 else "cover_gap"
                emit(kind,prev,r,[a,orig["id"]]+([new["id"]] if new else []),x["zone"],
                     dict(previous=orig,current=new,travel=dist),"Tracker switch or zonal hold")
            d=orig["id"]
            p,q=prev["nodes"][d],r["nodes"][d]
            if dist>1 and np.linalg.norm(np.subtract(p["xy"],q["xy"]))>.6:
                for z in range(3):
                    if counts[z,1]<prev["occupancy"][z][1] and counts[z,0]>0 and np.linalg.norm(np.subtract(q["xy"],x["xy"]))<3:
                        emit("potential_decoy",prev,r,[a,d],ZONES[z],dict(travel=dist),"Ordinary tracking run")
            for b,w in r["nodes"].items():
                if not w["team"] or b==a or not w["observed"] or not p["v"] or not q["v"]:continue
                path=np.subtract(x["xy"],q["xy"])
                rel=np.subtract(w["xy"],q["xy"])
                u=rel@path/max(.01,path@path)
                if 0<u<1 and np.linalg.norm(rel-u*path)<.75 and np.linalg.norm(p["v"])-np.linalg.norm(q["v"])>.8:
                    emit("potential_screen",prev,r,[b,d,a],x["zone"],dict(offset=float(np.linalg.norm(rel-u*path))),"Crowding or voluntary braking")
    return events
