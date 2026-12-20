"""Private data conversion and evidence integrity. No network I/O."""
import json
from pathlib import Path
import numpy as np

LABELS = ("first_player","first_zone","second_player","second_zone","runs","overload",
          "marking","handoff","screen","goal_side","structure")


def candidate_restart(ball, start, end, pitch=(105.,68.)):
    """Offline window alignment only. The final 10-frame check uses future coordinates."""
    t=np.arange(max(start-10,0),min(len(ball),start+3001,end+25))
    dist=np.linalg.norm(np.abs(ball[t])-np.asarray(pitch)/2,axis=1)
    for j in np.flatnonzero(dist<2.5):
        if j<5 or j>=len(t)-20:
            continue
        u=int(t[j])
        stationary=np.linalg.norm(ball[u-1]-ball[u-5])<.65
        departure=np.linalg.norm(ball[u+10]-ball[u])>2 and dist[j+10]>dist[j]+1.5
        if stationary and departure and u>=29 and u+100<len(ball):
            return u
    return None


def record(source,match,corner,kind,rights):
    return dict(version="2.1",source=source,match=str(match),corner=str(corner),kind=kind,
                license=rights,competition=None,teams=None,clock=None,angle=None,fps=None,
                coordinates=None,players=None,ball=None,contacts=None,labels=dict.fromkeys(LABELS),
                outcome=None,reviewer=None,split="quarantine")


def inventory(folder):
    for path in sorted(Path(folder).glob("*.candidates.json")):
        for row in json.loads(path.read_text()):
            if "event_id" in row:
                item=record("SkillCorner",row["match_id"],row["event_id"],"event","source terms, private audit")
                item.update(clock=dict(period=row["period"],frame=row["frame_start"]))
            else:
                item=record("StatsBomb",path.name.split(".")[0],row["uuid"],
                            "snapshot" if row["players"] else "event","Hudl open data terms")
                item.update(coordinates="StatsBomb 120x80",players=row["players"] or None)
            item["provenance"]=path.name
            yield item


def verify_splits(rows):
    seen={}
    for row in rows:
        key=(row["source"],row["match"])
        split=row["split"]
        if seen.setdefault(key,split)!=split:
            raise ValueError("split by match")
        if split in ("train","validation") and (row["kind"]!="temporal" or
                row["source"]=="private broadcast" or not row["reviewer"]):
            raise ValueError("ineligible")
    return True


def verify_claim(claim,catalog):
    # Trusted catalog fixes both language and numerical precision.
    keys={"id","claim","type","refs","measurements","counterevidence","uncertainty","alternative","verification"}
    if set(claim)!=keys or not claim["refs"] or not all(k in catalog["artifacts"] for k in claim["refs"]):
        raise ValueError("invalid references")
    canonical=catalog["claims"].get(claim["id"])
    if json.dumps(canonical,sort_keys=True)!=json.dumps(claim,sort_keys=True):
        raise ValueError("unapproved claim")
    return True


def calibration(prob,truth,bins=10):
    p,y=np.asarray(prob),np.asarray(truth)
    if p.shape!=y.shape or not p.size or not np.all((p>=0)&(p<=1)&np.isin(y,[0,1])):
        raise ValueError("invalid predictions")
    ids=np.minimum((p*bins).astype(int),bins-1)
    return dict(brier=float(np.mean((p-y)**2)),
                ece=float(sum(abs((p-y)[ids==i].sum()) for i in range(bins))/p.size))


def agreement(pairs):
    """Input pairs must be aligned to the same neutral review prompt before unblinding."""
    if not pairs:
        raise ValueError("paired reviews required")
    times,points,entities=[],[],[]
    labels=[]
    for a,b in pairs:
        if a["reviewer"]==b["reviewer"] or (a["case"],a["angle"])!=(b["case"],b["angle"]):
            raise ValueError("need distinct reviewers and same case and camera")
        labels.append((a["type"],b["type"]))
        if "Unobservable" in labels[-1]:
            continue
        times.append(abs(a["frame"]-b["frame"]))
        if a.get("point") and b.get("point"):
            points.append(float(np.hypot(*(a["point"][k]-b["point"][k] for k in ("x","y")))))
        x,y=({s.strip() for s in r["players"].split(",") if s.strip()} for r in (a,b))
        if x and y:
            entities.append(len(x&y)/len(x|y))
    x,y=zip(*labels)
    observed=sum(i==j for i,j in labels)/len(labels)
    chance=sum(x.count(k)*y.count(k) for k in set(x+y))/len(labels)**2
    return dict(n=len(labels),agreement=observed,
                kappa=None if chance==1 else (observed-chance)/(1-chance),
                frame_errors=times,point_errors_px=points,player_jaccard=entities)
