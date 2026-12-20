"""Candidate intervals from offline 25 Hz provider trajectories. Never training labels."""
import numpy as np


def propose(row):
    if row["source"]!="Bassek et al. DFL" or row["fps"]!=25:
        raise ValueError("expected DFL")
    players,ball=row["players"],row["ball"]
    if len(players)!=len(ball) or any(b["frame"]!=row["clock"]["frame"]+i-25 or
                b["frame"]!=players[i]["frame"] for i,b in enumerate(ball)):
        raise ValueError("alignment")
    pool=[]
    for i in range(32,len(ball)-3):
        seq=[ball[j]["xy"] for j in (i-3,i,i+3)]
        if any(v is None for v in seq):continue
        a,p,b=np.asarray(seq)
        u,v=(p-a)/.12,(b-p)/.12
        speed=np.linalg.norm(u)
        if not 3<speed<42 or np.linalg.norm(v)>42:continue
        turn=np.arccos(np.clip(u@v/max(.01,speed*np.linalg.norm(v)),-1,1))
        dv=np.linalg.norm(u-v)
        if dv<4 and turn<.45:continue
        nearby=[]
        for k,n in players[i]["nodes"].items():
            d=np.linalg.norm(n["xy"]-p)
            if d>1.5:continue
            movement=None if n["v"] is None else float(np.linalg.norm(n["v"]))
            if movement is not None and movement>12:continue
            nearby.append(dict(id=k,distance=float(d),speed=movement,team=n["team"]))
        if not nearby:continue
        nearby.sort(key=lambda z:z["distance"])
        pool.append(dict(index=i,interval=[i-3,i+3],position=p.tolist(),change=float(dv),
                         turn=float(turn),nearby=nearby,status="automated candidate",body=None,
                         score=float(min(dv,20)/20+turn/np.pi+1-nearby[0]["distance"]/1.5)))
    kept=[]
    for item in sorted(pool,key=lambda z:-z["score"]):
        if all(abs(z["index"]-item["index"])>7 for z in kept):kept.append(item)
    return sorted(kept,key=lambda z:z["index"])
