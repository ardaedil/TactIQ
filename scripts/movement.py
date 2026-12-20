"""Re-run the fixed seven-match experiment on separately prepared, licensed records."""
import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("input", type=Path)
parser.add_argument("--output", type=Path, default=Path("outputs/movement"))
args = parser.parse_args()
D = args.output
D.mkdir(parents=True, exist_ok=True)
from tactiq.setpiece.motion13 import Motion
import torch,time
torch.manual_seed(13)
torch.set_num_threads(3)
device='cuda' if torch.cuda.is_available() else 'cpu'
rows=[json.loads(x) for x in args.input.read_text().splitlines()]
rows=[r for r in rows if r['source']=='Bassek et al. DFL']
if len(rows)!=48 or len(set(r['match'] for r in rows))!=7:
    raise ValueError('Expected 48 corners across seven matches')
matches=np.array([r['match'] for r in rows])
x=np.zeros((len(rows),55,24,2),np.float32);team=np.zeros((len(rows),24),np.float32);mask=np.zeros(x.shape[:-1],bool)
for j,r in enumerate(rows):
 ids=sorted(set.union(*(set(g['nodes']) for g in r['players'][:25])))
 for t,g in enumerate(r['players'][:55]):
  for k,id in enumerate(ids):
   if id in g['nodes']:
    z=g['nodes'][id];x[j,t,k]=z['xy'];team[j,k]=z['team'];mask[j,t,k]=True
def tensor(z):return torch.as_tensor(z,device=device)
x,team,mask=map(tensor,[x,team,mask])
times=[16,20,24]
pos=x[:,times];vel=(pos-x[:,[12,16,20]])/.16
observed=mask[:,times]&mask[:,[12,16,20]]
good=mask[:,12:55].all(1)
targets=(x[:,[34,44,54]]-x[:,24:25]).transpose(1,2)
print('player windows',good.sum().item())
h=tensor(np.array([.4,.8,1.2],np.float32))[:,None]
trend=torch.einsum('t,btnc->bnc',torch.arange(-5,6,device=device,dtype=x.dtype),x[:,14:25])*25/110
def error(pred,y,m):
 return ((pred-y).norm(dim=-1)*m[...,None]).sum(1)/m.sum(1,keepdim=True)
scores={}
for label,pred in [('hold',torch.zeros_like(targets)),('velocity',vel[:,-1,:,None]*h),('trend',trend[:,:,None]*h)]:
 e=error(pred,targets,good).cpu().numpy()
 scores[label]=dict(folds=[e[matches==m].mean(0).tolist() for m in sorted(set(matches))],params=0,seconds=0)
for name,cfg in [('MLP',('mlp',False,False)),('GCN',('gcn',False,False)),('GATv2',('gatv2',False,False)),('D2',('gatv2',True,False)),('GRU',('mlp',False,True)),('D2-GRU',('gatv2',True,True)),('no velocity',('gatv2',True,True,False)),('no D2',('gatv2',False,True))]:
 start=time.perf_counter();folds=[]
 for index,m in enumerate(sorted(set(matches))):
  torch.manual_seed(131+index)
  test=tensor(matches==m);train=~test
  model=Motion(*cfg).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.002)
  for epoch in range(12):
   model.train()
   opt.zero_grad()
   out=model(pos[train],vel[train],team[train],observed[train])
   loss=error(out,targets[train],good[train]).mean()
   loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),2);opt.step()
  model.eval()
  with torch.no_grad():
   out=model(pos[test],vel[test],team[test],observed[test])
   folds.append(error(out,targets[test],good[test]).mean(0).cpu().tolist())
 scores[name]=dict(folds=folds,seconds=time.perf_counter()-start,params=sum(p.numel() for p in model.parameters()))
 print(name,np.mean(folds,0),scores[name]['seconds'],flush=True)
 (D/'learning14.partial.json').write_text(json.dumps(scores))
for name,r in scores.items():
 e=np.array(r['folds']);ix=np.random.default_rng(13).integers(7,size=(3000,7))
 r['means']=e.mean(0).tolist()
 r['ci']=np.percentile(e[ix].mean(1),[2.5,97.5],axis=0).tolist()
 r['delta_ci']=np.percentile((e-np.array(scores['velocity']['folds']))[ix].mean(1),[2.5,97.5],axis=0).tolist()
(D/'learning14.json').write_text(json.dumps(dict(scores=scores,matches=sorted(set(matches)),players=int(good.sum())),indent=2))
