"""Matched residual movement baselines using the SetPiece attention layer."""
import torch
from torch import nn
from .networks import Layer,D2


class Motion(nn.Module):
    def __init__(self,kind="gatv2",symmetric=True,temporal=True,velocity=True):
        super().__init__()
        self.symmetric=symmetric
        self.velocity=velocity
        self.enc=nn.Linear(6,32)
        self.layer=Layer(kind)
        self.cell=nn.GRUCell(32,32) if temporal else None
        self.head=nn.Linear(32,6)

    def forward(self,pos,vel,team,mask):
        # B,T,N,2. Pitch-centered inputs. One shared encoder for each reflected view.
        b,t,n,_=pos.shape
        if self.cell is None:
            pos,vel,mask=pos[:,-1:],vel[:,-1:],mask[:,-1:]
            t=1
        sign=pos.new_tensor(D2 if self.symmetric else D2[:1])
        g=len(sign)
        active=mask[None].expand(g,-1,-1,-1).reshape(-1,n)
        def views(x):
            return (x[None]*sign[:,None,None,None]).reshape(-1,n,2).masked_fill(~active[...,None],0)
        x=views(pos)
        v=views(vel) if self.velocity else torch.zeros_like(x)
        teams=team[None,:,None,:].expand(g,b,t,n).reshape(-1,n)
        h=self.enc(torch.cat([x/50,v/6,teams[...,None],active[...,None]],-1))
        dx=x[:,None]-x[:,:,None]
        dv=v[:,None]-v[:,:,None]
        distance=dx.norm(dim=-1)
        e=torch.cat([dx/30,dv/8,(distance/30)[...,None],
                     (teams[:,None]==teams[:,:,None])[...,None],(distance<2)[...,None]],-1)
        valid=(active[:,None]&active[:,:,None])|torch.eye(n,dtype=torch.bool,device=x.device)
        z=self.layer(h,e,valid).reshape(g*b,t,n,32)
        if self.cell is not None:
            state=torch.zeros_like(z[:,0]).reshape(-1,32)
            m=active.reshape(g*b,t,n)
            for i in range(t):
                proposed=self.cell(z[:,i].reshape(-1,32),state)
                state=torch.where(m[:,i].reshape(-1,1),proposed,state)
        else:
            state=z[:,0]
        correction=self.head(state).reshape(g,b,n,3,2)
        pred=(correction*sign[:,None,None,None]).mean(0)
        if self.velocity:
            pred=pred+vel[:,-1,:,None]*pos.new_tensor([.4,.8,1.2])[:,None]
        return pred.masked_fill(~mask[:,-1,:,None,None],0)
