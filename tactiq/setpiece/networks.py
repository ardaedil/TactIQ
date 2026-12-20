"""SetPiece: single-graph operations, no padding or inferred roster slots."""
from dataclasses import dataclass, replace
import torch
from torch import nn

D2 = ((1,1),(-1,1),(1,-1),(-1,-1))


@dataclass(frozen=True)
class Corner:
    ids: tuple
    xy: torch.Tensor
    v: torch.Tensor
    attack: torch.Tensor
    confidence: torch.Tensor
    goal: torch.Tensor
    delivery: torch.Tensor
    keeper: torch.Tensor  # -1 unknown
    taker: int = -1

    def reflect(self, g):
        sign = self.xy.new_tensor(g)
        center = self.xy.new_tensor([52.5,34])
        flip = lambda p: center + sign*(p-center)
        return replace(self, xy=flip(self.xy), goal=flip(self.goal), delivery=flip(self.delivery), v=self.v*sign)

    def features(self, mode="full"):
        n = len(self.ids)
        if n < 2 or len(set(self.ids)) != n or self.xy.shape != (n,2):
            raise ValueError("invalid roster")
        norm = self.xy.new_tensor([52.5,34])
        vel = self.v.nan_to_num()
        distance = lambda x: x.norm(dim=-1)
        x = torch.column_stack((self.xy/norm-1,vel/8,self.attack,self.confidence,self.keeper==1,
                                self.keeper<0, torch.arange(n,device=self.xy.device)==self.taker,
                                self.v.isnan().any(-1),distance(self.xy-self.goal)/105,
                                distance(self.xy-self.delivery)/105))
        if not torch.isfinite(x).all() or not ((self.attack==0)|(self.attack==1)).all():
            raise ValueError("unobserved position or team")
        diff = lambda a:a[None,:,:]-a[:,None,:]
        d = distance(diff(self.xy))
        same = self.attack[:,None]==self.attack[None,:]
        e = torch.cat((diff(self.xy)/norm, diff(vel)/8, (d/30)[...,None],
                       same[...,None],(d<2)[...,None]),-1)
        mask = torch.eye(n,dtype=torch.bool,device=x.device)
        if mode=="full":
            mask = torch.ones_like(mask)
        elif mode=="radius":
            mask = d<=10
        elif mode=="opponents":
            mask = mask | ~same
        elif mode=="knn":
            mask = d<=d.kthvalue(min(n,5)).values[:,None]
        else:
            raise ValueError(mode)
        return x,e,mask

    def pyg(self, mode="full"):
        from torch_geometric.data import Data
        x,e,mask = self.features(mode)
        return Data(x=x,edge_index=mask.nonzero().T.flip(0),edge_attr=e[mask])


class Layer(nn.Module):
    def __init__(self, kind, width=32, heads=8):
        super().__init__()
        self.kind, self.h = kind, heads
        self.q, self.k, self.v = [nn.Linear(width,width) for _ in range(3)]
        self.edge = nn.Linear(7,width)
        self.a = nn.Parameter(torch.randn(heads,width//heads)*.2)
        self.norm = nn.LayerNorm(width)

    def forward(self,x,e,mask):
        B,N,W = x.shape
        if self.kind=="mlp":
            z = self.v(x)
        elif self.kind=="gcn":
            inv = mask.sum(-1).float().rsqrt()
            z = (mask*inv[:,:,None]*inv[:,None,:]) @ self.v(x)
        else:
            pair = self.q(x)[:,:,None]+self.k(x)[:,None]+self.edge(e)
            pair = pair.reshape(B,N,N,self.h,-1)
            act = nn.functional.leaky_relu
            logits = (act(pair,.2)*self.a).sum(-1) if self.kind=="gatv2" else act((pair*self.a).sum(-1),.2)
            weights = logits.masked_fill(~mask[...,None],-torch.inf).softmax(2)
            z = torch.einsum("bijh,bjhd->bihd",weights,self.v(x).reshape(B,N,self.h,-1)).reshape(B,N,W)
        return self.norm(x+nn.functional.elu(z))


class Network(nn.Module):
    def __init__(self,kind="gatv2", symmetry=False, mode="full"):
        super().__init__()
        if kind not in ("mlp","gcn","gat","gatv2"):
            raise ValueError(kind)
        self.symmetry,self.mode = symmetry,mode
        self.encoder = nn.Linear(12,32)
        self.layers = nn.ModuleList(Layer(kind) for _ in range(4))
        self.mix = nn.ModuleList(nn.Linear(32,32,bias=False) for _ in range(4)) if symmetry else []
        self.receiver = nn.Linear(32,1)
        self.shot = nn.Linear(64,1)

    def encode(self,c):
        views = [c.reflect(g) for g in D2] if self.symmetry else [c]
        x,e,m = map(torch.stack,zip(*(v.features(self.mode) for v in views)))
        h = self.encoder(x)
        for i,layer in enumerate(self.layers):
            h = layer(h,e,m)
            if self.symmetry:
                h = h+self.mix[i](h.mean(0))
        return h

    def forward(self,c):
        h = self.encode(c)
        pooled = h.mean(0)
        logits = self.receiver(pooled).flatten()
        if c.taker>=0:
            logits = logits.masked_fill(torch.arange(len(c.ids),device=h.device)==c.taker,-torch.inf)
        conditional = self.shot(torch.cat([pooled,pooled.mean(0).expand_as(pooled)],1)).flatten()
        shot = logits.softmax(0) @ conditional.sigmoid()
        signs = h.new_tensor(D2 if self.symmetry else D2[:1])
        vectors = (h[:,:,:2]*signs[:,None]).mean(0)
        return logits,shot,vectors
