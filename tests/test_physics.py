from copy import deepcopy
import json
import os
from pathlib import Path
import numpy as np
import pytest
from tactiq.setpiece.ball_physics import Flight,advance_ball,swept,boundary,launch,response
from tactiq.setpiece.joint_environment import play,verify,metrics
from tactiq.setpiece.queue13 import propose


@pytest.mark.parametrize("step",[.005,.01,.02])
def test_free_flight(step):
    target=[99.,34.,1.85]
    x,v=launch(target,1.6)
    for _ in range(round(1.6/step)):
        x,v,_=advance_ball(x,v,step)
    np.testing.assert_allclose(x,target,atol=1e-8)


def test_bounce_and_roll():
    x,v,s=advance_ball(np.array([50.,30.,.12]),np.array([2.,0.,-5.]),.02)
    assert s=='bounce' and v[2]>0 and x[2]>=.11
    x,v,s=advance_ball(np.array([50.,30.,.11]),np.array([.1,0.,0.]),.2)
    assert s=='roll' and v[0]==pytest.approx(0)


@pytest.mark.parametrize("height,body",[(.25,"foot"),(.8,"leg"),(1.2,"torso"),(2.2,"head"),(3,None)])
def test_sweep(height,body):
    x=np.array([40.,20.,height])
    p=np.array([[41.,20.]])
    hits=swept(x,x+[2.,0.,0.],p,p,None,0)
    assert (hits[0]["part"] if hits else None)==body


def test_legal_hands():
    for x,hand in [(85.,False),(101.,True)]:
        b=np.array([x,30.,2.61])
        p=np.array([[x,30.]])
        assert bool(swept(b,b,p,p,0,0))==hand


def test_competing():
    p=np.array([[99.,33.6],[99.,34.4]])
    b=np.array([99.,34.,2.])
    assert len(swept(b,b,p,p,None,0))==2


@pytest.mark.parametrize("y,z,event",[(34.,1.1,"goal-plane"),(40.,1.1,"out"),(34.,3.,"out")])
def test_boundaries(y,z,event):
    p=np.array([104.,y,z])
    assert boundary(p,p+[2,0,0])==(.5,event)


def test_intervention_changes_flight():
    v=np.array([-2.,-12.,-4.])
    a,b=[response(v,np.zeros(2),team,'head',0,1)[1] for team in [True,False]]
    assert a[0]<0<b[0]


def simple(plan='man',step=.01):
    return play(np.array([[92.,30.],[96.,32.]]),np.array([[99.,34.],[96.,37.]]),
                [104.,34.],plan,13,step=step)


def test_consistency():
    r=simple('hold')
    assert verify(r)==[] and r['events']
    x=deepcopy(r);x['events'][0]['actor']=1
    assert "envelope" in verify(x)
    x=deepcopy(r);x['trace'][5][1]+=4
    assert 'discontinuity' in verify(x)
    assert simple('hold')==r
    assert abs(simple('hold',.005)['events'][0]['t']-r['events'][0]['t'])<.005


def test_static_and_dynamic_pair():
    a,b=simple('hold'),simple()
    assert a['steps'][0]==b['steps'][0]
    assert metrics(a)['travel']==0
    assert a['steps'][5]['x'][:2]!=b['steps'][5]['x'][:2]


def test_reject_bad_starts():
    p=np.array([[99.,34.]])
    r=play(p,p,[104.,34.],'man',13)
    assert metrics(r)['cost']==2 and not r['events']


def test_annotation_source():
    with pytest.raises(ValueError):propose(dict(source='private broadcast'))


def test_motion_equivariance():
    torch = pytest.importorskip("torch")
    from tactiq.setpiece.motion13 import Motion
    net=Motion().eval()
    x=torch.randn(2,3,4,2);v=torch.randn_like(x);team=torch.rand(2,4)
    mask=torch.ones(2,3,4,dtype=torch.bool);mask[1,1,0]=False
    y=net(x,v,team,mask)
    ix=[3,2,0,1]
    torch.testing.assert_close(net(x[:,:,ix],v[:,:,ix],team[:,ix],mask[:,:,ix]),y[:,ix])
    for sign in ([1.,-1.],[-1.,1.],[-1.,-1.]):
        s=torch.tensor(sign)
        torch.testing.assert_close(net(x*s,v*s,team,mask),y*s)
    x[1,1,0]=1e5;v[1,1,0]=1e4
    torch.testing.assert_close(net(x,v,team,mask),y)
