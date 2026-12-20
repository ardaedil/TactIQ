import numpy as np
import pytest
from tactiq.setpiece.collective import assignment, spatial, feasible, metrics, propose, stress, region, CENTERS

A=np.array([[94.,32],[94,34],[101,36]])
D=np.array([[95.,33],[102,29],[102,34],[102,39],[98,30],[96,36],[90,36]])
G=np.array([104.,34])


def test_exclusive():
    assert metrics(A,D,G,"nearest")["conflicts"]>0
    for mode in ("unique","hybrid"):
        assigned=assignment(A,D,mode)
        assert len(set(assigned[assigned>=0]))==sum(assigned>=0)
    assert -1 in assignment(A,D[:2],"hybrid")


def test_unknown_visibility():
    visible=np.arange(6)!=1
    assert np.isnan(spatial(A,D,G,visible)["threat"][1])
    assert [region(p) for p in CENTERS]==list(range(6))


def test_collision_and_time():
    z=D.copy()
    z[:2]=z[:2][::-1]
    assert not feasible(D,z,G,20)
    assert not propose(A,D,G,.2)
    with pytest.raises(ValueError):
        propose(A,D,G,-1)


def test_joint_and_seed():
    before=D.copy()
    for z in propose(A,D,G,1.3):
        assert sum(np.linalg.norm(z-D,axis=1)>0)==2
        assert feasible(D,z,G,1)
    assert np.array_equal(D,before)
    result=stress(A,D,G,D,trials=10)
    assert result["joint"]==result["narrower"]==0
    assert result==stress(A,D,G,D,trials=10)
