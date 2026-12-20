import json
import os
from pathlib import Path

import numpy as np
import pytest

from tactiq.setpiece.validation14 import agreement, evaluate, fit, priority, rank_score, tier


def review(name):
    return dict(match='m', corner=1, reviewer=name, revealed=False, actor='0_1',
                phase='first', team='0', body=None, frame=40, uncertainty=2, position=[1,2])


@pytest.mark.parametrize('change', [dict(revealed=True),dict(reviewer='a'),dict(match='x')])
def test_provenance(change):
    with pytest.raises(ValueError):
        agreement(review('a'),dict(review('b'),**change))


def test_interval():
    a=agreement(review('a'),dict(review('b'),frame=44,position=[4,6]))
    assert a['overlap'] and a['seconds']==.16 and a['metres']==5


@pytest.mark.parametrize('n,z,p,t',[(2,1,3,'C'),(1,3,3,'C'),(1,2,1,'B')])
def test_quality(n,z,p,t):
    assert priority(dict(nearby=[dict(distance=.5)]*n,turn=1),z)==p
    assert tier(p)==t and tier(p,False)=='D'


def test_ambiguous():
    assert rank_score(['a','b'],{'b','c'})==[0,1,.5]
    assert rank_score([],{1})==[0,0,0]
    with pytest.raises(ValueError):
        rank_score([],set())


def test_group_isolation():
    rows=[dict(match=i,incoming=[1,0],future=[2,0],distance=i) for i in range(7)]
    before=fit(rows,0)
    rows[0].update(future=[100,100],distance=700)
    assert fit(rows,0)==before and before['scale']==2
    assert 0 not in before['groups']
    assert evaluate(rows)['ci']==evaluate(rows)['ci']


def test_blind():
    page=(Path(__file__).parents[1]/'tactiq/setpiece/review14.html').read_text(encoding='utf8')
    assert 'show.disabled=!log.some' in page and 'if(!show.disabled&&show.checked)' in page
