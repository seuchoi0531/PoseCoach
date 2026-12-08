"""Projection and missing-joint regressions; supplied videos are not accuracy benchmarks."""
from pathlib import Path
import numpy as np
import pytest
from mapping_engine.auto_feedback import AutoFeedbackEngine,observe
from test_auto_feedback import press,press_sequence,run,decision


def rear(a):
    a=a.copy();a[0,2]=.15
    return a


def test_depth_veto_rear_is_not_frontal_even_with_visible_face_landmarks():
    a=rear(press())
    assert observe(a,960,540)['view']=='rear_or_oblique'
    a[:,0]=1-a[:,0]
    assert observe(a,960,540)['view']=='rear_or_oblique'


def test_rear_projected_asymmetry_never_becomes_correction():
    e,states=run('overhead_press',[rear(a) for a in press_sequence(.6,55)])
    assert e.counts['overhead_press']==1
    assert not any(s['issues'] for s in states)
    report=next(s['report'] for s in states if s['report'])
    assert report['feedback_scope']=='motion_only'
    assert not any('elbow_asymmetry' in s['values'] for s in states)


def test_one_hidden_arm_still_tracks_visible_arm_and_counts():
    poses=press_sequence()
    for a in poses:a[[13,15],3]=.1
    e,states=run('overhead_press',poses)
    assert e.counts['overhead_press']==1
    assert all(s['side']=='right' for s in states)
    assert not any(s['issues'] for s in states)


def test_tracking_arm_cannot_jump_when_it_becomes_hidden():
    poses=[rear(press()) for _ in range(30)]
    e,states=run('overhead_press',poses)
    locked=e.press_side
    assert locked=='left'
    a=rear(press(.5));a[15,3]=.1
    r=e.update(a,960,540,1.01,decision('overhead_press',1.01))
    assert r['reason']=='JOINT_OCCLUDED' and e.press_side==locked
    assert not r['issues'] and not r['report']


def test_frontal_corrections_resume_on_new_rep_after_limited_rep():
    e,states=run('overhead_press',[rear(a) for a in press_sequence()])
    _,states=run('overhead_press',press_sequence(.6),engine=e,start=len(states)/30)
    reports=[s['report'] for s in states if s['report']]
    assert len(reports)==1 and reports[0]['feedback_scope']=='full'
    assert any(i['code']=='PRESS_PARTIAL' for s in states for i in s['issues'])


@pytest.mark.parametrize('name,count',[('63474_2',1),('64373_2',0)])
def test_actual_uploaded_clip_landmarks_motion_tracking(name,count):
    fixture = Path(__file__).parent / 'fixtures' / 'press' / f'{name}.npz'
    if not fixture.is_file():
        pytest.skip('Optional local recording-derived landmark fixture is not included.')
    data=np.load(fixture)
    e=AutoFeedbackEngine();states=[]
    for a,t in zip(data['landmarks'],data['timestamps']):
        states.append(e.update(a,int(data['width']),int(data['height']),float(t),decision('overhead_press',float(t))))
    assert e.counts['overhead_press']==count
    assert not any(s['issues'] for s in states)
    assert any(s['phase']=='press_up' for s in states)
    if count==0:
        assert any(s['reason']=='OUT_OF_FRAME' for s in states)
        assert not any(s['report'] for s in states)
