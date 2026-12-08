"""Synthetic fixtures verify software behavior, not human posture accuracy."""
import json
from pathlib import Path
import numpy as np
import pytest
from mapping_engine.engine import MappingEngine
from mapping_engine.features import extract_features
from mapping_engine.synthetic import make_landmarks,make_scenario,run_scenario
from mapping_engine.dtw import compare
from mapping_engine.train_profile import calibrate


def sequence(fps=30,depth=1,lean=0,reps=1):
    duration=1+4*reps
    for t in np.arange(0,duration,1/fps):
        u=((t-1)%4)/3
        progress=np.sin(np.pi*u) if t>=1 and u<=1 else 0
        yield t,make_landmarks('squat',depth=depth,lean=lean,progress=max(0,progress))


def drive(frames,engine=None):
    engine=engine or MappingEngine()
    states=[engine.update(a,960,540,t) for t,a in frames]
    return engine,states,[r['report'] for r in states if r['report']]

@pytest.mark.parametrize('fps',[10,15,30,60])
@pytest.mark.parametrize('depth,expected',[(1,[]),(.5,['SQUAT_SHALLOW'])])
def test_rate_independent_detection(fps,depth,expected):
    e,s,reports=drive(sequence(fps,depth,reps=2))
    assert len(reports)==2
    assert e.completed_reps==2
    for r in reports:
        assert [i['code'] for i in r['issues']]==expected
        assert r['dtw']=={'valid':False,'reason':'NO_REAL_REFERENCE'}
        assert 1.5<r['duration_sec']<3.6
    # Depth cannot trigger while descending; turning-point evidence is retained.
    for state in s:
        if state['phase']=='outgoing':assert all(i['code']!='SQUAT_SHALLOW' for i in state['issues'])


def test_trunk_feedback_has_actual_phase_and_evidence():
    _,_,reports=drive(sequence(lean=.22))
    issue=next(i for i in reports[0]['issues'] if i['code']=='SQUAT_TRUNK_LEAN')
    assert issue['phase'] in ('outgoing','incoming')
    assert issue['evidence']['measured']>issue['evidence']['threshold']
    assert issue['evidence']['source']=='TRAINING_REFERENCE_ASSUMED_CORRECT'


def test_starting_mid_squat_does_not_count():
    e,_,reports=drive((i/30,make_landmarks(progress=.8)) for i in range(150))
    assert not reports and e.rep_num==0 and not e.armed


def test_standing_does_not_count():
    e,_,reports=drive((i/30,make_landmarks(progress=0)) for i in range(150))
    assert e.armed and not reports and e.rep_num==0


def test_long_occlusion_aborts_and_requires_standing():
    frames=list(sequence(reps=2))
    for j,(t,a) in enumerate(frames):
        if 1.8<t<2.8:a[[23,24,25,26,27,28],3]=.1
    e,states,reports=drive(frames)
    assert any(s['event']=='REPETITION_ABORTED_INPUT_LOSS' for s in states)
    assert len(reports)==1 and e.completed_reps==1


def test_timestamp_gap_aborts_even_when_visible():
    frames=[(t,a) for t,a in sequence() if not 2<t<3]
    _,states,reports=drive(frames)
    assert not reports
    assert any(s['reason']=='INPUT_GAP' for s in states)


def test_short_gap_does_not_replay_stale_landmarks():
    frames=list(sequence())
    j=60;frames[j]=(frames[j][0],np.full((33,4),np.nan))
    _,states,reports=drive(frames)
    assert states[j]['valid'] is False and not states[j]['issues']
    assert len(reports)==1
    assert reports[0]['valid_ratio']<1


def test_crop_and_front_and_small_are_withheld():
    a=make_landmarks()
    a[[27,28],1]=1.05
    assert extract_features(a,960,540)['reason']=='OUT_OF_FRAME'
    a=make_landmarks()
    a[[12,24],0]+=.18
    assert extract_features(a,960,540)['reason']=='SIDE_VIEW_REQUIRED'
    a=make_landmarks();a[:,:2]=.5+(a[:,:2]-.5)*.1
    assert extract_features(a,960,540)['reason']=='TOO_SMALL'


def test_pixel_aspect_ratio_and_mirror_invariance():
    a=make_landmarks(progress=.7)
    b=a.copy();b[:,0]*=.5
    left=extract_features(a,960,540)['values']
    right=extract_features(b,1920,540)['values']
    assert left['knee_angle']==pytest.approx(right['knee_angle'])
    a[:,0]=1-a[:,0]
    assert extract_features(a,960,540)['values']['knee_angle']==pytest.approx(left['knee_angle'])

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),0,-1])
def test_invalid_timestamp_rejected(bad):
    e=MappingEngine();e.update(make_landmarks(),960,540,0)
    with pytest.raises(ValueError):e.update(make_landmarks(),960,540,bad)


def test_dtw_speed_difference_vs_shape_difference():
    f=[{'name':'knee_angle','scale':30}]
    ref=[{'knee_angle':180-85*np.sin(x)} for x in np.linspace(0,np.pi,60)]
    slow=[{'knee_angle':180-85*np.sin(x)} for x in np.linspace(0,np.pi,120)]
    shallow=[{'knee_angle':180-35*np.sin(x)} for x in np.linspace(0,np.pi,60)]
    assert compare(ref,slow,f)['distance']<compare(ref,shallow,f)['distance']
    assert compare(ref,ref,f)['distance']==0
    with pytest.raises(ValueError):compare(ref,slow,[{'name':'knee_angle','scale':0}])


def test_calibration_uses_actual_timestamps_and_can_enable_dtw(tmp_path):
    frames=list(sequence(reps=3))
    path=tmp_path/'recorded.npz'
    np.savez(path,landmarks=np.stack([a for t,a in frames]),timestamps=np.array([t for t,a in frames]),fps=30,width=960,height=540)
    profile,ref=calibrate('squat',[path],approved=True,output=tmp_path/'profile')
    reference=json.loads(ref.read_text())
    assert reference['calibration_reps']==3
    e=MappingEngine();e.reference=reference
    _,_,reports=drive(sequence(),e)
    assert reports[0]['dtw']['valid']
    assert reports[0]['dtw']['distance']<.2


def test_bad_reference_schema_and_time_rejected(tmp_path):
    p=tmp_path/'bad.npz'
    np.savez(p,landmarks=np.zeros((30,33,3)))
    with pytest.raises(ValueError):calibrate('squat',[p],approved=True)
    np.savez(p,landmarks=np.stack([make_landmarks()]*30),timestamps=np.zeros(30),fps=30,width=960,height=540)
    with pytest.raises(ValueError):calibrate('squat',[p],approved=True)


def test_no_synthetic_reference_shipped():
    root=Path(__file__).resolve().parents[1]/'mapping_engine'
    assert not list((root/'references').glob('*demo*'))
    assert MappingEngine().reference is None
