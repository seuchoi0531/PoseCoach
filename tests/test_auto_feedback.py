import json
import numpy as np
import pytest
from mapping_engine.auto_feedback import AutoFeedbackEngine,observe
from mapping_engine.synthetic import make_landmarks,make_scenario
from prototype.classifier import OptionalClassifier
from prototype.runtime import LiveWorker,render_pose
from prototype.inspect_dataset import inspect_dataset
from test_runtime import FakeCapture,FakePose


def decision(label,t,stable=True):
    return dict(label=label,confidence=.95,stable=stable,timestamp=t,reason=None if stable else 'LOW_CONFIDENCE')


def plank(offset=0.):
    a=np.zeros((33,4));a[:,0:2]=.5;a[:,3]=.99
    for d,dy in [(0,0),(1,.015)]:
        for j,xy in [(11,(.25,.50)),(13,(.25,.70)),(15,(.35,.70)),(23,(.45,.50+offset)),(25,(.62,.50)),(27,(.80,.50))]:
            a[j+d,:2]=[xy[0],xy[1]+dy]
    return a


def press(progress=0.,uneven=0.,lean=0.):
    a=np.zeros((33,4));a[:,:2]=.5;a[:,3]=.99
    for d,sign in [(0,-1),(1,1)]:
        sh=np.array([480+80*sign+lean,220.]);hip=np.array([480+60*sign,370.])
        el=np.array([480+sign*(170-90*progress)+lean,250-120*progress])
        wr=np.array([480+sign*(170-90*progress)+lean,160-110*progress+(uneven if d else 0)])
        for j,p in [(11,sh),(13,el),(15,wr),(23,hip),(25,[hip[0],435]),(27,[hip[0],510])]:a[j+d,:2]=np.array(p)/[960,540]
    a[0,2]=-.10;a[[7,8],2]=-.02
    a[0,:2]=[.5,150/540];a[2,:2]=[470/960,140/540];a[5,:2]=[490/960,140/540]
    return a


def run(label,poses,fps=30,engine=None,start=0):
    e=engine or AutoFeedbackEngine();out=[]
    for i,a in enumerate(poses):
        t=start+i/fps;out.append(e.update(a,960,540,t,decision(label,t)))
    return e,out


def test_views_side_front_and_oblique_unknown():
    assert observe(make_landmarks(),960,540)['view']=='side'
    assert observe(plank(),960,540)['view']=='side'
    assert observe(press(),960,540)['view']=='front'
    a=press();a[[12,24],0]-=.07
    assert observe(a,960,540)['view']=='unknown'
    a=press();a[[0,2,5],3]=.1
    assert observe(a,960,540)['view']=='unknown'


@pytest.mark.parametrize('label',['idle',None])
def test_no_feedback_without_active_classification(label):
    e=AutoFeedbackEngine()
    for t,a in make_scenario('squat','shallow'):
        r=e.update(a,960,540,t,decision(label,t,label is not None))
        assert not r['issues'] and not r['report'] and not r['armed']


def test_auto_side_squat_routes_to_real_engine():
    e,r=run('squat',[a for t,a in make_scenario('squat','shallow')])
    assert e.counts['squat']==1
    assert [i['code'] for f in r for i in f['issues']]==['SQUAT_SHALLOW']


def test_forced_squat_prediction_on_knee_to_chest_is_rejected():
    seq=[make_landmarks() for _ in range(30)]
    for p in np.linspace(0,1,60):
        a=make_landmarks();a[25,:2]=[.48,.7-.3*p];a[27,:2]=[.58,.9-.36*p];seq.append(a)
    seq.extend(seq[-1].copy() for _ in range(30))
    e,r=run('squat',seq)
    assert not any(f['issues'] or f['report'] for f in r)
    assert e.counts['squat']==0
    assert any(f['reason']=='SQUAT_PATTERN_MISMATCH' for f in r)


def test_wrong_view_and_obscured_joint_disable_feedback():
    for label,pose in [('squat',press()),('plank',press()),('overhead_press',make_landmarks())]:
        _,r=run(label,[pose]*60)
        assert not any(f['issues'] or f['report'] or f['armed'] for f in r)
    a=press();a[[15,16],3]=.1
    _,r=run('overhead_press',[a]*90)
    assert r[-1]['reason']=='JOINT_OCCLUDED'


@pytest.mark.parametrize('offset,code',[(0,None),(.10,'PLANK_HIP_SAG'),(-.30,'PLANK_HIP_HIGH')])
def test_plank_hold_feedback_and_export(offset,code):
    e,r=run('plank',[plank(offset)]*190)
    codes=[i['code'] for f in r for i in f['issues']]
    assert (code in codes) if code else not codes
    assert r[-1]['hold_sec']>5
    assert any(f['report'] and f['report']['kind']=='hold' for f in r)
    assert e.counts['plank']==0


def press_sequence(depth=1,uneven=0):
    ps=np.r_[np.zeros(30),np.linspace(0,depth,45),np.full(10,depth),np.linspace(depth,0,45),np.zeros(20)]
    return [press(p,uneven if p>.2 else 0) for p in ps]


@pytest.mark.parametrize('depth,expected',[(1,None),(.6,'PRESS_PARTIAL')])
def test_press_extension_is_checked_at_peak_only(depth,expected):
    e,r=run('overhead_press',press_sequence(depth))
    reports=[f['report'] for f in r if f['report']]
    assert len(reports)==1 and e.counts['overhead_press']==1
    codes=[i['code'] for f in r for i in f['issues']]
    assert expected in codes if expected else not codes
    assert all(i['phase']=='press_top' for f in r for i in f['issues'] if i['code']=='PRESS_PARTIAL')


def test_press_asymmetry_has_current_phase_and_ratio_unit():
    _,r=run('overhead_press',press_sequence(1,55))
    issues=[i for f in r for i in f['issues'] if i['code']=='PRESS_ASYMMETRY']
    assert issues and issues[0]['phase'] in ('press_up','press_down')
    assert issues[0]['evidence']['unit']=='ratio'


def test_class_switch_low_confidence_and_gap_clear_motion():
    e,r=run('plank',[plank(.1)]*60)
    r=e.update(plank(.1),960,540,2.1,decision('plank',2.1,False))
    assert not r['issues'] and e.active is None
    e,r=run('overhead_press',press_sequence(),engine=e,start=2.2)
    assert e.counts['overhead_press']==1
    t=10.;r=e.update(press(),960,540,t,decision('overhead_press',t))
    assert r['reason']=='INPUT_GAP' and not r['issues']


def test_stale_model_prediction_pauses_feedback():
    e=AutoFeedbackEngine();r=e.update(plank(.1),960,540,3,decision('plank',1))
    assert not r['armed'] and not r['issues']


def test_probability_stability_idle_group_and_transition():
    from collections import deque
    c=OptionalClassifier.__new__(OptionalClassifier)
    c.names=['overhead_press','plank','sitting','squat','standing','walking'];c.verified=False;c.history=deque(maxlen=5)
    for i in range(3):c.accept_probabilities([.02,.02,.25,.01,.4,.3],i)
    assert c.decision['stable'] and c.decision['label']=='idle'
    c.accept_probabilities([.01,.01,.01,.95,.01,.01],4)
    assert not c.decision['stable']
    c.accept_probabilities([.2,.2,.15,.2,.15,.1],5)
    assert not c.decision['stable']


def test_recording_does_not_stop_classifier(tmp_path):
    frames=[plank(.1)]*90;cap=FakeCapture(len(frames));pose=FakePose(frames)
    class C:
        verified=True
        def __init__(self,*args):self.calls=0;self.decision={}
        def update(self,a,timestamp=None):
            self.calls+=1;self.decision=decision('plank',timestamp);return 'plank'
    c=C()
    from prototype.runtime import VideoRecorder
    w=LiveWorker('fake.mp4',realtime=False,voice=False,capture_factory=lambda s:cap,pose_factory=lambda:pose,
        classifier_factory=lambda *args:c,recorder_factory=lambda:VideoRecorder(tmp_path))
    w.set_recording(True);w.start();w.thread.join(10)
    events=list(w.event_queue.queue)
    assert not w.thread.is_alive() and c.calls==90
    assert not [e for e in events if e['type']=='error']
    assert any(e['type']=='issue' and e['issue']['code']=='PLANK_HIP_SAG' for e in events)


def test_model_failure_never_falls_back_to_squat():
    cap=FakeCapture(10);pose=FakePose([make_landmarks()]*10)
    def fail(*args):raise ImportError('missing torch')
    w=LiveWorker('fake.mp4',capture_factory=lambda s:cap,pose_factory=lambda:pose,classifier_factory=fail)
    w.start();w.thread.join(5);events=list(w.event_queue.queue)
    assert any(e['type']=='error' for e in events)
    assert not any(e['type'] in ('issue','report','started') for e in events)
    assert cap.closed and pose.closed


def test_training_npz_is_descriptive_and_not_activated(tmp_path):
    p=tmp_path/'training.npz';a=np.random.default_rng(1).normal(size=(2,3,60,33,1)).astype('float32')
    np.savez(p,joints=a,labels=np.array([0,1]),label_names=np.array(['squat','plank'],dtype=object))
    r=inspect_dataset(p)
    assert r['format']=='normalized_training_windows' and not r['applied_to_feedback']
    assert 'Object metadata' in r['label_names']
    assert '0' in r['descriptive_only_not_runtime_thresholds']


def test_new_overlays_render_without_mutating_input():
    for name,a in [('plank',plank(.1)),('overhead_press',press())]:
        e,r=run(name,[a]*60);before=a.copy()
        frame=render_pose(np.zeros((540,960,3),np.uint8),a,r[-1],highlight='hip',mirror=True)
        assert frame.any() and np.array_equal(a,before)


def test_repetition_totals_survive_idle_between_sets():
    e,r=run('overhead_press',press_sequence())
    assert r[-1]['rep']==1
    t=len(r)/30
    e,r=run('idle',[press()]*15,engine=e,start=t)
    e,r=run('overhead_press',press_sequence(),engine=e,start=t+.5)
    reports=[s['report'] for s in r if s['report']]
    assert len(reports)==1 and reports[0]['rep']==2
    assert r[-1]['rep']==2 and e.counts['overhead_press']==2


def test_router_configuration_is_not_a_calibratable_exercise():
    from mapping_engine.specs import list_exercises
    assert list_exercises()==['squat']
