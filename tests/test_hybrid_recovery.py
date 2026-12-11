"""Synthetic regression inputs, not measured classifier or posture accuracy."""
import numpy as np
from concurrent.futures import Future
from prototype.classifier import OptionalClassifier
from prototype.hybrid import HybridFeedback
from data.preprocessor import PosePreprocessor
from mapping_engine.auto_feedback import AutoFeedbackEngine
from mapping_engine.synthetic import make_landmarks,make_scenario
from test_auto_feedback import press_sequence,plank,decision

def classifier_stub():
    c=OptionalClassifier.__new__(OptionalClassifier)
    c.names=['overhead_press','plank','sitting','squat','standing','walking']
    c.pre=PosePreprocessor(window_size=60)
    c._init_tracking()
    c._infer=lambda _:np.array([.01,.01,.01,.94,.02,.01])
    return c

def test_intermittent_shoulder_loss_no_longer_prevents_inference():
    c=classifier_stub()
    for i in range(300):
        a=make_landmarks()
        if i%50==49:a[[11,12],3]=.49
        c.update(a,timestamp=i/30)
    assert c.pre.ready and c.decision['label']=='squat'
    for i in range(300,320):c.update(np.full((33,4),np.nan),timestamp=i/30)
    assert not c.pre.ready and not c.decision['stable']

def test_async_result_from_previous_generation_is_discarded():
    c=classifier_stub()
    future=Future()
    c.pending=(future,1.,c.generation)
    c.reset()
    future.set_result(np.array([.01,.01,.01,.94,.02,.01]))
    c._poll(1.1)
    assert not c.decision['stable'] and c.pending is None

def test_late_model_press_detection_replays_start_without_duplicate_rep():
    r=HybridFeedback();reports=[]
    for i,a in enumerate(press_sequence()):
        t=i/30
        d=decision('overhead_press',t) if i>=93 else dict(stable=False,reason='MODEL_WARMUP')
        state=r.update(a,960,540,t,d)
        reports.extend(state.get('recovered_reports',[]))
        if state.get('report'):reports.append(state['report'])
    assert r.counts['overhead_press']==1 and len(reports)==1

def test_motion_continues_despite_brief_idle():
    r=HybridFeedback()
    for i,a in enumerate(press_sequence()):
        t=i/30
        d=decision('idle' if 50<=i<75 else 'overhead_press',t)
        state=r.update(a,960,540,t,d)
        if 52<=i<70:assert state['routing']['label']=='overhead_press'
    assert r.counts['overhead_press']==1

def test_geometry_does_not_invent_exercise_without_model_evidence():
    r=HybridFeedback()
    for i,a in enumerate(press_sequence()):
        t=i/30
        state=r.update(a,960,540,t,decision('idle',t))
        assert not state['issues'] and not state['report']
    assert r.counts['overhead_press']==0

def test_side_squat_does_not_require_hidden_far_leg():
    r=AutoFeedbackEngine()
    for t,a in make_scenario('squat','shallow'):
        a[[26,28],3]=.1
        state=r.update(a,960,540,t,decision('squat',t))
    assert r.counts['squat']==1

def test_candidate_requires_model_support_and_geometry():
    r=HybridFeedback()
    for i in range(35):
        t=i/30
        state=r.update(plank(),960,540,t,dict(stable=False,timestamp=t,
            raw_probabilities={'plank':.47,'idle':.43,'squat':.05,'overhead_press':.05}))
    assert state['exercise']=='plank' and state['valid'] and state['routing']['source']=='MODEL_GEOMETRY'

def test_classifier_accepts_visible_side_using_existing_mask():
    c=classifier_stub()
    for i in range(100):
        a=make_landmarks()
        a[[12,24],3]=.1
        c.update(a,timestamp=i/30)
    assert c.pre.ready and c.decision['label']=='squat'

def test_plank_tracks_body_line_without_hidden_knees_or_one_support():
    e=AutoFeedbackEngine()
    for i in range(70):
        a=plank()
        a[[25,26,15,16],3]=.1
        r=e.update(a,960,540,i/30,decision('plank',i/30))
    assert r['valid'] and r['hold_sec']>1.

def test_real_model_matches_legacy_raw_score_and_async_forward():
    import torch
    import time
    from inference.realtime_legacy import infer
    c=OptionalClassifier()
    try:
        output=None
        for i in range(60):
            output=c.pre.update(make_landmarks(progress=i/60))
        j,b=output
        _,_,score=infer(c.model,torch.from_numpy(j).unsqueeze(0).squeeze(-1),
                         torch.from_numpy(b).unsqueeze(0).squeeze(-1))
        expected=np.asarray(score)/np.asarray(score).sum()
        assert np.allclose(c._infer(output),expected,atol=1e-6)
        c.enable_async()
        c.pending=(c.executor.submit(c._infer,output),2.,c.generation)
        c.pending[0].result(timeout=10)
        c._poll(2.1)
        assert c.decision['raw_probabilities'] and c.pending is None
    finally:c.close()

def test_high_fps_sampling_keeps_training_window_cadence():
    c=classifier_stub()
    for i in range(121):c.update(make_landmarks(),timestamp=i/60)
    assert c.pre.ready
    assert 1.85<c.sample_times[-1]-c.sample_times[0]<2.1

def test_completed_press_recovers_after_arms_lowered():
    r=HybridFeedback();reports=[]
    frames=press_sequence()
    for i,a in enumerate(frames+[make_landmarks()]*10):
        t=i/30
        d=decision('overhead_press',t) if i>=len(frames) else dict(stable=False,reason='MODEL_WARMUP')
        # Run a compact clip so the complete preparation still fits the 4s buffer.
        t=i/45
        if d.get('stable'):d['timestamp']=t
        state=r.update(a,960,540,t,d)
        reports.extend(state.get('recovered_reports',[]))
    assert r.counts['overhead_press']==1 and len(reports)==1

def test_live_squat_routes_with_far_leg_occluded_and_transient_idle():
    r=HybridFeedback();reports=[]
    for i,(t,a) in enumerate(make_scenario('squat','shallow')):
        a[[26,28],3]=.1
        d=decision('idle' if 42<=i<57 else 'squat',t)
        state=r.update(a,960,540,t,d)
        if state.get('report'):reports.append(state['report'])
    assert r.counts['squat']==1 and len(reports)==1

def test_visible_side_press_can_check_extension_without_symmetry():
    e=AutoFeedbackEngine()
    reports=[];issues=[]
    for i,a in enumerate(press_sequence(.6)):
        a=a.copy()
        # Keep projected arm angles while bringing far torso into side profile.
        shift=a[11,0]-a[12,0]+.02
        a[[12,14,16,24,26,28],0]+=shift
        a[[14,16],3]=.1
        r=e.update(a,960,540,i/30,decision('overhead_press',i/30))
        issues.extend(r['issues'])
        if r['report']:reports.append(r['report'])
    assert len(reports)==1 and reports[0]['feedback_scope']=='single_side'
    assert [i['code'] for i in issues]==['PRESS_PARTIAL']
    assert issues[0]['evidence']['side']=='left'
