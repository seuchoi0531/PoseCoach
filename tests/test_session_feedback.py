"""Regressions from screen-recording symptoms, using synthetic landmarks only."""
import numpy as np
from prototype.hybrid import HybridFeedback
from prototype.announcements import FeedbackAnnouncements
from mapping_engine.auto_feedback import AutoFeedbackEngine
from mapping_engine.synthetic import make_landmarks,make_scenario
from test_auto_feedback import decision,press_sequence,press,run
from prototype.runtime import LiveWorker
from test_runtime import FakeCapture,FakePose

def test_press_two_reps_with_idle_predictions_between():
    e=HybridFeedback();reports=[]
    cycle=press_sequence()
    frames=cycle+cycle
    for i,a in enumerate(frames):
        t=i/30
        # Model recognizes first rep then briefly labels the low position idle.
        d=decision('idle' if len(cycle)-12<=i<len(cycle)+45 else 'overhead_press',t)
        state=e.update(a,960,540,t,d)
        if state['report']:reports.append(state['report'])
        reports.extend(state.get('recovered_reports',[]))
    assert [r['rep'] for r in reports]==[1,2]
    assert e.counts['overhead_press']==2

def test_squat_set_survives_neutral_five_second_idle_and_tracks_bad_form():
    e=HybridFeedback();issues=[]
    frames=[a for _,a in make_scenario('squat','shallow')]
    normal=len(frames)
    poses=frames+[make_landmarks()]*150+frames
    for i,a in enumerate(poses):
        t=i/30
        state=e.update(a,960,540,t,decision('squat' if i<normal else 'idle',t))
        issues.extend(state['issues'])
    assert e.counts['squat']==2
    assert sum(i['code']=='SQUAT_SHALLOW' for i in issues)==2

def test_session_exits_after_long_rest_preserving_totals():
    e=HybridFeedback()
    for i,a in enumerate([a for _,a in make_scenario('squat','shallow')]+[make_landmarks()]*300):
        t=i/30
        state=e.update(a,960,540,t,decision('squat' if i<100 else 'idle',t))
    assert state['exercise']=='idle' and e.session is None
    assert e.counts['squat']==1

def test_press_setup_and_still_ready_not_a_rep():
    # Putting hands into start position is not an overhead press.
    e,states=run('overhead_press',[press()]*150)
    assert e.counts['overhead_press']==0
    assert not any(r['report'] or r['issues'] for r in states)

def test_press_repeated_cycles_with_higher_return_position():
    e=AutoFeedbackEngine()
    frames=press_sequence()+[press(x) for x in np.r_[np.full(20,.07),np.linspace(.07,1,40),np.full(10,1),np.linspace(1,.07,40),np.full(15,.07)]]
    _,states=run('overhead_press',frames,engine=e)
    assert e.counts['overhead_press']==2

def test_press_transient_view_uncertainty_does_not_disable_all_feedback():
    poses=press_sequence(.6)
    # Rear/depth veto at ready must not prevent valid frontal peak correction.
    poses[60]=poses[60].copy();poses[60][0,2]=.15
    e,states=run('overhead_press',poses)
    report=next(r['report'] for r in states if r['report'])
    assert report['feedback_scope']=='partial'
    assert any(i['code']=='PRESS_PARTIAL' for i in report['issues'])

def test_announcements_emit_start_rep_and_correction_without_false_praise():
    coach=FeedbackAnnouncements();base=dict(exercise='overhead_press',valid=True,armed=True,issues=[],report=None)
    assert coach.update(base,1)[1]=='start'
    assert coach.update(base,2) is None
    report=dict(exercise='overhead_press',rep=1,issues=[],feedback_scope='motion_only')
    msg,kind=coach.update(dict(base,report=report),3)
    assert msg=='1회' and kind=='rep'
    issue=dict(phase='press_top',message='팔꿈치 신전 범위를 확인해 주세요.')
    assert coach.update(dict(base,issues=[issue]),4)[1]=='correction'

def test_announcements_position_guidance_is_debounced():
    c=FeedbackAnnouncements()
    r=dict(exercise='squat',valid=False,armed=False,reason='SIDE_VIEW_REQUIRED',issues=[])
    assert c.update(r,0) is None and c.update(r,.5) is None
    assert c.update(r,1.3)[1]=='guidance' and c.update(r,1.5) is None

def test_live_worker_requests_rep_voice_with_fake_backend(monkeypatch):
    requests=[]
    class Voice:
        def __init__(self,**kw):pass
        def set_enabled(self,enabled):pass
        def clear(self,**kw):pass
        def say(self,msg,kind):requests.append((msg,kind));return True
        def close(self):pass
    class Classifier:
        verified=True
        def __init__(self,*args):self.decision={}
        def update(self,a,timestamp):self.decision=decision('overhead_press',timestamp);return 'press'
    import prototype.runtime as runtime
    monkeypatch.setattr(runtime,'SpeechCoach',Voice)
    frames=press_sequence();cap=FakeCapture(len(frames))
    w=LiveWorker('fake.mp4',realtime=False,voice=True,capture_factory=lambda s:cap,pose_factory=lambda:FakePose(frames),classifier_factory=Classifier)
    w.start();w.thread.join(10)
    assert not w.thread.is_alive()
    events=list(w.event_queue.queue)
    assert not any(e['type']=='error' for e in events)
    assert ('1회','rep') in requests
    assert any(e['type']=='voice_notice' and e['message']=='1회' for e in events)
