import time
import wave
import numpy as np
import pytest
from mapping_engine.auto_feedback import AutoFeedbackEngine
from prototype.announcements import FeedbackAnnouncements
from prototype.issue_priority import primary_issue
from prototype.windows_voice import validate_wav,_ps_script
from prototype.speech import SpeechCoach
from test_engine import sequence,drive
from test_auto_feedback import press_sequence,run

def test_hinge_rejection_preserves_primary_issue_and_count():
    e,s,reports=drive(sequence(depth=.35,lean=.45))
    assert len(reports)==1
    r=reports[0]
    assert r['min_knee_angle']>130 and r['max_trunk_lean']>51.758
    assert r['counted'] is False and e.completed_reps==0
    assert primary_issue(r['issues'])['code']=='SQUAT_HINGE'
    state=next(x for x in s if x['event']=='REP_REJECTED_FORM')
    assert '제외' in state['phase_label']
    msg,kind=FeedbackAnnouncements().update(state,10)
    assert (msg, kind) == ('상체를 조금 세우고 엉덩이를 낮춰 주세요.', 'correction')

def test_shallow_only_is_not_hinge_and_deep_lean_is_still_assessed():
    for depth,lean,code in [(.35,0,'SQUAT_SHALLOW'),(1,.22,'SQUAT_TRUNK_LEAN')]:
        e,s,reports=drive(sequence(depth=depth,lean=lean))
        assert e.completed_reps==1 and reports[0]['counted']
        assert code in [i['code'] for i in reports[0]['issues']]

def test_auto_router_does_not_increment_rejected_hinge():
    poses=[a for _,a in sequence(depth=.35,lean=.45)]
    e,s=run('squat',poses)
    reports=[r['report'] for r in s if r['report']]
    assert len(reports)==1 and not reports[0]['counted']
    assert e.counts['squat']==0

def narrow(a):
    a=a.copy()
    # both hands toward center, preserve elevation and keep shoulders unchanged
    for j in (13,14,15,16):a[j,0]=.5+.34*(a[j,0]-.5)
    return a

def test_narrow_press_detected_and_reported_without_false_normal():
    e,s=run('overhead_press',[narrow(a) for a in press_sequence()])
    issues=[i for r in s for i in r['issues']]
    assert any(i['code']=='PRESS_NARROW_GRIP' and i['evidence']['unit']=='shoulder_ratio' for i in issues)

def test_normal_width_and_hidden_or_rear_arms_do_not_trigger_width():
    for case in ('normal','hidden','rear'):
        poses=press_sequence()
        if case!='normal':poses=[narrow(a) for a in poses]
        for a in poses:
            if case=='hidden':a[15,3]=.60
            if case=='rear':a[0,2]=.15
        e,s=run('overhead_press',poses)
        assert not any(i['code']=='PRESS_NARROW_GRIP' for r in s for i in r['issues'])

def test_wav_validation_checks_non_silent_audio(tmp_path):
    p=tmp_path/'audio.wav'
    def write(data):
        with wave.open(str(p),'wb') as f:
            f.setnchannels(1);f.setsampwidth(2);f.setframerate(16000);f.writeframes(data)
    write(b'\x00\x00'*1600)
    with pytest.raises(RuntimeError,match='무음'):validate_wav(p)
    write(b'\x00\x05'*1600)
    assert validate_wav(p)==pytest.approx(.1)
    script=_ps_script("테스트' ; $x",p)
    assert "테스트" not in script and "System.Speech" in script and "SAPI.SpVoice" in script

def test_speech_reports_playback_return_not_merely_queue_request():
    called=[];status=[]
    class Backend:
        def say(self,s):called.append(('say',s))
        def runAndWait(self):called.append(('played',None))
        def stop(self):pass
    coach=SpeechCoach(backend_factory=Backend);coach.on_status=status.append
    try:
        coach.set_enabled(True);assert coach.say('테스트')
        until=time.monotonic()+2
        while not status and time.monotonic()<until:time.sleep(.01)
        assert called[-1][0]=='played' and '재생 완료' in status[0]
    finally:coach.close()

def test_voice_does_not_overwrite_primary_trunk_warning_with_depth():
    c=FeedbackAnnouncements()
    base=dict(exercise='squat',valid=True,armed=True,report=None)
    trunk=dict(code='SQUAT_TRUNK_LEAN',phase='outgoing',message='몸통 경고')
    depth=dict(code='SQUAT_SHALLOW',phase='peak',message='깊이 경고')
    assert '몸통' in c.update(dict(base,issues=[trunk]),1)[0]
    assert c.update(dict(base,issues=[depth]),1.1) is None
