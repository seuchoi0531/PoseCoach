"""Geometry-level regression for forearm plank correction, in pixel space."""
import numpy as np
import pytest
from test_auto_feedback import plank, run, decision
from mapping_engine.auto_feedback import AutoFeedbackEngine
from prototype.hybrid import HybridFeedback
from prototype.announcements import FeedbackAnnouncements
from prototype.runtime import render_pose

def full_plank():
    a=plank()
    for d,dy in [(0,0),(1,.015)]:
        a[7+d,:2]=[.17,.5+dy]
        a[29+d,:2]=[.83,.5+dy]
    return a

def set_pair(a,j,x,y):
    a[j,:2]=[x,y]
    a[j+1,:2]=[x,y+.015]

def codes(states):
    return {issue['code'] for f in states for issue in f['issues']}

def test_straight_full_plank_angles_and_scope():
    _,states=run('plank',[full_plank()]*180)
    r=states[-1]
    assert not codes(states)
    assert r['plank_form_status']=='no_detected_issue'
    assert r['feedback_scope']=='single_side'
    for k,expected in [('head_heel_angle',0),('body_horizontal_angle',0),
                       ('knee_angle',180),('body_line_angle',180),('upper_arm_error',0),('elbow_error',0)]:
        assert r['values'][k]==pytest.approx(expected,abs=.001)
    assert r['hold_sec']>5
    assert r['guide_pairs']==[[11,13]]

@pytest.mark.parametrize('kind,expected',[('sag','PLANK_HIP_SAG'),('high','PLANK_HIP_HIGH'),
     ('knee','PLANK_KNEE_BEND'),('slope','PLANK_HORIZONTAL'),('support','PLANK_SUPPORT'),
     ('elbow','PLANK_ELBOW_BEND'),('head','PLANK_HEAD_ALIGNMENT')])
def test_each_sustained_error_and_feedback(kind,expected):
    a=full_plank()
    if kind=='sag':set_pair(a,23,.45,.60)
    if kind=='high':set_pair(a,23,.45,.44)
    if kind=='knee':set_pair(a,25,.62,.61)
    if kind=='slope':
        # Rotate the body around shoulder in physical image pixels (20 deg);
        # keep elbow and forearm stationary.
        theta=np.deg2rad(20);rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
        for d in (0,1):
            sh=a[11+d,:2]*[960,540]
            for j in (7,23,25,27,29):
                a[j+d,:2]=(sh+rot@(a[j+d,:2]*[960,540]-sh))/[960,540]
    if kind=='support':
        set_pair(a,13,.33,.70)
        set_pair(a,15,.25,.70) # wrist under shoulder cannot hide displaced elbow
    if kind=='elbow':set_pair(a,15,.35,.83)
    if kind=='head':set_pair(a,7,.17,.64)
    _,states=run('plank',[a]*180)
    assert expected in codes(states)
    assert states[-1]['plank_form_status']=='correction_needed'
    assert expected in states[-1]['plank_active_issues']
    voice=FeedbackAnnouncements()
    assert any((message:=voice.update(f,f['timestamp'])) and message[1]=='correction' for f in states)
    report=[f['report'] for f in states if f['report']][-1]
    assert any(i['code']==expected for i in report['issues'])

def test_mirror_orientation():
    a=full_plank();set_pair(a,25,.62,.61)
    b=a.copy();b[:,0]=1-b[:,0]
    _,one=run('plank',[a]*60);_,two=run('plank',[b]*60)
    assert codes(one)==codes(two)=={'PLANK_KNEE_BEND'}

def test_unseen_knees_and_elbow_do_not_fabricate_angles():
    a=full_plank();set_pair(a,25,.62,.61);set_pair(a,13,.33,.70)
    a[[25,26,13,14],3]=.1
    _,states=run('plank',[a]*90)
    assert 'PLANK_KNEE_BEND' not in codes(states)
    assert 'PLANK_SUPPORT' not in codes(states)
    assert states[-1]['valid'] and states[-1]['feedback_scope']=='partial'
    assert states[-1]['plank_form_status']=='partial'
    assert 'knee_angle' not in states[-1]['values']
    assert 'upper_arm_error' not in states[-1]['values']

def test_transient_knee_bend_and_recovery():
    normal=full_plank();bent=normal.copy();set_pair(bent,25,.62,.61)
    _,states=run('plank',[normal]*40+[bent]*8+[normal]*20)
    assert not codes(states)
    _,states=run('plank',[normal]*40+[bent]*30+[normal]*20)
    assert 'PLANK_KNEE_BEND' in codes(states)
    assert states[-1]['plank_form_status']=='no_detected_issue'

def test_hybrid_routes_wrong_form_and_renders():
    a=full_plank();set_pair(a,25,.62,.61)
    e=HybridFeedback();states=[]
    for i in range(100):
        t=i/30;states.append(e.update(a,960,540,t,decision('plank',t)))
    assert 'PLANK_KNEE_BEND' in codes(states)
    assert states[-1]['exercise']=='plank'
    out=render_pose(np.zeros((540,960,3),np.uint8),a,states[-1],highlight='knee')
    assert out.shape==(540,960,3) and out.any()

def test_recovered_plank_keeps_history_only_in_report():
    normal=full_plank()
    bent=normal.copy()
    set_pair(bent,25,.62,.61)
    _,states=run('plank',[normal]*40+[bent]*30+[normal]*270)
    assert not states[40]['plank_current_cues']
    assert states[68]['plank_current_cues'][0]['code']=='PLANK_KNEE_BEND'
    assert not states[70]['plank_current_cues']
    reports=[s['report'] for s in states if s['report']]
    assert len(reports)==2
    for report in reports:
        assert report['form_status']=='no_detected_issue'
        assert report['current_cues']==[]
        assert report['session_alert_count']==1
        assert report['issues'][0]['code']=='PLANK_KNEE_BEND'

def test_bent_opposite_knee_precedes_high_hips_until_straightened():
    from prototype.issue_priority import primary_issue
    raised=full_plank()
    set_pair(raised,23,.45,.44)
    folded=raised.copy()
    folded[26,:2]=[.51,.70]
    _,states=run('plank',[raised]*60+[folded]*60+[raised]*60)
    coach=FeedbackAnnouncements()
    spoken=[coach.update(s,s['timestamp']) for s in states]
    cue=primary_issue(states[110]['plank_current_cues'])
    assert (cue['code'],cue['side'])==('PLANK_KNEE_BEND','right')
    assert (cue['message'],'correction') in spoken[60:120]
    assert primary_issue(states[140]['plank_current_cues'])['code']=='PLANK_HIP_HIGH'
    assert any(line and '엉덩이' in line[0] for line in spoken[120:])
    folded[26,3]=.3
    _,states=run('plank',[folded]*80)
    assert 'PLANK_KNEE_BEND' not in codes(states)
