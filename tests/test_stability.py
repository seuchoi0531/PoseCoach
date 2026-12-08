import numpy as np
import pytest
from prototype.temporal import ActionMemory
from prototype.runtime import LiveWorker
from mapping_engine.auto_feedback import AutoFeedbackEngine,observe
from test_auto_feedback import press,plank,decision,press_sequence
from test_runtime import FakeCapture,FakePose

def prob(label,high=.9):
 return {k:high if k==label else (1-high)/3 for k in ('idle','squat','plank','overhead_press')}

@pytest.mark.parametrize('dt',[.1,.2,.25])
def test_history_absorbs_short_confusion_then_switches(dt):
 m=ActionMemory();t=0
 while t<1.5:m.update(prob('squat'),t);t+=dt
 assert m.active=='squat'
 for _ in range(2):r=m.update(prob('plank'),t);t+=dt;assert r['label']=='squat'
 for _ in range(20):r=m.update(prob('plank'),t);t+=dt
 assert r['label']=='plank' and r['stable']

def test_ambiguous_observations_expire_previous_action():
 m=ActionMemory()
 for i in range(10):m.update(prob('squat'),i*.2)
 for i in range(10,22):r=m.update({k:.25 for k in prob('squat')},i*.2)
 assert not r['stable'] and r['label'] is None

def test_long_sampling_gap_does_not_keep_old_action():
 m=ActionMemory()
 for i in range(10):m.update(prob('squat'),i*.2)
 assert not m.update(prob('plank'),5)['stable']

@pytest.mark.parametrize('mirror',[False,True])
def test_standing_long_torso_front_and_seated_front(mirror):
 for hip_y in [.685,.94]:
  a=press();a[[23,24],1]=hip_y
  if mirror:a[:,0]=1-a[:,0]
  assert observe(a,960,540)['view']=='front'

def test_brief_arm_occlusion_retains_plank_phase_without_feedback():
 e=AutoFeedbackEngine()
 for i in range(30):e.update(plank(),960,540,i/30,decision('plank',i/30))
 start=e.start_t
 hidden=plank();hidden[[13,14,15,16],3]=.1
 r=e.update(hidden,960,540,1.,decision('plank',1.))
 assert not r['valid'] and not r['issues'] and e.active=='plank'
 r=e.update(plank(),960,540,1.2,decision('plank',1.2))
 assert r['valid'] and e.start_t<1.2 and r['hold_sec']>.5

def test_manual_press_feedback_ignores_wrong_idle_classification():
 frames=press_sequence();cap=FakeCapture(len(frames));pose=FakePose(frames)
 class C:
  verified=True
  def __init__(self,*args):self.decision={}
  def update(self,a,timestamp=None):self.decision=decision('idle',timestamp);return 'idle'
 w=LiveWorker('fake.mp4',realtime=False,voice=False,feedback_mode='overhead_press',capture_factory=lambda s:cap,pose_factory=lambda:pose,classifier_factory=C)
 w.start();w.thread.join(15);events=list(w.event_queue.queue)
 assert not w.thread.is_alive()
 assert not [e for e in events if e['type']=='error']
 reports=[e['report'] for e in events if e['type']=='report']
 assert len(reports)==1 and reports[0]['exercise']=='overhead_press'
