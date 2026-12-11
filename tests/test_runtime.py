import json
import time
from types import SimpleNamespace
from pathlib import Path
import cv2
import numpy as np
import pytest
from mapping_engine.engine import MappingEngine
from mapping_engine.synthetic import make_scenario,make_landmarks
from prototype.runtime import LiveWorker,VideoRecorder,render_pose
from prototype.speech import SpeechCoach

class FakeCapture:
    def __init__(self,count):self.count=count;self.closed=False
    def isOpened(self):return True
    def get(self,k):return 30.
    def read(self):
        self.count-=1
        return (True,np.full((540,960,3),22,dtype=np.uint8)) if self.count>=0 else (False,None)
    def release(self):self.closed=True

class FakePose:
    def __init__(self,frames):self.frames=iter(frames);self.closed=False
    def process(self,rgb):
        a=next(self.frames)
        return SimpleNamespace(pose_landmarks=SimpleNamespace(landmark=[SimpleNamespace(x=x,y=y,z=z,visibility=v) for x,y,z,v in a]))
    def close(self):self.closed=True

def run_fake(case='shallow',tmp=None):
    data=list(make_scenario('squat',case));cap=FakeCapture(len(data));pose=FakePose([a for t,a in data])
    worker=LiveWorker('fake.mp4',exercise='squat',voice=False,realtime=False,capture_factory=lambda s:cap,
                      pose_factory=lambda:pose,recorder_factory=(lambda:VideoRecorder(tmp)) if tmp else VideoRecorder)
    if tmp:worker.set_recording(True)
    worker.start();worker.thread.join(15)
    assert not worker.thread.is_alive()
    events=[]
    while not worker.event_queue.empty():events.append(worker.event_queue.get_nowait())
    assert not [e for e in events if e['type']=='error']
    assert cap.closed and pose.closed
    return worker,events


def test_full_pipeline_events_overlay_and_release():
    w,events=run_fake()
    assert len([e for e in events if e['type']=='report'])==1
    issues=[e['issue'] for e in events if e['type']=='issue']
    assert [i['code'] for i in issues]==['SQUAT_SHALLOW']
    assert w.video_queue.qsize()<=2
    frame,state,*_=w.video_queue.get()
    assert np.any(frame!=22) and state['completed_reps']==1


def test_occlusion_produces_no_false_report():
    w,events=run_fake('occluded')
    assert not [e for e in events if e['type']=='report']


def test_recording_can_be_loaded_with_timestamps(tmp_path):
    w,events=run_fake('correct',tmp_path)
    result=next(e['result'] for e in events if e['type']=='record_saved')
    with np.load(result['landmarks']) as d:
        assert d['landmarks'].shape[1:]==(33,4)
        assert np.all(np.diff(d['timestamps'])>0)
        assert int(d['width'])==960
    cap=cv2.VideoCapture(result['video'])
    assert cap.isOpened();assert cap.read()[0];cap.release()


def test_mirror_changes_only_render_and_has_guidelines():
    a=make_landmarks(progress=.5);old=a.copy()
    e=MappingEngine();r=e.update(a,960,540,0);r['armed']=True
    blank=np.zeros((540,960,3),dtype=np.uint8)
    normal=render_pose(blank,a,r,highlight='knee')
    mirror=render_pose(blank,a,r,highlight='knee',mirror=True)
    assert np.array_equal(a,old)
    assert not np.array_equal(normal,mirror)
    assert np.count_nonzero(normal)>1000


def test_missing_korean_voice_falls_back_without_worker_failure():
    warnings=[]
    def broken():raise RuntimeError('No Korean voice')
    s=SpeechCoach(warnings.append,broken);s.set_enabled(True);s.say('테스트')
    s.thread.join(2)
    assert warnings and not s.enabled.is_set()
    s.close()


def test_speech_queue_is_bounded_and_disable_clears():
    class Backend:
        def say(self,t):pass
        def runAndWait(self):time.sleep(.05)
        def stop(self):pass
    s=SpeechCoach(backend_factory=Backend);s.set_enabled(True)
    for i in range(100):s.say(str(i))
    assert s.queue.qsize()<=1
    s.set_enabled(False);assert s.queue.empty();s.close()


def test_actual_mediapipe_video_pipeline_on_blank_frames(tmp_path):
    # Actual MediaPipe inference + actual OpenCV codec; blank input must never yield a rep.
    video=tmp_path/'blank.mp4'
    out=cv2.VideoWriter(str(video),cv2.VideoWriter_fourcc(*'mp4v'),15,(320,240))
    assert out.isOpened()
    for i in range(15):out.write(np.zeros((240,320,3),dtype=np.uint8))
    out.release()
    w=LiveWorker(str(video),realtime=False,voice=False)
    w.start();w.thread.join(30)
    events=[]
    while not w.event_queue.empty():events.append(w.event_queue.get())
    assert not w.thread.is_alive()
    assert not [e for e in events if e['type'] in ('error','report')]
    assert next(e for e in events if e['type']=='stopped')['frames']==15


def test_unopenable_camera_is_reported_and_released():
    cap=FakeCapture(0);cap.isOpened=lambda:False
    pose=FakePose([])
    w=LiveWorker(capture_factory=lambda s:cap,pose_factory=lambda:pose)
    w.start();w.thread.join(5)
    events=[]
    while not w.event_queue.empty():events.append(w.event_queue.get())
    assert any(e['type']=='error' for e in events)
    assert cap.closed and pose.closed


def test_original_checkpoint_strict_load_inference_and_reset():
    pytest.importorskip('torch')
    from prototype.classifier import OptionalClassifier
    c=OptionalClassifier()
    assert len(c.names)==6 and c.names[3]=='squat'
    for i in range(80):text=c.update(make_landmarks(progress=.5))
    assert isinstance(text,str)
    c.update(np.full((33,4),np.nan))
    assert c.pre.buffer_size==60  # short loss preserves collected observations
    for _ in range(15):c.update(np.full((33,4),np.nan))
    assert c.pre.buffer_size==0


def test_reference_activation_creates_missing_reference_directory(tmp_path,monkeypatch):
    import mapping_engine.specs as specs
    import mapping_engine.engine as engine
    import mapping_engine.train_profile as train
    import prototype.live_app as ui
    from test_engine import sequence
    local=tmp_path/'engine';(local/'configs').mkdir(parents=True)
    (local/'configs'/'squat.json').write_bytes((specs.ROOT/'configs'/'squat.json').read_bytes())
    for module,name in [(specs,'ROOT'),(engine,'ROOT'),(train,'ROOT'),(ui,'ENGINE_ROOT')]:
        monkeypatch.setattr(module,name,local)
    data=list(sequence(reps=3));npz=tmp_path/'assumed_correct.npz'
    np.savez(npz,landmarks=np.stack([a for t,a in data]),timestamps=np.array([t for t,a in data]),fps=30,width=960,height=540)
    result=ui.activate_profile('squat',[npz])
    assert Path(result['reference']).exists()
    assert (Path(result['backup'])/'squat.json').exists()
    loaded=MappingEngine()
    assert loaded.reference is not None
    assert loaded.reference['calibration_reps']==3
