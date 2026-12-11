"""Live posture analysis used by the desktop UI.

All camera and MediaPipe access is lazy to support deterministic no-camera tests.
The mapping evaluation is always the actual MappingEngine, never UI heuristics.
"""
from __future__ import annotations
import json
import os
import queue
import sys
import threading
import time
import traceback
from collections import Counter, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from mapping_engine import MappingEngine, list_exercises
from mapping_engine.features import SIDES

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(sys.executable).resolve().parent if getattr(sys, 'frozen', False) else ROOT
RECORDINGS = OUTPUT_ROOT / 'recordings'

POSE_EDGES = [(11,12),(11,23),(12,24),(23,24),
              (11,13),(13,15),(12,14),(14,16),
              (23,25),(25,27),(24,26),(26,28)]
COLOR_TEAL = (174, 231, 85)   # BGR
COLOR_ORANGE = (73, 158, 251)
COLOR_SKY = (244, 198, 102)


def image_landmarks(pose_result):
    lm = getattr(pose_result, 'pose_landmarks', None)
    if lm is None:
        return np.full((33,4), np.nan, dtype=np.float32)
    return np.array([(p.x,p.y,p.z,p.visibility) for p in lm.landmark], dtype=np.float32)


def dashed(display, start, end, color, thickness=2):
    a=np.asarray(start,float);b=np.asarray(end,float)
    length=np.linalg.norm(b-a)
    for offset in range(0,int(length),16):
        p=a+(b-a)*offset/max(1,length)
        q=a+(b-a)*min(offset+8,length)/max(1,length)
        cv2.line(display,tuple(p.astype(int)),tuple(q.astype(int)),color,thickness,cv2.LINE_AA)


def render_pose(frame, landmarks, result, highlight=None, mirror=False):
    display=cv2.flip(frame,1) if mirror else frame.copy()
    h,w=display.shape[:2]
    a=np.asarray(landmarks).copy()
    if mirror:a[:,0]=1-a[:,0]
    if a.shape==(33,4) and np.isfinite(a).all():
        pts=a[:,:2]*[w,h]
        coords=[tuple(np.clip(p,[-w,-h],[2*w,2*h]).astype(int)) for p in pts]
        for j,k in POSE_EDGES:
            if min(a[j,3],a[k,3])>=.55:
                cv2.line(display,coords[j],coords[k],(80,115,130),2,cv2.LINE_AA)
        ids=SIDES.get(result.get('side'),{})
        if result['valid'] and ids and result.get('exercise')=='squat':
            hi=ids.get(highlight)
            for name in ('shoulder','hip','knee','ankle'):
                idx=ids[name]
                cv2.circle(display,coords[idx],7,COLOR_ORANGE if idx==hi else COLOR_TEAL,-1,cv2.LINE_AA)
                if idx==hi:cv2.circle(display,coords[idx],17,COLOR_ORANGE,2,cv2.LINE_AA)
            hip,sh,knee,ankle=[pts[ids[k]] for k in ('hip','shoulder','knee','ankle')]
            length=np.linalg.norm(sh-hip)
            dashed(display,hip,hip+[0,-length],COLOR_SKY)
            threshold=float(result.get('guides',{}).get('trunk_lean',47))
            theta=np.deg2rad(threshold)
            for sign in (-1,1):
                dashed(display,hip,hip+[sign*length*np.sin(theta),-length*np.cos(theta)],(120,125,75),1)
            if highlight=='knee':
                target=np.deg2rad(float(result.get('guides',{}).get('knee_angle',119)))
                v=ankle-knee;v=v/max(np.linalg.norm(v),1e-6)
                candidates=[]
                for sign in (-1,1):
                    c,sn=np.cos(target),sign*np.sin(target)
                    candidates.append(knee+np.array([c*v[0]-sn*v[1],sn*v[0]+c*v[1]])*np.linalg.norm(hip-knee))
                target_hip=min(candidates,key=lambda p:np.linalg.norm(p-hip))
                dashed(display,knee,target_hip,COLOR_ORANGE,3)
                cv2.circle(display,tuple(target_hip.astype(int)),6,COLOR_ORANGE,2)
            value=result['values'].get('knee_angle')
            if value is not None:
                location=tuple(np.clip(knee+[12,-14],[10,50],[w-140,h-20]).astype(int))
                cv2.putText(display,f"Knee {value:.0f} deg",location,cv2.FONT_HERSHEY_SIMPLEX,.55,COLOR_TEAL,2,cv2.LINE_AA)
    if result['valid'] and np.isfinite(a).all():
        pts=a[:,:2]*[w,h]
        if result.get('guide_line'):
            j,k=result['guide_line'];dashed(display,pts[j],pts[k],COLOR_SKY,3)
        if result.get('horizontal_guide'):
            j,k=result['horizontal_guide'];dashed(display,pts[j],np.array([pts[k,0],pts[j,1]]),COLOR_TEAL,2)
        for j,k in result.get('guide_pairs',[]):
            dashed(display,pts[j],np.array([pts[j,0],pts[k,1]]),COLOR_SKY,2)
        if result.get('exercise')=='overhead_press' and result.get('feedback_scope')=='full':
            dashed(display,pts[15],np.array([pts[16,0],pts[15,1]]),COLOR_SKY,2)
        if highlight and result.get('exercise')!='squat':
            sides=SIDES.values() if result.get('exercise')=='overhead_press' and result.get('feedback_scope')=='full' else [SIDES.get(result.get('side'),{})]
            if result.get('exercise')=='plank' and highlight=='knee' and result.get('plank_current_cues'):
                cue=primary_issue(result['plank_current_cues'])
                sides=[SIDES[cue.get('side',result['side'])]]
            for side in sides:
                if highlight=='head' and result.get('exercise')=='plank':
                    idx=7 if result.get('side')=='left' else 8
                    if a[idx,3]>=.55:cv2.circle(display,tuple(pts[idx].astype(int)),13,COLOR_ORANGE,3)
                if highlight in side:cv2.circle(display,tuple(pts[side[highlight]].astype(int)),13,COLOR_ORANGE,3)
    cv2.rectangle(display,(0,0),(w,42),(15,24,36),-1)
    status='TRACKING' if result['valid'] and result.get('armed') else 'POSITION CHECK'
    cv2.putText(display,status,(14,27),cv2.FONT_HERSHEY_SIMPLEX,.6,COLOR_TEAL if result['valid'] else COLOR_ORANGE,2,cv2.LINE_AA)
    count=result.get("completed_reps",0)
    caption="REP"
    if result.get("exercise")=="plank":
        count=f"{result.get('hold_sec',0):.0f}s";caption="HOLD"
    if result.get("exercise")=="idle" and result.get("counts"):
        count=sum(result["counts"].get(k,0) for k in ("squat","overhead_press"));caption="TOTAL"
    cv2.putText(display,f"{result.get('phase','idle').upper()} | {caption} {count}",(max(14,w-260),27),cv2.FONT_HERSHEY_SIMPLEX,.55,(225,227,232),2,cv2.LINE_AA)
    cv2.putText(display,'Guides: experimental limits | View: '+result.get('view','side'),(14,h-16),cv2.FONT_HERSHEY_SIMPLEX,.45,(210,220,225),1,cv2.LINE_AA)
    return display


from .classifier import OptionalClassifier
from .hybrid import HybridFeedback
from .speech import SpeechCoach, PHASES
from .announcements import FeedbackAnnouncements
from .issue_priority import primary_issue


class VideoRecorder:
    """Records local video and per-frame true landmark observations for calibration."""
    def __init__(self, directory=RECORDINGS):
        self.directory=Path(directory)
        self.writer=None
        self.frames=[]
        self.times=[]
        self.base=None
        self.shape=None
        self.count=0
        self.exercise=None

    @property
    def active(self): return self.base is not None

    def begin(self, exercise, shape, fps=20):
        self.directory.mkdir(parents=True,exist_ok=True)
        name=f'{datetime.now():%Y%m%d_%H%M%S}_{exercise}'
        base=self.directory/name
        idx=1
        while base.with_suffix('.npz').exists() or base.with_suffix('.mp4').exists():
            base=self.directory/f'{name}_{idx}'
            idx+=1
        h,w=shape[:2]
        writer=cv2.VideoWriter(str(base.with_suffix('.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),float(fps),(w,h))
        if not writer.isOpened():
            raise RuntimeError('MP4 녹화 파일을 열 수 없습니다. 녹화 저장 폴더를 확인하세요.')
        self.writer=writer
        self.base=base
        self.frames=[]
        self.times=[]
        self.count=0
        self.shape=(h,w)
        self.exercise=exercise

    def append(self, frame, landmarks, t):
        if not self.active:return
        if frame.shape[:2]!=self.shape: raise ValueError('녹화 중 해상도가 바뀌었습니다.')
        if self.count >= 9000:
            raise RuntimeError('녹화 한도 9000프레임에 도달했습니다. 저장 후 새 녹화를 시작하세요.')
        self.writer.write(frame)
        self.frames.append(np.asarray(landmarks, dtype=np.float32).copy())
        self.times.append(float(t))
        self.count+=1

    def end(self):
        if not self.active: return None
        self.writer.release()
        base=self.base
        h,w=self.shape
        if len(self.times)>1:
            elapsed=self.times[-1]-self.times[0]
            measured_fps=(len(self.times)-1)/elapsed if elapsed>0 else 20.0
        else: measured_fps=20.
        np.savez_compressed(str(base.with_suffix('.npz')),
            landmarks=np.asarray(self.frames,dtype=np.float32),
            fps=np.float32(measured_fps), width=np.int32(w),height=np.int32(h),
            timestamps=np.asarray(self.times,dtype=np.float64))
        result={'video':str(base.with_suffix('.mp4')),'landmarks':str(base.with_suffix('.npz')),
                'frames':self.count,'fps_estimate':round(measured_fps,2)}
        self.writer=None
        self.base=None
        self.frames=[]
        self.times=[]
        return result


def source_capture(source):
    """DSHOW first for Windows USB webcams; fallback to default backend."""
    if isinstance(source,int) and sys.platform=='win32':
        cap=cv2.VideoCapture(source,cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap=cv2.VideoCapture(source)
    else:
        cap=cv2.VideoCapture(source)
    if cap.isOpened() and isinstance(source,int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,960)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,540)
        cap.set(cv2.CAP_PROP_FPS,30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE,1)
    return cap


class LiveWorker:
    """Owns capture, MediaPipe, MappingEngine and video output in a non-UI thread.

    UI sees latest frame only; reports/errors travel via reliable separate event queue.
    """
    def __init__(self, source=0, exercise='auto', mirror=True, complexity=1,
                 auto_map=None, checkpoint=None, capture_factory=source_capture,
                 pose_factory=None, recorder_factory=VideoRecorder, voice=False, engine_factory=MappingEngine, realtime=True, classifier_factory=OptionalClassifier, feedback_mode='auto', rotate_180=False):
        self.source=source
        self.feedback_mode=feedback_mode
        self.classifier_factory=classifier_factory
        self.realtime=bool(realtime)
        self.exercise=exercise
        self.mirror=bool(mirror)
        self.rotate_180=rotate_180
        self.complexity=int(complexity)
        self.auto_map=auto_map
        self.checkpoint=checkpoint
        self.capture_factory=capture_factory
        self.pose_factory=pose_factory
        self.recorder_factory=recorder_factory
        self.engine_factory=engine_factory
        self.voice_enabled=bool(voice)
        self.speech=None
        self.stop_event=threading.Event()
        self.record_event=threading.Event()
        self.video_queue=queue.Queue(maxsize=2)
        self.event_queue=queue.Queue()
        self.thread=None
        self.running=False
        self.engine=None
        self._last_highlight=None
        self._highlight_until=0.

    def start(self):
        if self.thread and self.thread.is_alive(): return False
        self.stop_event.clear()
        self.thread=threading.Thread(target=self._run,daemon=True,name='LivePostureWorker')
        self.thread.start()
        return True

    def stop(self):
        self.stop_event.set()

    def set_voice(self, enabled):
        was_enabled=self.voice_enabled
        self.voice_enabled=bool(enabled)
        if self.speech:
            self.speech.set_enabled(enabled)
            if enabled and not was_enabled:
                if self.speech.say('음성 안내가 활성화되었습니다.','start'):
                    self._emit('voice_notice',message='음성 안내가 활성화되었습니다.')

    def set_recording(self, enabled):
        if enabled:self.record_event.set()
        else:self.record_event.clear()

    def _emit(self,type_,**kwargs):
        self.event_queue.put({'type':type_,**kwargs})

    def _frame(self,frame,result,fps,class_name):
        packet=(frame,result,fps,class_name)
        if self.video_queue.full():
            try:self.video_queue.get_nowait()
            except queue.Empty:pass
        self.video_queue.put_nowait(packet)

    def _run(self):
        cap=None
        pose=None
        classifier=None
        recorder=self.recorder_factory()
        frame_index=0
        start_monotonic=time.monotonic()
        last_tick=start_monotonic
        ema_fps=0.
        try:
            self.speech=SpeechCoach(notify=lambda msg:self._emit('warning',message=msg))
            self.speech.on_status=lambda msg:self._emit('voice_status',message=msg)
            self.speech.set_enabled(self.voice_enabled)
            if self.voice_enabled and self.speech.say('음성 안내가 활성화되었습니다.','start'):
                self._emit('voice_notice',message='음성 안내가 활성화되었습니다.')
            announcements=FeedbackAnnouncements()
            if self.pose_factory is None:
                import mediapipe as mp
                if not hasattr(mp,'solutions'):
                    raise RuntimeError('MediaPipe Solutions API가 없습니다. 지정된 버전을 다시 설치하세요.')
                # Create pose inside worker to avoid thread ownership issues.
                factory=lambda:mp.solutions.pose.Pose(
                    model_complexity=self.complexity,min_detection_confidence=.55,
                    min_tracking_confidence=.55,smooth_landmarks=True)
            else:
                factory=self.pose_factory
            pose=factory()
            cap=self.capture_factory(self.source)
            if not cap.isOpened():
                raise RuntimeError(f'카메라/영상 입력을 열 수 없습니다: {self.source}. 다른 앱에서 카메라를 사용 중인지 확인하세요.')
            input_fps=cap.get(cv2.CAP_PROP_FPS)
            if not np.isfinite(input_fps) or input_fps<=0 or input_fps>120:input_fps=30.
            is_video=isinstance(self.source,str)
            engine=HybridFeedback() if self.exercise=='auto' else self.engine_factory(self.exercise,adaptive_neutral=True)
            self.engine=engine
            classifier=None
            if self.exercise=='auto' or self.auto_map:
                try:
                    classifier=self.classifier_factory(self.auto_map or ROOT/'class_map.json',self.checkpoint)
                    if not is_video and hasattr(classifier,'enable_async'):classifier.enable_async()
                    if not classifier.verified:
                        self._emit('warning',message='분류 라벨 순서는 원본 어노테이션으로 추정한 상태입니다. 실제 학습 NPZ의 label_names로 확인이 필요합니다.')
                except Exception as exc:
                    raise RuntimeError('자동 운동 분류 모델을 불러올 수 없습니다. INSTALL.bat 또는 INSTALL_MODEL.bat을 실행하세요. '+str(exc)) from exc
            self.running=True
            self._emit('started',source=str(self.source),exercise=self.exercise,
                       auto=bool(classifier))
            while not self.stop_event.is_set():
                if is_video and self.realtime:
                    target=start_monotonic + frame_index/input_fps
                    remain=target-time.monotonic()
                    if remain>0 and self.stop_event.wait(min(remain,.1)):
                        break
                    if remain>.1:continue
                capture_tick=time.monotonic()
                okay,frame=cap.read()
                if not okay:
                    if is_video: self._emit('end_of_video')
                    else: self._emit('error',message='웹캠 프레임을 읽을 수 없습니다. 카메라를 다시 연결해 주세요.')
                    break
                if self.rotate_180:
                    frame=cv2.rotate(frame,cv2.ROTATE_180)
                h,w=frame.shape[:2]
                rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
                rgb.flags.writeable=False
                posed=pose.process(rgb)
                landmarks=image_landmarks(posed)
                now=time.monotonic()
                delta=now-last_tick
                if frame_index>0 and delta>.00001:
                    instantaneous=1/delta
                    ema_fps=instantaneous if ema_fps==0 else .2*instantaneous+.8*ema_fps
                last_tick=now
                timestamp=frame_index/input_fps if is_video else now-start_monotonic
                model_state=classifier.update(landmarks,timestamp=timestamp) if classifier else '규칙 엔진 단위 테스트'
                if self.exercise=='auto':
                    decision=classifier.decision
                    result=engine.update(landmarks,w,h,timestamp,decision=decision,manual=self.feedback_mode=='overhead_press')
                    result['feedback_mode']=self.feedback_mode
                    result['classification']=dict(classifier.decision)
                else:
                    result=engine.update(landmarks,w,h,timestamp)
                if getattr(self,'_previous_exercise',None)!=result['exercise']:
                    self._last_highlight=None;self.speech.clear(transient_only=True)
                    self._emit('exercise_changed',exercise=result['exercise'])
                    self._previous_exercise=result['exercise']
                result['processing_ms']=round((time.monotonic()-capture_tick)*1000,2)
                result_ui={k:v for k,v in result.items() if k not in ('landmarks',)}
                if result['issues']:
                    self._last_highlight=primary_issue(result['issues'])['joint']
                    self._highlight_until=now+4.
                    for issue in result['issues']:
                        self._emit('issue',issue=issue,rep=result['rep'])

                if result.get('event') not in (None,'AWAITING_STANDING_RESET','EVALUATION_PAUSED'):
                    self._emit('motion',event=result['event'],rep=result['rep'])
                for recovered in result.get('recovered_reports',[]):
                    self._emit('report',report=recovered)
                if result['report']:
                    self._emit('report',report=result['report'])
                announcement=announcements.update(result,timestamp)
                if announcement and self.voice_enabled:
                    message,kind=announcement
                    if self.speech.say(message,kind):self._emit('voice_notice',message=message)
                if not result['valid']:
                    self._last_highlight=None
                if not result['valid'] and frame_index%30==0:
                    self._emit('track_pause',reason=result['reason'])
                try:
                    if self.record_event.is_set():
                        if not recorder.active:
                            recorder.begin(engine.exercise,frame.shape,fps=input_fps if is_video else max(1,ema_fps or 20))
                            self._emit('record_started',path=str(recorder.base))
                        recorder.append(frame,landmarks,timestamp)
                    elif recorder.active:
                        self._emit('record_saved',result=recorder.end())
                except Exception as exc:
                    self.record_event.clear()
                    self._emit('record_error',message='녹화 기능 오류 (분석은 계속됨): '+str(exc))
                highlight=self._last_highlight if now<self._highlight_until else None
                if result.get('exercise')=='plank':
                    cues=result.get('plank_current_cues',[])
                    highlight=primary_issue(cues)['joint'] if cues else None
                display=render_pose(frame,landmarks,result,highlight,mirror=self.mirror)
                self._frame(display,result_ui,ema_fps,model_state)
                frame_index+=1
        except Exception as exc:
            self._emit('error',message=str(exc),debug=traceback.format_exc())
        finally:
            self.running=False
            if self.speech:self.speech.close()
            if classifier is not None and hasattr(classifier,'close'):classifier.close()
            try:
                if recorder.active:self._emit('record_saved',result=recorder.end())
            except Exception as exc:
                self._emit('error',message='녹화 저장 실패: '+str(exc))
            if cap is not None:cap.release()
            if pose is not None and hasattr(pose,'close'):pose.close()
            self._emit('stopped',frames=frame_index)
