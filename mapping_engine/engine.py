"""Time-based side-squat feedback. Classification confidence is not form quality."""
from collections import deque
import json
import math
import numpy as np
from .features import extract_features
from .specs import ROOT, load_spec
from .dtw import compare


class MappingEngine:
    def __init__(self, exercise='squat', visibility_threshold=.55, adaptive_neutral=True):
        self.visibility_threshold = visibility_threshold
        self.adaptive_neutral = adaptive_neutral
        self.set_exercise(exercise)

    def set_exercise(self, exercise):
        self.spec = load_spec(exercise)
        self.exercise = self.spec['id']
        self.reference = None
        path = ROOT / 'references' / self.spec['reference']
        if path.is_file():
            ref = json.loads(path.read_text(encoding='utf8'))
            if ref.get('exercise') != self.exercise:
                raise ValueError('Reference exercise mismatch')
            if ref.get('origin') not in ('approved_real_landmarks_local_calibration', 'training_landmarks_assumed_correct'):
                raise ValueError('Only real recorded landmark references may be activated')
            self.reference = ref
        self.reset()

    def reset(self):
        self.phase = 'idle'
        self.frame_num = self.rep_num = self.completed_reps = 0
        self.side = None
        self.filtered = {}
        self.last_t = self.last_valid_t = None
        self.armed = False
        self.neutral_samples = deque(maxlen=90)
        self.neutral_anchor = None
        self.neutral_height = None
        self.standing_since = self.start_since = self.turn_since = self.return_since = None
        self.rep_samples = []
        self.rep_issues = []
        self.peak_record = None
        self.peak_progress = 0.
        self.invalid_in_rep = 0
        self.emitted_codes = set()
        self.breach_since = {}
        self.last_report = None
        self.history = deque(maxlen=120)
        self.wait_for_reset = False
        self.start_t = None

    def _progress(self, value):
        start = self.neutral_anchor or float(self.spec['phase']['start_value'])
        return float(np.clip((start-value)/max(30.,start-float(self.spec['phase']['peak_value'])),0,1.5))

    def _snapshot(self, obs, t, p=None, issues=None, event=None, report=None):
        phase = 'peak' if event == 'PEAK_CONFIRMED' else self.phase
        out = dict(frame=self.frame_num,timestamp=round(t,3),exercise=self.exercise,
                   valid=obs['valid'],reason=obs['reason'],side=obs['side'],phase=phase,
                   phase_label=self.spec['phase']['labels'].get(phase,phase),progress=p,
                   values=obs['values'],rep=self.rep_num,completed_reps=self.completed_reps,
                   armed=self.armed,event=event,issues=issues or [],report=report,
                   landmarks=obs['landmarks'],reference_available=self.reference is not None,
                   threshold_source=self.spec['threshold_source'],
                   guides={r['feature']:r['value'] for r in self.spec['rules']})
        self.history.append(out)
        return out

    def _abort(self):
        self.phase = 'idle'
        self.armed = False
        self.wait_for_reset = True
        self.side = None
        self.filtered.clear()
        self.neutral_samples.clear()
        self.standing_since = self.start_since = self.turn_since = self.return_since = None
        self.rep_samples = []
        self.rep_issues = []
        self.peak_record = None
        self.breach_since.clear()

    def _issue(self, rule, value, phase, frame, t, side):
        return dict(code=rule['code'],message=rule['message'],severity='warning',joint=rule['joint'],
                    phase=phase,frame=frame,timestamp=round(t,3),
                    evidence=dict(feature=rule['feature'],measured=round(value,2),
                    operator=rule['operator'],threshold=float(rule['value']),unit=rule.get('unit','deg'),
                    side=side,source=rule.get('threshold_source',self.spec['threshold_source'])))

    def _evaluate(self, when, vals, t, side, frame=None):
        out=[]
        for rule in self.spec['rules']:
            if rule['when'] not in (when,'all'): continue
            val=vals.get(rule['feature'])
            if val is None: continue
            code=rule['code']
            breach=val>rule['value'] if rule['operator']=='max' else val<rule['value']
            if not breach:
                self.breach_since.pop(code,None)
                continue
            self.breach_since.setdefault(code,t)
            dwell=0 if when=='peak' else float(rule.get('persistence_sec',.25))
            if code not in self.emitted_codes and t-self.breach_since[code]>=dwell:
                phase='peak' if when=='peak' else self.phase
                issue=self._issue(rule,val,phase,frame or self.frame_num,t,side)
                out.append(issue)
                self.rep_issues.append(issue)
                self.emitted_codes.add(code)
        return out

    def _finish(self, t):
        rows=[s['values'] for s in self.rep_samples]
        ratio=len(rows)/max(1,len(rows)+self.invalid_in_rep)
        if self.reference is None:
            dtw=dict(valid=False,reason='NO_REAL_REFERENCE')
        elif ratio < .9 or len(rows)<12:
            dtw=dict(valid=False,reason='INSUFFICIENT_VALID_SEQUENCE')
        else:
            dtw=compare(self.reference['frames'],rows,self.spec['dtw_features'])
        self.completed_reps+=1
        report=dict(exercise=self.exercise,rep=self.rep_num,completed_rep=self.completed_reps,
                    duration_sec=round(t-self.start_t,2),start_frame=self.rep_samples[0]['frame'],
                    end_frame=self.frame_num,valid_ratio=round(ratio,3),issues=list(self.rep_issues),
                    min_knee_angle=round(self.peak_record['values']['knee_angle'],2),
                    max_trunk_lean=round(max(s['values']['trunk_lean'] for s in self.rep_samples),2),
                    phases={phase:sum(s['phase']==phase for s in self.rep_samples) for phase in ('outgoing','incoming')},
                    dtw=dtw,reference_origin=self.reference.get('origin') if self.reference else None,
                    threshold_source=self.spec['threshold_source'],
                    note='Configured rule comparison; no form accuracy percentage is estimated.')
        self.last_report=report
        return report

    def update(self, landmarks, width=1280, height=720, timestamp=None):
        self.frame_num+=1
        t=float(timestamp) if timestamp is not None else self.frame_num/30
        if not math.isfinite(t) or (self.last_t is not None and t<=self.last_t):
            raise ValueError('Timestamps must be finite and strictly increasing')
        delta=t-self.last_t if self.last_t is not None else 1/30
        self.last_t=t
        obs=extract_features(landmarks,width,height,self.visibility_threshold,side=self.side)
        moving=self.phase in ('outgoing','incoming')
        # A long sampling gap cannot be treated as a continuous rep, even if both endpoints are visible.
        if moving and self.last_valid_t is not None and t-self.last_valid_t>.5:
            self._abort()
            obs['valid']=False;obs['reason']='INPUT_GAP'
            return self._snapshot(obs,t,event='REPETITION_ABORTED_INPUT_LOSS')
        if obs['valid'] and moving and self.filtered and delta<.16:
            if abs(obs['values']['knee_angle']-self.filtered['knee_angle'])>60:
                obs['valid']=False;obs['reason']='LANDMARK_JUMP'
        if not obs['valid']:
            self.standing_since=self.start_since=self.turn_since=self.return_since=None
            self.breach_since.clear()
            if moving:self.invalid_in_rep+=1
            else:
                self.armed=False
                self.side=None
                self.neutral_samples.clear()
                self.filtered.clear()
            return self._snapshot(obs,t,event='EVALUATION_PAUSED')
        self.last_valid_t=t
        # Time-based low-pass, so thresholds do not depend on CPU FPS.
        alpha=1-math.exp(-max(delta,.001)/.065)
        for key,val in obs['values'].items():
            if val is not None:self.filtered[key]=alpha*val+(1-alpha)*self.filtered.get(key,val)
        vals=self.filtered.copy()
        obs['values']=vals
        knee=vals['knee_angle']; height_rel=vals['hip_ankle_height']
        if not self.armed:
            stable=knee>=155 and vals['trunk_lean']<40
            if stable:
                if self.standing_since is None:self.standing_since=t
                self.neutral_samples.append(knee)
                if t-self.standing_since>=.35 and np.ptp(list(self.neutral_samples)[-10:])<10:
                    self.armed=True;self.wait_for_reset=False
                    self.neutral_anchor=float(np.median(self.neutral_samples))
                    self.neutral_height=height_rel
                    self.side=obs['side']
            else:
                self.standing_since=None;self.neutral_samples.clear()
            if not self.armed:
                obs['reason']='STAND_TO_START'
                return self._snapshot(obs,t,0,event='AWAITING_STANDING_RESET')
        p=self._progress(knee)
        event=None;issues=[]
        if self.phase in ('idle','complete'):
            if p>=.11 and height_rel<self.neutral_height-.025:
                if self.start_since is None:self.start_since=t
                if t-self.start_since>=.08:
                    self.phase='outgoing';self.rep_num+=1
                    self.start_t=t;self.rep_samples=[];self.rep_issues=[]
                    self.peak_record=None;self.peak_progress=0
                    self.invalid_in_rep=0;self.emitted_codes.clear();self.breach_since.clear()
                    self.return_since=self.turn_since=None
                    event='REP_STARTED'
            else:self.start_since=None
        if self.phase in ('outgoing','incoming'):
            if t-self.start_t>20 or len(self.rep_samples)>=1800:
                self._abort()
                return self._snapshot(obs,t,p,event='REPETITION_ABORTED_TIMEOUT')
            if self.peak_record is None or knee<self.peak_record['values']['knee_angle']:
                self.peak_progress=max(p,self.peak_progress)
                self.peak_record=dict(frame=self.frame_num,t=t,values=vals.copy(),obs=obs.copy())
            if self.phase=='outgoing':
                turned=(self.neutral_anchor-self.peak_record['values']['knee_angle']>=15
                        and p<self.peak_progress-.055
                        and height_rel>self.peak_record['values']['hip_ankle_height']+.015)
                if turned:
                    if self.turn_since is None:self.turn_since=t
                    if t-self.turn_since>=.07:
                        self.phase='incoming';event='PEAK_CONFIRMED'
                        pr=self.peak_record
                        issues+=self._evaluate('peak',pr['values'],pr['t'],obs['side'],pr['frame'])
                else:self.turn_since=None
                if p<.04 and t-self.start_t>.65 and self.phase=='outgoing':
                    self._abort()
                    return self._snapshot(obs,t,p,event='REPETITION_ABORTED_SMALL_MOTION')
            self.rep_samples.append(dict(valid=True,t=t,frame=self.frame_num,values=vals.copy(),phase=self.phase))
            issues+=self._evaluate('moving',vals,t,obs['side'])
        if self.phase=='incoming':
            if p<=.12:
                if self.return_since is None:self.return_since=t
                if t-self.return_since>=.15:
                    if t-self.start_t<.65:
                        self._abort()
                        return self._snapshot(obs,t,p,event='REPETITION_ABORTED_TOO_FAST')
                    report=self._finish(t)
                    self.phase='complete';self.start_since=None
                    return self._snapshot(obs,t,p,issues,'REP_COMPLETED',report)
            else:self.return_since=None
        return self._snapshot(obs,t,p,issues,event)
