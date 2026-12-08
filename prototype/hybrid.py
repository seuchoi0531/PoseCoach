"""Model-led routing with observed-geometry support and bounded pre-roll.

Geometry does not invent a class when model evidence is absent. Raw model
scores remain separate from routed decisions; missing joints never generate
correction or a synthetic rep. Pre-roll contains only original observations.
"""
from collections import deque
import numpy as np
from mapping_engine.auto_feedback import AutoFeedbackEngine, EXERCISES, observe, required
from mapping_engine.features import SIDES, _angle

def geometry(a,w,h,session=None):
    o=observe(a,w,h)
    if not o['valid']:return set(),set()
    p=o['p'];s=o['scale']
    possible=set();evidence=set()
    for ix in SIDES.values():
        sh,hip,knee,ank=[ix[k] for k in ('shoulder','hip','knee','ankle')]
        if required(o,[sh,hip,knee,ank]) is None:
            angle=_angle(p[hip],p[knee],p[ank])
            span=p[ank]-p[sh]
            side_ok=o['view']=='side' or (session=='squat' and o['view']=='unknown' and o['shoulder_ratio']<.9 and o['hip_ratio']<.60)
            if side_ok and p[hip,1]>p[sh,1] and p[ank,1]>p[hip,1] and angle is not None:
                possible.add('squat')
                if angle<150 or (session=='squat' and angle<170 and abs(p[sh,0]-p[hip,0])>s*.40):evidence.add('squat')
        if required(o,[sh,hip,ank]) is None:
            span=p[ank]-p[sh]
            if o['view']=='side' and abs(span[0])>s*.8 and abs(span[1])<=abs(span[0])*.65:
                possible.add('plank')
                if any(required(o,[ix[k]]) is None for k in ('elbow','wrist')):
                    evidence.add('plank')
        arm=[sh,ix['elbow'],ix['wrist'],hip]
        if required(o,arm) is None and p[hip,1]>p[sh,1]+s*.7:
            rise=(p[sh,1]-p[ix['wrist'],1])/s
            if rise>-.35:possible.add('overhead_press')
            if rise>.15:evidence.add('overhead_press')
    return possible,evidence

class HybridFeedback:
    def __init__(self):
        self.engine=AutoFeedbackEngine()
        self.buffer=deque(maxlen=180)
        self.last_t=None
        self.last_support=None
        self.candidate=None
        self.candidate_since=None
        self.last_routed=None
        self.last_replay_prediction=None
        self.session=None
        self.last_activity=None
        self.switch_candidate=None
        self.switch_since=None

    @property
    def exercise(self):return self.engine.exercise

    @property
    def reference(self):return self.engine.reference

    @property
    def counts(self):return self.engine.counts

    def update(self,a,w,h,t,decision,manual=False):
        gap=self.last_t is not None and t-self.last_t>.5
        self.last_t=t
        if gap:
            self.buffer.clear();self.last_support=None;self.candidate=None;self.last_routed=None;self.last_replay_prediction=None
            self.session=None;self.last_activity=None;self.switch_candidate=None;self.switch_since=None
        possible,evidence=geometry(a,w,h,self.session)
        d=dict(decision or {})
        observed=d.get('timestamp')
        fresh=observed is not None and 0<=t-observed<=.8
        raw=d.get('raw_probabilities',d.get('probabilities',{})) if fresh else {}
        strong=d.get('label') if d.get('stable') and fresh else None
        route=strong if strong in EXERCISES else None
        source='MODEL'
        if manual:
            route='overhead_press';source='USER_SELECTED'
        elif route not in possible and possible:
            # A class incompatible with measured pose is not a correctness verdict.
            route=None
        # The candidate must be a model-supported exercise, not a geometry-only guess.
        candidate=max(evidence,key=lambda k:raw.get(k,0),default=None)
        if candidate and raw.get(candidate,0)>=.40 and raw.get(candidate,0)>=max(raw.values(),default=0)-.12:
            if self.candidate!=candidate:self.candidate=candidate;self.candidate_since=t
            if route is None and t-self.candidate_since>=.16:
                route=candidate;source='MODEL_GEOMETRY'
        else:self.candidate=None;self.candidate_since=None
        # Session continuity is separate from model confidence. A session can
        # only start with model support, but a neutral interval between reps
        # must not reset the movement state. Real rest, missing input and a
        # sustained supported switch still end the session.
        active=self.session
        phase=self.engine.squat.phase if self.engine.squat else self.engine.phase
        ongoing=phase in ('outgoing','incoming','press_up','press_down','hold')
        if manual:
            self.session=route
        elif active in EXERCISES:
            if active in evidence or (route==active and active in possible and raw.get(active,0)>=.55):
                self.last_activity=t
            if active in possible:
                self.last_support=t
            conflict=route in EXERCISES and route!=active and route in evidence
            if conflict:
                if self.switch_candidate!=route:self.switch_candidate=route;self.switch_since=t
            else:self.switch_candidate=None;self.switch_since=None
            switch=conflict and t-self.switch_since>=.55 and (not ongoing or active not in possible)
            usable=active in possible
            recent=(self.last_activity is not None and t-self.last_activity<=(8. if active=='squat' else 3.))
            if switch:
                self.session=route;self.last_activity=t;self.last_support=t
            elif usable and (recent or (route==active and active in evidence)):
                if route!=active:source='SESSION_CONTINUITY'
                route=active
            elif not usable and self.last_support is not None and t-self.last_support<=.5:
                route=active;source='TRACKING_GRACE'
            else:
                self.session=None
                # A stale model label standing still is not a new set.
                if route==active and active not in evidence:route=None
        if route in EXERCISES and self.session!=route:
            self.session=route;self.last_activity=t;self.last_support=t
        if route and route in possible:
            self.last_support=t
        effective=dict(label=route or 'idle',stable=bool(route or strong=='idle'),confidence=raw.get(route,d.get('confidence',0.)),
                       timestamp=t,reason=d.get('reason') or 'CLASSIFYING',source=source)
        if route:effective['reason']=None
        elif strong in EXERCISES:effective['reason']='GEOMETRY_MISMATCH'
        elif not fresh and d.get('timestamp') is not None:effective['reason']='MODEL_STALE'
        recovered=[]
        replay_route=route or (strong if strong in ('squat','overhead_press') else None)
        # Only replay uncommitted frames from the neutral/warm-up interval.
        # Never replay another workout or previously-counted repetitions.
        if replay_route and self.last_routed is None and self.buffer and not manual and not gap and (route or observed!=self.last_replay_prediction):
            self.last_replay_prediction=observed
            history=list(self.buffer)
            prior=self.engine
            new=AutoFeedbackEngine();new.counts=dict(prior.counts)
            # Keep global frame ordering in logs.
            new.frame=max(0,prior.frame-len(history))
            for time,landmarks,width,height in history:
                past=dict(effective,label=replay_route,stable=True,reason=None,timestamp=time)
                state=new.update(landmarks,width,height,time,past)
                if state.get('report') and state['exercise']==replay_route and replay_route!='plank':
                    report=dict(state['report'],recovered_from_buffer=True)
                    recovered.append(report)
            # When the action already ended, commit only verified complete
            # repetitions, not a partially reconstructed exercise.
            if route or recovered:
                self.engine=new;self.buffer.clear()
        result=self.engine.update(a,w,h,t,effective)
        if result.get('report') and route==self.session:self.last_activity=t
        if recovered:
            result['recovered_reports']=recovered
        if route:
            self.buffer.clear()
        else:
            if self.last_routed is not None:self.buffer.clear()
            self.buffer.append((t,np.asarray(a).copy(),w,h))
            while self.buffer and t-self.buffer[0][0]>4.:self.buffer.popleft()
        self.last_routed=route
        result['routing']=effective
        result['session_exercise']=self.session
        return result
