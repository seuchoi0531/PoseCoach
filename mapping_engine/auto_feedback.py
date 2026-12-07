"""Model-selected feedback with independent current-frame geometry gates.

View and movement guards are conservative image heuristics, NOT learned heads.
All numerical defaults are experimental until real reference data is supplied.
"""
from collections import deque
from pathlib import Path
import json
import math
import numpy as np
from .engine import MappingEngine
from .features import SIDES, _angle

CONFIG = Path(__file__).parent / 'configs' / 'auto_feedback.json'
EXERCISES = ('squat', 'plank', 'overhead_press')


def observe(a, w, h):
    a=np.asarray(a,dtype=float)
    if a.shape!=(33,4) or not np.isfinite(a).all():
        return dict(valid=False,reason='LANDMARK_INVALID',view='unknown')
    if w<=0 or h<=0:raise ValueError('Invalid image dimensions')
    p=a[:,:2]*[w,h]
    core=[11,12,23,24]
    if min(a[core,3])<.55:
        return dict(valid=False,reason='JOINT_OCCLUDED',view='unknown')
    scale=float(np.mean([np.linalg.norm(p[11]-p[23]),np.linalg.norm(p[12]-p[24])]))
    if scale<h*.07:return dict(valid=False,reason='TOO_SMALL',view='unknown')
    sw=float(np.linalg.norm(p[11]-p[12])/scale)
    hw=float(np.linalg.norm(p[23]-p[24])/scale)
    # A gap deliberately separates side from frontal estimates (oblique/uncertain).
    if sw<.45 and hw<.40:view='side'
    elif sw>.48 and hw>.28 and abs(p[0,0]-(p[11,0]+p[12,0])/2)<.25*max(abs(p[11,0]-p[12,0]),1):view='front'
    else:view='unknown'
    # This is a front-facing candidate, not a reliable front/back classifier.
    if view=='front' and (min(a[[0,2,5],3])<.6 or p[0,1]>np.mean(p[[11,12],1])):
        view='unknown'
    # Estimated depth is only a conservative veto, never proof of correct posture.
    if view=='front' and a[0,2]-np.mean(a[[7,8],2])>.05*scale/w:
        view='rear_or_oblique'
    side=max(SIDES,key=lambda s:min(a[list(SIDES[s].values()),3]))
    return dict(valid=True,reason=None,a=a,p=p,scale=scale,view=view,side=side,
                shoulder_ratio=sw,hip_ratio=hw)


def required(o,ids):
    a=o['a']
    if min(a[ids,3])<.55:return 'JOINT_OCCLUDED'
    if np.any(a[ids,:2]<.01) or np.any(a[ids,:2]>.99):return 'OUT_OF_FRAME'
    return None


def measurements(o,exercise):
    """Shared by runtime and reference tooling. Unit: pixels / torso length."""
    p=o['p'];s=o['scale'];ix=SIDES[o['side']]
    if exercise=='squat':
        ids=[11,12,23,24,25,26,27,28]
    elif exercise=='plank':ids=[ix[k] for k in ('shoulder','elbow','wrist','hip','knee','ankle')]
    else:
        ix=SIDES[o.get('press_side',o['side'])]
        ids=([11,12,13,14,15,16,23,24] if o.get('press_full',True) else
             [ix[k] for k in ('shoulder','elbow','wrist','hip')])
    err=required(o,ids)
    if err:return {},err
    if exercise=='squat':
        kl=_angle(p[23],p[25],p[27]);kr=_angle(p[24],p[26],p[28])
        if kl is None or kr is None:return {},'DEGENERATE_GEOMETRY'
        vals=dict(knee_asymmetry=abs(kl-kr),ankle_height_gap=abs(p[27,1]-p[28,1])/s,
                  hip_height=float(np.mean(p[[23,24],1])/s))
        return vals,None
    if exercise=='plank':
        sh,hip,knee,ank=[p[ix[k]] for k in ('shoulder','hip','knee','ankle')]
        span=ank[0]-sh[0]
        if abs(span)<s*.8 or abs(ank[1]-sh[1])>abs(span)*.65:
            return {},'PLANK_POSITION_REQUIRED'
        line_y=sh[1]+(hip[0]-sh[0])*(ank[1]-sh[1])/span
        vals=dict(hip_line_offset=float((hip[1]-line_y)/s),
                  body_line_angle=_angle(sh,hip,ank),knee_angle=_angle(hip,knee,ank),
                  support_offset=float(min(abs(p[ix['elbow'],0]-sh[0]),abs(p[ix['wrist'],0]-sh[0]))/s))
    else:
        le=_angle(p[11],p[13],p[15]);re=_angle(p[12],p[14],p[16])
        sh=p[[11,12]].mean(axis=0);hip=p[[23,24]].mean(axis=0)
        if sh[1]>=hip[1]:return {},'PRESS_POSITION_REQUIRED'
        tracked=_angle(p[ix['shoulder']],p[ix['elbow']],p[ix['wrist']])
        full=o.get('press_full',True)
        vals=dict(elbow_angle=(min(le,re) if le is not None and re is not None else None) if full else tracked,
                  elbow_asymmetry=(abs(le-re) if le is not None and re is not None else None) if full else 0.,
                  wrist_height_gap=float(abs(p[15,1]-p[16,1])/s),
                  wrist_rise=float((p[ix['shoulder'],1]-p[ix['wrist'],1])/s),
                  trunk_lateral=float(abs(sh[0]-hip[0])/s))
        if not full:
            vals={k:vals[k] for k in ('elbow_angle','wrist_rise')}
    if any(v is None or not math.isfinite(v) for v in vals.values()):return {},'DEGENERATE_GEOMETRY'
    return vals,None


class AutoFeedbackEngine:
    def __init__(self,config_path=CONFIG):
        self.config=json.loads(Path(config_path).read_text(encoding='utf8'))
        self.exercise='idle';self.active=None;self.reference=None
        self.spec={'phase':{'feature':'knee_angle'}}
        self.counts={k:0 for k in EXERCISES};self.frame=0;self.last_t=None
        self.view_candidate=None;self.view_since=None
        self.pause_since=None
        self.neutral=deque(maxlen=90)
        self._reset_motion()

    def _reset_motion(self):
        self.squat=None;self.squat_anchor=None;self.phase='idle';self.since={};self.last_issue={}
        self.start_t=None;self.hold_sec=0.;self.session_issues=[]
        self.press_side=None;self.press_limited=False
        self.press_base=None;self.press_peak=None;self.press_peak_angle=0.
        self.press_peak_frame=None;self.turn_since=None;self.return_since=None
        self.plank_report_t=None

    def _base(self,o,t,reason=None):
        return dict(frame=self.frame,timestamp=round(t,3),exercise=self.exercise,
            valid=reason is None,reason=reason,side=o.get('side'),view=o.get('view','unknown'),
            phase=self.phase,phase_label={'idle':'대기','hold':'유지','press_ready':'프레스 준비',
                'press_up':'밀어 올리는 구간','press_down':'내리는 구간','complete':'반복 완료'}.get(self.phase,self.phase),
            progress=0.,values={},rep=(0 if self.exercise=='plank' else self.counts.get(self.exercise,0)+(0 if self.phase=='complete' else 1)),
            completed_reps=self.counts.get(self.exercise,0),counts=dict(self.counts),
            armed=reason is None,event=None,issues=[],report=None,landmarks=None,
            reference_available=False,threshold_source=self.config['source'],guides={},hold_sec=self.hold_sec)

    def _pause(self,o,t,reason):
        transient=reason in ('JOINT_OCCLUDED','OUT_OF_FRAME','SIDE_VIEW_REQUIRED','FRONT_VIEW_REQUIRED','VIEW_STABILIZING','LANDMARK_INVALID')
        if transient and self.active==self.exercise:
            if self.pause_since is None:self.pause_since=t
            if t-self.pause_since<=.35:
                # No feedback on unobserved geometry; only retain the phase state.
                self.since.clear()
                return self._base(o,t,reason)
        self.pause_since=None;self.active=None;self._reset_motion()
        return self._base(o,t,reason)

    def _check(self,code,feature,value,threshold,operator,joint,message,t,side,unit='ratio',dwell=.45):
        breach=value>threshold if operator=='max' else value<threshold
        if not breach:self.since.pop(code,None);return None
        self.since.setdefault(code,t)
        if t-self.since[code]<dwell or t-self.last_issue.get(code,-1e9)<5.:return None
        self.last_issue[code]=t
        issue=dict(code=code,message=message,joint=joint,severity='warning',phase=self.phase,
            exercise=self.exercise,frame=self.frame,timestamp=round(t,3),
            evidence=dict(feature=feature,measured=round(value,3),threshold=threshold,operator=operator,
                          unit=unit,side=side,source=self.config.get('rule_sources',{}).get(code,self.config['source'])))
        self.session_issues.append(issue)
        # Bound persistent plank-session memory.
        self.session_issues=self.session_issues[-100:]
        return issue

    def update(self,a,width=1280,height=720,timestamp=None,decision=None):
        self.frame+=1;t=float(timestamp) if timestamp is not None else self.frame/30.
        if not math.isfinite(t) or self.last_t is not None and t<=self.last_t:raise ValueError('Timestamps must increase')
        gap=self.last_t is not None and t-self.last_t>.5
        self.last_t=t
        o=observe(a,width,height)
        d=decision or dict(stable=False,reason='MODEL_UNAVAILABLE')
        self.exercise=d.get('label') if d.get('stable') and d.get('label') in EXERCISES else 'idle'
        # Keep only observed upright poses for a neutral start, never inferred motion.
        if o['valid'] and o['view']=='side':
            p=o['p'];k=_angle(p[23],p[25],p[27])
            if required(o,[11,12,23,24,25,26,27,28]) is None and k is not None and k>160:
                self.neutral.append((t,np.asarray(a).copy(),width,height))
        while self.neutral and t-self.neutral[0][0]>3.:self.neutral.popleft()
        if gap:
            self.neutral.clear();self.view_since=None
            return self._pause(o,t,'INPUT_GAP')
        if not o['valid']:
            self.neutral.clear();self.view_since=None
            return self._pause(o,t,o['reason'])
        if not d.get('stable') or t-d.get('timestamp',t)>.65:
            return self._pause(o,t,d.get('reason') or 'CLASSIFYING')
        if self.exercise=='idle':return self._pause(o,t,'IDLE')
        desired=None if self.exercise=='overhead_press' else 'side'
        if o['view']!=self.view_candidate:
            self.view_candidate=o['view'];self.view_since=t
        if desired and o['view']!=desired:return self._pause(o,t,'FRONT_VIEW_REQUIRED' if desired=='front' else 'SIDE_VIEW_REQUIRED')
        if self.view_since is None:self.view_since=t
        if desired and t-self.view_since<.35 and self.active!=self.exercise:return self._pause(o,t,'VIEW_STABILIZING')
        if self.exercise=='overhead_press':
            # Lock one visible arm through a repetition; switching would jump the baseline.
            arm=lambda side:[SIDES[side][k] for k in ('shoulder','elbow','wrist','hip')]
            best=max(SIDES,key=lambda side:min(o['a'][arm(side),3]))
            o['press_side']=self.press_side if self.active==self.exercise and self.press_side else best
            o['side']=o['press_side']
            zscale=o['scale']/width
            face_forward=o['a'][0,2]<np.mean(o['a'][[7,8],2])-.03*zscale
            depth_flat=abs(o['a'][11,2]-o['a'][12,2])<.35*zscale
            o['press_full']=(o['view']=='front' and face_forward and depth_flat and
                             required(o,[11,12,13,14,15,16,23,24]) is None)
        vals,err=measurements(o,self.exercise)
        if err:return self._pause(o,t,err)
        if self.exercise=='squat':
            gates=self.config['squat_guard']
            if vals['ankle_height_gap']>gates['ankle_height_gap'] or vals['knee_asymmetry']>gates['knee_asymmetry']:
                self.neutral.clear()
                return self._pause(o,t,'SQUAT_PATTERN_MISMATCH')
        if self.pause_since is not None:
            if self.exercise=='plank' and self.start_t is not None:self.start_t+=t-self.pause_since
            self.pause_since=None
        if self.active!=self.exercise:
            self._reset_motion();self.active=self.exercise
            if self.exercise=='squat':
                self.squat=MappingEngine('squat')
                for nt,na,nw,nh in self.neutral:
                    if nt<t:self.squat.update(na,nw,nh,nt)
                if self.neutral:
                    _,na,nw,nh=self.neutral[-1]
                    self.squat_anchor=(na[[23,24,27,28],:2]*[nw,nh])
            self.neutral.clear()
        if self.exercise=='squat':
            p=o['p'];ids=[23,24,27,28]
            if self.squat_anchor is not None:
                if np.max(np.linalg.norm(p[[27,28]]-self.squat_anchor[2:],axis=1))/o['scale']>.3:
                    return self._pause(o,t,'SQUAT_PATTERN_MISMATCH')
            r=self.squat.update(a,width,height,t)
            if r['armed'] and r['phase']=='idle' and self.squat_anchor is None:
                self.squat_anchor=p[ids].copy()
            if r.get('event')=='REP_STARTED' and self.squat_anchor is not None:
                if (p[[23,24],1].mean()-self.squat_anchor[:2,1].mean())/o['scale']<.03:
                    return self._pause(o,t,'SQUAT_PATTERN_MISMATCH')
            if r['report']:
                self.counts['squat']+=1
                r['report'].update(rep=self.counts['squat'],completed_rep=self.counts['squat'])
            r['rep']=self.counts['squat'] if r['report'] else self.counts['squat']+1
            r.update(view=o['view'],counts=dict(self.counts),completed_reps=self.counts['squat'])
            for issue in r['issues']:issue['exercise']='squat'
            self.reference=self.squat.reference;self.spec=self.squat.spec
            return r
        self.reference=None
        self.spec={'phase':{'feature':'body_line_angle' if self.exercise=='plank' else 'elbow_angle'}}
        r=self._plank(o,vals,t) if self.exercise=='plank' else self._press(o,vals,t)
        r['values']=vals
        return r

    def _plank(self,o,v,t):
        c=self.config['plank'];self.phase='hold'
        if self.start_t is None:self.start_t=t;self.plank_report_t=t
        self.hold_sec=t-self.start_t
        r=self._base(o,t);r['hold_sec']=round(self.hold_sec,1)
        rules=[('PLANK_HIP_SAG','hip_line_offset',c['hip_sag'],'max','hip','골반이 기준선보다 내려갔습니다. 어깨와 발목을 잇는 선에 가깝게 맞춰 주세요.'),
               ('PLANK_HIP_HIGH','hip_line_offset',-c['hip_high'],'min','hip','골반이 기준선보다 올라갔습니다. 몸통과 다리의 높이를 맞춰 주세요.'),
               ('PLANK_SUPPORT','support_offset',c['support_offset'],'max','elbow','지지하는 팔꿈치 또는 손목을 어깨 아래에 가깝게 맞춰 주세요.')]
        for code,f,lim,op,j,msg in rules:
            issue=self._check(code,f,v[f],lim,op,j,msg,t,o['side'])
            if issue:r['issues'].append(issue)
        r['guide_line']=[SIDES[o['side']]['shoulder'],SIDES[o['side']]['ankle']]
        # Periodic reports allow export of holds without inventing repetition counts.
        if t-self.plank_report_t>=5.:
            self.plank_report_t=t
            r['report']=dict(exercise='plank',kind='hold',rep=0,duration_sec=round(self.hold_sec,2),
                issues=list(self.session_issues),dtw=dict(valid=False,reason='NOT_APPLICABLE_HOLD'),
                threshold_source=self.config['source'])
        return r

    def _press(self,o,v,t):
        c=self.config['overhead_press'];rise=v['wrist_rise'];angle=v['elbow_angle']
        if self.press_side is None:self.press_side=o['press_side']
        # Once geometry is uncertain, omit correctness claims for this entire repetition.
        if not o['press_full']:
            self.press_limited=True
            self.since={k:val for k,val in self.since.items() if not k.startswith('PRESS_')}
        limited=self.press_limited
        if self.phase=='idle':
            if angle<135 and -.35<rise<.55:
                self.since.setdefault('ready',t)
                if t-self.since['ready']>=.25:
                    self.phase='press_ready';self.press_base=rise
            else:self.since.pop('ready',None)
            if self.phase=='idle':return self._base(o,t,'PRESS_READY_REQUIRED')
        event=None;report=None;issues=[]
        if self.phase in ('press_ready','complete'):
            if rise>self.press_base+.18:
                self.press_limited=not o['press_full'];limited=self.press_limited
                self.phase='press_up';self.start_t=t;self.press_peak=rise
                self.press_peak_angle=angle;self.session_issues=[];self.last_issue={};self.since={}
                self.return_since=self.turn_since=None;event='REP_STARTED'
        if self.phase in ('press_up','press_down'):
            if t-self.start_t>15:return self._pause(o,t,'MOTION_TIMEOUT')
            if self.press_peak is None or rise>=self.press_peak:
                self.press_peak=rise;self.press_peak_angle=angle;self.press_peak_frame=(t,self.frame)
            if self.phase=='press_up':
                if rise<self.press_peak-.10 and self.press_peak-self.press_base>.30:
                    if self.turn_since is None:self.turn_since=t
                    if t-self.turn_since>=.12:
                        self.phase='press_down';event='PEAK_CONFIRMED'
                        # Extension is checked at the observed peak, never during the ascent.
                        issue=None if limited else self._check('PRESS_PARTIAL','elbow_angle',self.press_peak_angle,c['top_elbow_min'],
                            'min','elbow','최고점에서 양쪽 팔꿈치를 조금 더 펴 주세요.',t,'both','deg',0.)
                        if issue:
                            issue['phase']='press_top'
                            issue['timestamp']=round(self.press_peak_frame[0],3);issue['frame']=self.press_peak_frame[1]
                            issues.append(issue)
                else:self.turn_since=None
            for code,f,lim,j,msg in [
                ('PRESS_ASYMMETRY','wrist_height_gap',c['wrist_height_gap'],'wrist','양쪽 손목의 높이를 비슷하게 맞춰 주세요.'),
                ('PRESS_ELBOW_ASYMMETRY','elbow_asymmetry',c['elbow_asymmetry'],'elbow','양쪽 팔꿈치를 비슷한 속도로 펴고 접어 주세요.'),
                ('PRESS_LATERAL','trunk_lateral',c['trunk_lateral'],'hip','몸통이 옆으로 기울었습니다. 골반 위에 어깨를 맞춰 주세요.')]:
                issue=None if limited else self._check(code,f,v[f],lim,'max',j,msg,t,'both','deg' if f=='elbow_asymmetry' else 'ratio')
                if issue:issues.append(issue)
            if self.phase=='press_down' and rise<self.press_base+.12:
                if self.return_since is None:self.return_since=t
                if t-self.return_since>=.15:
                    if t-self.start_t<.65:return self._pause(o,t,'MOTION_TOO_FAST')
                    self.counts['overhead_press']+=1;self.phase='complete';event='REP_COMPLETED'
                    report=dict(exercise='overhead_press',rep=self.counts['overhead_press'],
                        duration_sec=round(t-self.start_t,2),issues=list(self.session_issues),
                        dtw=dict(valid=False,reason='NO_REAL_REFERENCE'),threshold_source=self.config['source'],
                        feedback_scope='motion_only' if limited else 'full',tracked_side=self.press_side)
            else:self.return_since=None
        r=self._base(o,t);r.update(issues=issues,event=event,report=report,
            progress=float(np.clip((rise-self.press_base)/1.,0,1)))
        r['feedback_scope']='motion_only' if limited else 'full'
        ix=SIDES[self.press_side]
        r['guide_pairs']=[[ix['shoulder'],ix['wrist']]] if limited else [[11,15],[12,16]]
        return r
