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
    visible_torsos=[(sh,hip) for sh,hip in ((11,23),(12,24)) if min(a[[sh,hip],3])>=.55]
    if not visible_torsos:
        return dict(valid=False,reason='JOINT_OCCLUDED',view='unknown')
    scale=float(np.mean([np.linalg.norm(p[sh]-p[hip]) for sh,hip in visible_torsos]))
    if scale<h*.07:return dict(valid=False,reason='TOO_SMALL',view='unknown')
    sw=float(np.linalg.norm(p[11]-p[12])/scale)
    hw=float(np.linalg.norm(p[23]-p[24])/scale)
    # A gap deliberately separates side from frontal estimates (oblique/uncertain).
    if len(visible_torsos)==2 and sw>.48 and hw>.28 and abs(p[0,0]-(p[11,0]+p[12,0])/2)<.25*max(abs(p[11,0]-p[12,0]),1):view='front'
    elif sw<.50 and hw<.45:view='side'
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
        ids=[ix[k] for k in ('shoulder','hip','knee','ankle')]
    elif exercise=='plank':ids=[ix[k] for k in ('shoulder','hip','ankle')]
    else:
        ix=SIDES[o.get('press_side',o['side'])]
        ids=([11,12,13,14,15,16,23,24] if o.get('press_full',True) else
             [ix[k] for k in ('shoulder','elbow','wrist','hip')])
    err=required(o,ids)
    if err:return {},err
    if exercise=='squat':
        knee=_angle(p[ix['hip']],p[ix['knee']],p[ix['ankle']])
        if knee is None:return {},'DEGENERATE_GEOMETRY'
        vals=dict(knee_angle=knee,hip_height=float(p[ix['hip'],1]/s))
        if required(o,[23,24,25,26,27,28]) is None:
            kl=_angle(p[23],p[25],p[27]);kr=_angle(p[24],p[26],p[28])
            if kl is not None and kr is not None:
                vals.update(knee_asymmetry=abs(kl-kr),ankle_height_gap=abs(p[27,1]-p[28,1])/s)
        return vals,None
    if exercise=='plank':
        sh,hip,knee,ank=[p[ix[k]] for k in ('shoulder','hip','knee','ankle')]
        span=ank[0]-sh[0]
        if abs(span)<s*.8 or abs(ank[1]-sh[1])>abs(span)*.65:
            return {},'PLANK_POSITION_REQUIRED'
        line_y=sh[1]+(hip[0]-sh[0])*(ank[1]-sh[1])/span
        supports=[ix[k] for k in ('elbow','wrist') if required(o,[ix[k]]) is None]
        if not supports:return {},'JOINT_OCCLUDED'
        # A straight-body joint angle is 180 degrees; its inclination to
        # the image horizontal is zero. Distinguish the two measurements.
        vals=dict(hip_line_offset=float((hip[1]-line_y)/s),
                  body_line_angle=_angle(sh,hip,ank),
                  body_horizontal_angle=math.degrees(math.atan2(abs(ank[1]-sh[1]),abs(span))))
        # The leg nearest the camera may stay straight while the other knee folds.
        # Require stronger visibility on the opposite leg in a side view.
        for leg_side in (o['side'], 'right' if o['side']=='left' else 'left'):
            leg=SIDES[leg_side]
            ids=[leg[k] for k in ('hip','knee','ankle')]
            if required(o,ids) or (leg_side!=o['side'] and min(o['a'][ids,3])<.75):
                continue
            angle=_angle(*p[ids])
            if angle is not None and angle<vals.get('knee_angle',181):
                vals['knee_angle']=angle
                o['knee_side']=leg_side
        # An elbow must be below the shoulder, not merely share its x
        # coordinate. Never substitute the wrist for the elbow.
        elbow,wrist=ix['elbow'],ix['wrist']
        if required(o,[elbow]) is None and np.linalg.norm(p[elbow]-sh)>.10*s:
            arm=p[elbow]-sh
            vals['support_offset']=float(abs(arm[0])/s)
            vals['upper_arm_error']=abs(90.-math.degrees(math.atan2(arm[1],abs(arm[0]))))
            if required(o,[wrist]) is None:
                elbow_angle=_angle(sh,p[elbow],p[wrist])
                if elbow_angle is not None:vals['elbow_error']=abs(90.-elbow_angle)
        # MediaPipe has ears and heels, not a spinal centerline. Use these
        # optional endpoints only when visible and anatomically plausible.
        ear=7 if o['side']=='left' else 8
        heel=29 if o['side']=='left' else 30
        direction=(ank-sh)/np.linalg.norm(ank-sh)
        head_ok=(required(o,[ear]) is None and .12*s<=np.linalg.norm(p[ear]-sh)<=.85*s
                 and float(np.dot(p[ear]-sh,direction))<.05*s)
        heel_ok=(required(o,[heel]) is None and np.linalg.norm(p[heel]-ank)<=.55*s)
        if head_ok:
            head_delta=p[ear]-sh
            vals['head_line_offset']=abs(float(direction[0]*head_delta[1]-direction[1]*head_delta[0]))/s
        if head_ok and heel_ok:
            axis=p[heel]-p[ear]
            if np.linalg.norm(axis)>s:
                vals['head_heel_angle']=math.degrees(math.atan2(abs(axis[1]),abs(axis[0])))
    else:
        le=_angle(p[11],p[13],p[15]);re=_angle(p[12],p[14],p[16])
        sh=p[[11,12]].mean(axis=0) if o.get('press_full',True) else p[ix['shoulder']]
        hip=p[[23,24]].mean(axis=0) if o.get('press_full',True) else p[ix['hip']]
        if sh[1]>=hip[1]:return {},'PRESS_POSITION_REQUIRED'
        tracked=_angle(p[ix['shoulder']],p[ix['elbow']],p[ix['wrist']])
        full=o.get('press_full',True)
        vals=dict(elbow_angle=tracked,
                  elbow_asymmetry=(abs(le-re) if le is not None and re is not None else None) if full else 0.,
                  wrist_height_gap=float(abs(p[15,1]-p[16,1])/s),
                  wrist_rise=float((p[ix['shoulder'],1]-p[ix['wrist'],1])/s),
                  trunk_lateral=float(abs(sh[0]-hip[0])/s))
        if full:
            vals['bilateral_top_angle']=min(le,re) if le is not None and re is not None else None
        else:
            vals={k:vals[k] for k in ('elbow_angle','wrist_rise')}
        # Width measurements use horizontal projection in a frontal candidate
        # with all six upper-limb joints visible. They are independent of
        # the stricter bilateral balance gate and never used at side/rear.
        sw=abs(p[11,0]-p[12,0])
        if o['view']=='front' and sw>=.45*s and required(o,[11,12,13,14,15,16]) is None:
            if min(a for a in (o['a'][11,3],o['a'][12,3],o['a'][13,3],o['a'][14,3],o['a'][15,3],o['a'][16,3]))>=.70:
                vals.update(wrist_width_ratio=float(abs(p[15,0]-p[16,0])/sw),
                            elbow_width_ratio=float(abs(p[13,0]-p[14,0])/sw),
                            both_wrist_rise=float(min(p[11,1]-p[15,1],p[12,1]-p[16,1])/s))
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
        self.press_side=None;self.press_limited=False;self.press_single=False
        self.press_base=None;self.press_base_angle=None;self.press_peak=None;self.press_peak_angle=0.
        self.press_ready_samples=deque(maxlen=25);self.press_peak_full=False;self.press_top_angle=None
        self.press_peak_frame=None;self.turn_since=None;self.return_since=None
        self.plank_report_t=None;self.plank_side=None
        self.plank_alert_count=0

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
            if t-self.pause_since<=.5:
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
            p=o['p']
            leg=lambda side:[SIDES[side][k] for k in ('shoulder','hip','knee','ankle')]
            side=max(SIDES,key=lambda side:(required(o,leg(side)) is None,min(o['a'][leg(side),3])))
            ids=leg(side);k=_angle(p[ids[1]],p[ids[2]],p[ids[3]])
            if required(o,ids) is None and k is not None and k>160:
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
        side_continuity=(self.exercise=='squat' and self.active=='squat' and o['view']=='unknown' and o['shoulder_ratio']<.9 and o['hip_ratio']<.60)
        if desired and o['view']!=desired and not side_continuity:return self._pause(o,t,'FRONT_VIEW_REQUIRED' if desired=='front' else 'SIDE_VIEW_REQUIRED')
        if self.view_since is None:self.view_since=t
        if desired and t-self.view_since<.35 and self.active!=self.exercise:return self._pause(o,t,'VIEW_STABILIZING')
        if self.exercise=='overhead_press':
            # Lock one visible arm through a repetition; switching would jump the baseline.
            arm=lambda side:[SIDES[side][k] for k in ('shoulder','elbow','wrist','hip')]
            best=max(SIDES,key=lambda side:(required(o,arm(side)) is None,min(o['a'][arm(side),3])))
            o['press_side']=self.press_side if self.active==self.exercise and self.press_side else best
            o['side']=o['press_side']
            zscale=o['scale']/width
            face_forward=o['a'][0,2]<np.mean(o['a'][[7,8],2])-.03*zscale
            depth_flat=abs(o['a'][11,2]-o['a'][12,2])<.35*zscale
            o['press_full']=(o['view']=='front' and face_forward and depth_flat and
                             required(o,[11,12,13,14,15,16,23,24]) is None)
        if self.exercise=='squat':
            leg=lambda side:[SIDES[side][k] for k in ('shoulder','hip','knee','ankle')]
            o['side']=(self.squat.side if self.squat and self.active=='squat' and self.squat.side else
                       max(SIDES,key=lambda side:(required(o,leg(side)) is None,min(o['a'][leg(side),3]))))
        elif self.exercise=='plank':
            if self.active=='plank' and self.plank_side:
                o['side']=self.plank_side
            else:
                def quality(side):
                    ix=SIDES[side];a=o['a']
                    body=[ix[k] for k in ('shoulder','hip','ankle')]
                    usable=required(o,body) is None and any(required(o,[ix[k]]) is None for k in ('elbow','wrist'))
                    return (usable, sum(required(o,[ix[k]]) is None for k in ('knee','elbow','wrist')),
                            min(min(a[body,3]),max(a[ix['elbow'],3],a[ix['wrist'],3])))
                o['side']=max(SIDES,key=quality)
        vals,err=measurements(o,self.exercise)
        if err:return self._pause(o,t,err)
        if self.exercise=='squat':
            gates=self.config['squat_guard']
            if vals.get('ankle_height_gap',0)>gates['ankle_height_gap'] or vals.get('knee_asymmetry',0)>gates['knee_asymmetry']:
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
                if self.neutral and self.squat.side:
                    _,na,nw,nh=self.neutral[-1]
                    ix=SIDES[self.squat.side]
                    if min(na[[ix['hip'],ix['ankle']],3])>=.55:
                        self.squat_anchor=(na[[ix['hip'],ix['ankle']],:2]*[nw,nh])
            self.neutral.clear()
        if self.exercise=='squat':
            if self.squat.side:o['side']=self.squat.side
            p=o['p'];ix=SIDES[o['side']];ids=[ix['hip'],ix['ankle']]
            err=required(o,[ix[k] for k in ('shoulder','hip','knee','ankle')])
            if err:return self._pause(o,t,err)
            if self.squat_anchor is not None:
                if np.linalg.norm(p[ix['ankle']]-self.squat_anchor[1])/o['scale']>.3:
                    return self._pause(o,t,'SQUAT_PATTERN_MISMATCH')
            r=self.squat.update(a,width,height,t)
            if r['armed'] and r['phase']=='idle' and self.squat_anchor is None:
                ix=SIDES[r['side']];self.squat_anchor=p[[ix['hip'],ix['ankle']]].copy()
            if r.get('event')=='REP_STARTED' and self.squat_anchor is not None:
                if (p[ix['hip'],1]-self.squat_anchor[0,1])/o['scale']<.03:
                    return self._pause(o,t,'SQUAT_PATTERN_MISMATCH')
            if r['report']:
                counted=r['report'].get('counted',True)
                if counted:self.counts['squat']+=1
                r['report'].update(rep=self.counts['squat'] if counted else self.counts['squat']+1,completed_rep=self.counts['squat'],feedback_scope='single_side')
            r['rep']=self.counts['squat'] if r['report'] and r['report'].get('counted',True) else self.counts['squat']+1
            r.update(view=o['view'],counts=dict(self.counts),completed_reps=self.counts['squat'],feedback_scope='single_side')
            for issue in r['issues']:issue['exercise']='squat'
            self.reference=self.squat.reference;self.spec=self.squat.spec
            return r
        self.reference=None
        self.spec={'phase':{'feature':'body_line_angle' if self.exercise=='plank' else 'elbow_angle'}}
        r=self._plank(o,vals,t) if self.exercise=='plank' else self._press(o,vals,t)
        r['values']=vals
        return r

    def _plank(self,o,v,t):
        c=self.config['plank'];self.phase='hold';self.plank_side=o['side']
        if self.start_t is None:self.start_t=t;self.plank_report_t=t
        self.hold_sec=t-self.start_t
        r=self._base(o,t);r['hold_sec']=round(self.hold_sec,1)
        # Tolerances are provisional project defaults, not medical
        # thresholds. Report the sustained deviation, not a generic error.
        rules=[
            ('PLANK_HIP_SAG','hip_line_offset',c['hip_sag'],'max','hip','골반을 조금 올려 어깨와 발목을 잇는 선에 맞춰 주세요.','ratio'),
            ('PLANK_HIP_HIGH','hip_line_offset',-c['hip_high'],'min','hip','엉덩이를 조금 내려 어깨와 발목을 잇는 선에 맞춰 주세요.','ratio'),
            ('PLANK_KNEE_BEND','knee_angle',c['knee_min'],'min','knee','굽힌 무릎을 펴 주세요.','deg'),
            ('PLANK_HORIZONTAL','body_horizontal_angle',c['horizontal_max'],'max','hip','몸 전체가 기울어져 있습니다. 수평에 가깝게 맞춰 주세요.','deg'),
            ('PLANK_SUPPORT','upper_arm_error',c['upper_arm_error_max'],'max','elbow','팔꿈치를 어깨 바로 아래에 놓아 주세요.','deg'),
            ('PLANK_ELBOW_BEND','elbow_error',c['elbow_error_max'],'max','elbow','팔꿈치를 약 90도로 굽혀 전완으로 지지해 주세요.','deg'),
            ('PLANK_HEAD_ALIGNMENT','head_line_offset',c['head_offset_max'],'max','head','목 뒤를 길게 하고 머리를 등과 나란히 맞춰 주세요.','ratio')]
        # Suppress redundant body-bend alerts when the more specific
        # high/sag direction is already known.
        if -c['hip_high']<=v['hip_line_offset']<=c['hip_sag']:
            rules.append(('PLANK_BODY_BEND','body_line_angle',c['body_line_min'],'min','hip','골반을 어깨와 발목을 잇는 선에 맞춰 주세요.','deg'))
        else:
            self.since.pop('PLANK_BODY_BEND',None)
        if v.get('head_heel_angle',0)>v['body_horizontal_angle']:
            rules=[(code,'head_heel_angle' if code=='PLANK_HORIZONTAL' else f,lim,op,j,msg,unit) for code,f,lim,op,j,msg,unit in rules]
        active=[];missing=[]
        current_cues=[]
        for code,f,lim,op,j,msg,unit in rules:
            if f not in v:
                self.since.pop(code,None);missing.append(f);continue
            breach=(v[f]>lim if op=='max' else v[f]<lim)
            side=o['knee_side'] if j=='knee' else o['side']
            issue=self._check(code,f,v[f],lim,op,j,msg,t,side,unit=unit,dwell=c['dwell_sec'])
            if breach and t-self.since[code]>=c['dwell_sec']:
                active.append(code)
                current_cues.append(dict(code=code, message=msg, joint=j, side=side,
                                         evidence=dict(measured=v[f])))
            if issue:
                r['issues'].append(issue)
                self.plank_alert_count+=1
        r['plank_current_cues']=current_cues
        ix=SIDES[o['side']]
        r['guide_line']=[ix['shoulder'],ix['ankle']]
        r['horizontal_guide']=[(7 if o['side']=='left' else 8),(29 if o['side']=='left' else 30)] if 'head_heel_angle' in v else r['guide_line']
        if 'upper_arm_error' in v:r['guide_pairs']=[[ix['shoulder'],ix['elbow']]]
        if 'head_heel_angle' not in v:missing.append('head_heel_angle')
        r['feedback_scope']='single_side' if not missing else 'partial'
        r['plank_form_status']='correction_needed' if active else 'partial' if missing else 'no_detected_issue'
        r['plank_active_issues']=active
        r['plank_unobserved_features']=missing
        if active:r['phase_label']='유지 · 자세 교정 필요'
        elif missing:r['phase_label']='유지 · 부분 평가'
        # Periodic reports allow export of holds without inventing repetition counts.
        if t-self.plank_report_t>=5.:
            self.plank_report_t=t
            r['report']=dict(exercise='plank',kind='hold',rep=0,duration_sec=round(self.hold_sec,2),
                issues=list(self.session_issues),dtw=dict(valid=False,reason='NOT_APPLICABLE_HOLD'),
                feedback_scope=r['feedback_scope'],form_status=r['plank_form_status'],
                current_cues=current_cues,session_alert_count=self.plank_alert_count,
                unobserved_features=missing,
                threshold_source=self.config['source'])
        return r

    def _press(self,o,v,t):
        c=self.config['overhead_press'];rise=v['wrist_rise'];angle=v['elbow_angle']
        if self.press_side is None:self.press_side=o['press_side']
        # The tracked arm stays fixed during a cycle. Bilateral quality is
        # evaluated only on frames where both arms and frontal geometry pass.
        limited=not o['press_full']
        single=limited and o['view'] in ('side','front')
        if limited:
            for code in ('PRESS_ASYMMETRY','PRESS_ELBOW_ASYMMETRY','PRESS_LATERAL'):
                self.since.pop(code,None)
        ready=45<=angle<=140 and .10<rise<.85
        if self.phase=='idle':
            if ready:
                self.press_ready_samples.append((rise,angle))
                if np.ptp([x[0] for x in self.press_ready_samples])>.16 or np.ptp([x[1] for x in self.press_ready_samples])>25:
                    self.press_ready_samples.clear();self.press_ready_samples.append((rise,angle));self.since['ready']=t
                self.since.setdefault('ready',t)
                if t-self.since['ready']>=.16:
                    self.phase='press_ready'
                    self.press_base,self.press_base_angle=np.median(self.press_ready_samples,axis=0)
            else:
                self.since.pop('ready',None);self.press_ready_samples.clear()
            if self.phase=='idle':return self._base(o,t,'PRESS_READY_REQUIRED')
        event=None;report=None;issues=[]
        if self.phase in ('press_ready','complete'):
            # Adapt the ready position between repetitions, never during one.
            if ready and rise<=self.press_base and angle<=self.press_base_angle+10:
                self.press_base=.9*self.press_base+.1*rise
                self.press_base_angle=.9*self.press_base_angle+.1*angle
            if rise>self.press_base+.13 and angle>=90 and (angle>self.press_base_angle+15 or rise>self.press_base+.25):
                self.press_limited=limited;self.press_single=single
                self.phase='press_up';self.start_t=t;self.press_peak=rise
                self.press_peak_angle=angle;self.press_peak_frame=(t,self.frame)
                self.press_peak_full=not limited;self.press_top_angle=v.get('bilateral_top_angle',angle);self.press_peak_side=single
                self.session_issues=[];self.last_issue={};self.since={}
                self.return_since=self.turn_since=None;event='REP_STARTED'
        if self.phase in ('press_up','press_down'):
            self.press_limited=self.press_limited or limited
            self.press_single=self.press_single and single
            if t-self.start_t>15:return self._pause(o,t,'MOTION_TIMEOUT')
            if self.phase=='press_down' and rise>self.press_peak+.12 and angle>self.press_peak_angle+10:
                self.phase='press_up';self.turn_since=self.return_since=None
            if rise>=self.press_peak:
                self.press_peak=rise;self.press_peak_angle=angle;self.press_peak_frame=(t,self.frame)
                self.press_peak_full=not limited;self.press_top_angle=v.get('bilateral_top_angle',angle)
                self.press_peak_side=single
            # A completed press needs both height excursion and elbow motion
            # (or a larger height excursion), not a fixed absolute peak.
            excursion=self.press_peak-self.press_base
            lifted=excursion>=.28 and self.press_peak_angle>=105 and (self.press_peak_angle-self.press_base_angle>=20 or excursion>=.38)
            if self.phase=='press_up':
                turned=lifted and (rise<self.press_peak-.075 or
                                    (rise<self.press_peak-.035 and angle<self.press_peak_angle-15))
                if turned:
                    if self.turn_since is None:self.turn_since=t
                    if t-self.turn_since>=.09:
                        self.phase='press_down';event='PEAK_CONFIRMED'
                        if self.press_peak_full or getattr(self,'press_peak_side',False):
                            message=('팔을 올렸을 때 양쪽 팔꿈치를 조금 더 펴 주세요.' if self.press_peak_full else
                                     f'팔을 올렸을 때 {"왼쪽" if self.press_side == "left" else "오른쪽"} 팔꿈치를 조금 더 펴 주세요.')
                            issue=self._check('PRESS_PARTIAL','elbow_angle',self.press_top_angle,c['top_elbow_min'],
                                'min','elbow',message,t,'both' if self.press_peak_full else self.press_side,'deg',0.)
                            if issue:
                                issue['phase']='press_top'
                                issue['timestamp']=round(self.press_peak_frame[0],3);issue['frame']=self.press_peak_frame[1]
                                issues.append(issue)
                else:self.turn_since=None
            if v.get('both_wrist_rise',-1)>.18 and 'wrist_width_ratio' in v:
                narrow_wr=v['wrist_width_ratio']<c['wrist_width_min']
                narrow_el=v['elbow_width_ratio']<c['elbow_width_min'] and angle<145
                if narrow_wr or narrow_el:
                    f='wrist_width_ratio' if narrow_wr else 'elbow_width_ratio'
                    lim=c['wrist_width_min'] if narrow_wr else c['elbow_width_min']
                    issue=self._check('PRESS_NARROW_GRIP',f,v[f],lim,'min','wrist' if narrow_wr else 'elbow',
                        '양손을 어깨너비만큼 벌려 주세요.' if narrow_wr else '양쪽 팔꿈치를 어깨너비만큼 벌려 주세요.',
                        t,'both','shoulder_ratio',.15)
                    if issue:issues.append(issue)
                else:self.since.pop('PRESS_NARROW_GRIP',None)
            else:self.since.pop('PRESS_NARROW_GRIP',None)
            for code,f,lim,j,msg in [
                ('PRESS_ASYMMETRY','wrist_height_gap',c['wrist_height_gap'],'wrist','양쪽 손목의 높이를 비슷하게 맞춰 주세요.'),
                ('PRESS_ELBOW_ASYMMETRY','elbow_asymmetry',c['elbow_asymmetry'],'elbow','양쪽 팔꿈치를 같은 각도로 맞춰 주세요.'),
                ('PRESS_LATERAL','trunk_lateral',c['trunk_lateral'],'hip','몸통이 옆으로 기울었습니다. 골반 위에 어깨를 맞춰 주세요.')]:
                issue=None if limited else self._check(code,f,v[f],lim,'max',j,msg,t,'both','deg' if f=='elbow_asymmetry' else 'ratio')
                if issue:issues.append(issue)
            if self.phase=='press_down' and (rise<=self.press_base+max(.16,min(.30,excursion*.28)) and
                    (angle<=self.press_base_angle+25 or rise<=self.press_base+.10)):
                if self.return_since is None:self.return_since=t
                if t-self.return_since>=.12:
                    if t-self.start_t<.65:return self._pause(o,t,'MOTION_TOO_FAST')
                    self.counts['overhead_press']+=1;self.phase='complete';event='REP_COMPLETED'
                    report=dict(exercise='overhead_press',rep=self.counts['overhead_press'],counted=True,form_status='correction_needed' if self.session_issues else 'not_fully_evaluated' if self.press_limited else 'no_detected_issue',
                        duration_sec=round(t-self.start_t,2),issues=list(self.session_issues),
                        dtw=dict(valid=False,reason='NO_REAL_REFERENCE'),threshold_source=self.config['source'],
                        feedback_scope=('full' if not self.press_limited else 'single_side' if self.press_single else 'partial' if self.session_issues or self.press_peak_full else 'motion_only'),tracked_side=self.press_side)
                    self.press_base=.7*self.press_base+.3*rise
                    self.press_base_angle=.7*self.press_base_angle+.3*angle
            else:self.return_since=None
        r=self._base(o,t);r.update(issues=issues,event=event,report=report,
            progress=float(np.clip((rise-self.press_base)/1.,0,1)))
        r['feedback_scope']=('single_side' if single else 'motion_only') if limited else 'full'
        ix=SIDES[self.press_side]
        r['guide_pairs']=[[ix['shoulder'],ix['wrist']]] if limited else [[11,15],[12,16]]
        return r
