"""Generate speech from observed events, never from a model confidence score."""
from .issue_priority import primary_issue,issue_priority

NAMES={'squat':'스쿼트','overhead_press':'오버헤드 프레스','plank':'플랭크'}
GUIDANCE={
    'SIDE_VIEW_REQUIRED':'카메라에 몸의 옆면을 보여 주세요.',
    'PRESS_READY_REQUIRED':'손을 어깨 근처에 두고 시작 자세를 만들어 주세요.',
    'STAND_TO_START':'먼저 똑바로 선 자세를 유지해 주세요.',
    'OUT_OF_FRAME':'필요한 관절이 화면 안에 들어오도록 위치를 조정해 주세요.',
    'JOINT_OCCLUDED':'가려진 관절이 카메라에 보이도록 위치를 조정해 주세요.',
    'SQUAT_PATTERN_MISMATCH':'두 발을 바닥에 두고 스쿼트 시작 자세를 확인해 주세요.',
}

class FeedbackAnnouncements:
    def __init__(self):
        self.exercise=None;self.started_exercise=None;self.reason=None;self.reason_since=None
        self.plank_cue=None;self.plank_cue_t=-1e9
        self.last_guidance=-1e9;self.last_scope=-1e9
        self.last_primary_priority=0;self.last_primary_t=-1e9

    def update(self,state,t):
        exercise=state.get('exercise');changed=exercise!=self.exercise
        self.exercise=exercise
        if changed:
            self.started_exercise=None;self.last_primary_priority=0;self.last_primary_t=-1e9
        name=NAMES.get(exercise)
        reports=list(state.get('recovered_reports',[]))
        if state.get('report'):reports.append(state['report'])
        rejected=[r for r in reports if not r.get('counted',True)]
        if rejected:
            issues = rejected[-1].get('issues', [])
            return (primary_issue(issues)['message'] if issues else '상체를 조금 세우고 엉덩이를 낮춰 주세요.'), 'correction'
        reps=[r for r in reports if r.get('kind')!='hold' and r.get('rep',0)>0]
        issues=state.get('issues',[])
        # One concise utterance per frame; a simultaneous correction is not
        # overwritten by a count, and an incomplete evaluation is not praise.
        if reps:
            r=reps[-1];prefix=f"{r['rep']}회"
            if issues:return prefix+'. '+primary_issue(issues)['message'],'correction'
            if r.get('recovered_from_buffer') and r.get('issues'):
                return prefix+'. '+primary_issue(r['issues'])['message'],'correction'
            return prefix,'rep'
        if exercise=='plank' and 'plank_current_cues' in state:
            cues=state['plank_current_cues']
            cue=primary_issue(cues) if cues else None
            if cue and (cue['code']!=self.plank_cue or t-self.plank_cue_t>=5):
                self.plank_cue=cue['code'];self.plank_cue_t=t
                return cue['message'],'correction'
            if not cue:self.plank_cue=None
            issues=[]
        else:
            self.plank_cue=None
        if issues:
            i=primary_issue(issues)
            priority=issue_priority(i)
            if t-self.last_primary_t<3 and priority<self.last_primary_priority:return None
            self.last_primary_priority=priority;self.last_primary_t=t
            return i['message'],'correction'
        if name and self.started_exercise!=exercise and state.get('valid') and state.get('armed'):
            self.started_exercise=exercise
            return name+' 시작','start'
        reason=state.get('reason')
        if reason!=self.reason or changed:
            self.reason=reason;self.reason_since=t
        if name and reason in GUIDANCE and self.reason_since is not None and t-self.reason_since>=1.2 and t-self.last_guidance>=8:
            self.last_guidance=t
            return GUIDANCE[reason],'guidance'
        if exercise=='overhead_press' and state.get('valid') and state.get('feedback_scope')=='motion_only':
            if t-self.last_scope>=15:
                self.last_scope=t
                return '팔이 보이도록 정면이나 옆으로 돌아 주세요.','guidance'
        return None
