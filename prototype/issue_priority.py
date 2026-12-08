"""Prioritize identification/major form errors over secondary depth errors."""
PRIORITY={'SQUAT_HINGE':100,'SQUAT_TRUNK_LEAN':80,'PRESS_NARROW_GRIP':70,'SQUAT_SHALLOW':20,
          'PLANK_HIP_SAG':80,'PLANK_HIP_HIGH':80,'PLANK_BODY_BEND':75,
          'PLANK_KNEE_BEND':70,'PLANK_SUPPORT':65,'PLANK_ELBOW_BEND':55,'PLANK_HORIZONTAL':60,'PLANK_HEAD_ALIGNMENT':50}

def issue_priority(issue):
    # This cutoff orders simultaneous cues. The detection threshold is separate.
    if issue.get('code')=='PLANK_KNEE_BEND' and issue.get('evidence',{}).get('measured',180)<135:
        return 90
    return PRIORITY.get(issue.get('code'),40)

def primary_issue(issues):
    return max(issues,key=issue_priority)
