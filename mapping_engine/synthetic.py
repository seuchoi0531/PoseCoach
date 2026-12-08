"""Deterministic pose fixtures. NOT actual collected human motion or validation data."""
import numpy as np


def _point(a, i, xy, confidence=.99):
    a[i,0], a[i,1], a[i,2], a[i,3] = xy[0],xy[1],0.,confidence


def _mix(a,b,p):
    return (a[0]+(b[0]-a[0])*p,a[1]+(b[1]-a[1])*p)


def make_landmarks(exercise="squat", depth=1.0, lean=0., jitter=0., seed=3, progress=0.):
    """Create 33 MediaPipe-shaped coords. progress=0 standing, 1 deep/extended."""
    p=float(np.clip(progress*depth,0,1.0))
    a=np.zeros((33,4),dtype=float)
    a[:,3]=0.35
    for side, offset in ((0,0.),(1,.02)):
        shoulder=11+side; elbow=13+side; wrist=15+side
        hip=23+side; knee=25+side; ankle=27+side
        if exercise=="squat":
            ankle_xy=(.55+offset,.90)
            knee_xy=_mix((.55+offset,.70),(.60+offset,.72),p)
            hip_xy=_mix((.55+offset,.50),(.46+offset,.64),p)
            shoulder_xy=_mix((.55+offset,.30),(.52+offset,.38),p)
            shoulder_xy=(shoulder_xy[0]+lean*p,shoulder_xy[1])
            elbow_xy=(shoulder_xy[0]+.04,shoulder_xy[1]+.10)
            wrist_xy=(elbow_xy[0]+.04,elbow_xy[1]+.06)
        elif exercise=="overhead_press":
            ankle_xy=(.54+offset,.90)
            knee_xy=(.54+offset,.71)
            hip_xy=(.53+offset,.51)
            shoulder_xy=(.53+offset+lean*p,.30)
            elbow_xy=_mix((.61+offset,.34),(.55+offset,.16),p)
            # Prescribe the actual 2D joint angle in pixel coordinates.
            shoulder_to_elbow=np.array([(shoulder_xy[0]-elbow_xy[0])*960,
                                       (shoulder_xy[1]-elbow_xy[1])*540])
            shoulder_to_elbow /= np.linalg.norm(shoulder_to_elbow)
            theta=np.deg2rad(-(81+88*p))
            cs, sn=np.cos(theta),np.sin(theta)
            wrist_vec=np.array([cs*shoulder_to_elbow[0]-sn*shoulder_to_elbow[1],
                                sn*shoulder_to_elbow[0]+cs*shoulder_to_elbow[1]])*83
            wrist_xy=(elbow_xy[0]+wrist_vec[0]/960,elbow_xy[1]+wrist_vec[1]/540)
        else:
            raise ValueError(f"Unsupported fixture {exercise}")
        for idx,xy in ((shoulder,shoulder_xy),(elbow,elbow_xy),(wrist,wrist_xy),
                       (hip,hip_xy),(knee,knee_xy),(ankle,ankle_xy)):
            _point(a,idx,xy)
    _point(a,0,(.55,.21-.03*p))
    _point(a,7,(.54,.21-.03*p));_point(a,8,(.56,.21-.03*p))
    if jitter:
        rng=np.random.default_rng(int(seed))
        a[:,0:2]+=rng.normal(0,jitter,(33,2))
    return a


def make_scenario(exercise="squat", case="correct", fps=30):
    """Yield (timestamp, 33x4 frame), including a pre/post stance."""
    allowed={"correct","shallow","lean","occluded","fast","slow","noisy"} if exercise=="squat" else {"correct","partial","lean","occluded","fast","slow"}
    if case not in allowed:
        raise ValueError(f"Unknown {exercise} case {case}; allowed: {sorted(allowed)}")
    duration={"fast":34,"slow":120}.get(case,75)
    n=18+duration+18
    for i in range(n):
        u=(i-18)/duration
        p=float(max(0,np.sin(np.pi*np.clip(u,0,1))))
        depth=.50 if case=="shallow" else .52 if case=="partial" else 1.
        lean=(.22 if exercise=="squat" else .08) if case=="lean" else 0.
        jitter=.012 if case=="noisy" and i%13==0 else 0.
        a=make_landmarks(exercise,depth=depth,lean=lean,progress=p,jitter=jitter,seed=i)
        if case=="occluded" and abs(u-.50)<.17:
            for j in (23,24,25,26,27,28): a[j,3]=.12
        yield i/fps,a


def run_scenario(exercise,case,include_landmarks=True):
    from .engine import MappingEngine
    eng=MappingEngine(exercise)
    frames=[]
    for t,landmarks in make_scenario(exercise,case):
        result=eng.update(landmarks,width=960,height=540,timestamp=t)
        if not include_landmarks:
            result.pop("landmarks",None)
        frames.append(result)
    return {"exercise":exercise,"case":case,"fps":30,"frames":frames,
            "reports":[f["report"] for f in frames if f["report"] is not None],
            "metadata":{"synthetic":True,"purpose":"mechanical and UI verification only",
                        "warning":"실제 촬영 영상으로 정확도 검증하지 않은 실험용 시나리오"}}
