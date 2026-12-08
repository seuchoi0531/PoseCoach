"""Raw-image geometric features, separated from classification preprocessing.

MediaPipe output: 33 x (x, y, z, visibility), with normalized image x/y.
2D angles are computed on pixels (width and height separately), not skewed
0..1 coordinates. Classifier's historical preprocess is NOT changed.
"""
import math
import numpy as np

# MediapPipe indices
SIDES = {"left": {"shoulder": 11, "elbow": 13, "wrist": 15, "hip": 23, "knee": 25, "ankle": 27},
         "right": {"shoulder": 12, "elbow": 14, "wrist": 16, "hip": 24, "knee": 26, "ankle": 28}}


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    n = np.linalg.norm(v1) * np.linalg.norm(v2)
    if n < 1e-8:
        return None
    return float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / n, -1.0, 1.0))))


def extract_features(landmarks, image_width=1280, image_height=720, threshold=0.55, side=None):
    """Returns {valid,reason,side,values,landmarks}. No last-frame replay."""
    a = np.asarray(landmarks, dtype=float)
    if a.shape != (33, 4) or not np.isfinite(a).all():
        return {"valid": False, "reason": "LANDMARK_INVALID", "side": side, "values": {}, "landmarks": None}
    if image_width <= 0 or image_height <= 0:
        raise ValueError("image dimensions must be > 0")
    candidates = [side] if side in SIDES else ["left", "right"]
    def side_quality(s):
        ix = SIDES[s]
        return min(float(a[ix[j], 3]) for j in ("shoulder", "hip", "knee", "ankle"))
    def side_in_frame(s):
        ix=SIDES[s]
        coords=a[[ix[j] for j in ('shoulder','hip','knee','ankle')],:2]
        return bool(np.all((coords>=.01)&(coords<=.99)))
    chosen = max(candidates, key=lambda s:(side_in_frame(s) and side_quality(s)>=threshold,side_quality(s)))
    ix = SIDES[chosen]
    required = ("shoulder", "hip", "knee", "ankle")
    if side_quality(chosen) < threshold:
        return {"valid": False, "reason": "JOINT_OCCLUDED", "side": chosen, "values": {}, "landmarks": a.tolist()}
    required_ids=[ix[j] for j in required]
    if np.any(a[required_ids,:2]<0.01) or np.any(a[required_ids,:2]>0.99):
        return {"valid":False,"reason":"OUT_OF_FRAME","side":chosen,"values":{},"landmarks":a.tolist()}
    # Conservative rejection of obvious front views; not a full camera-angle estimator.
    torso_scale=np.linalg.norm((a[ix['shoulder'],:2]-a[ix['hip'],:2])*[image_width,image_height])
    shoulder_width=np.linalg.norm((a[11,:2]-a[12,:2])*[image_width,image_height])
    hip_width=np.linalg.norm((a[23,:2]-a[24,:2])*[image_width,image_height])
    if torso_scale<image_height*.07:
        return {"valid":False,"reason":"TOO_SMALL","side":chosen,"values":{},"landmarks":a.tolist()}
    if min(a[[11,12,23,24],3])>=threshold and shoulder_width/torso_scale>.8 and hip_width/torso_scale>.5:
        return {"valid":False,"reason":"SIDE_VIEW_REQUIRED","side":chosen,"values":{},"landmarks":a.tolist()}
    p = a[:, :2] * np.array([image_width, image_height], dtype=float)
    values = {
        "knee_angle": _angle(p[ix["hip"]], p[ix["knee"]], p[ix["ankle"]]),
        "hip_angle": _angle(p[ix["shoulder"]], p[ix["hip"]], p[ix["knee"]]),
        "trunk_lean": _angle(p[ix["shoulder"]], p[ix["hip"]], p[ix["hip"]] + np.array([0.0, -1.0])),
    }
    # Height relative to torso length; raw hip-ankle separation survives hip-centered normalization.
    torso = np.linalg.norm(p[ix["shoulder"]] - p[ix["hip"]])
    values["hip_ankle_height"] = float((p[ix["ankle"], 1] - p[ix["hip"], 1]) / torso) if torso > 1e-6 else None
    if min(float(a[ix[j], 3]) for j in ("shoulder", "elbow", "wrist")) >= threshold:
        values["elbow_angle"] = _angle(p[ix["shoulder"]], p[ix["elbow"]], p[ix["wrist"]])
        values["shoulder_angle"] = _angle(p[ix["hip"]], p[ix["shoulder"]], p[ix["elbow"]])
    else:
        values["elbow_angle"] = None
        values["shoulder_angle"] = None
    if min(float(a[ix[j], 3]) for j in ("shoulder", "hip", "ankle")) >= threshold:
        values["body_line_angle"] = _angle(p[ix["shoulder"]], p[ix["hip"]], p[ix["ankle"]])
    else:
        values["body_line_angle"] = None
    if values["knee_angle"] is None or values["trunk_lean"] is None:
        return {"valid": False, "reason": "DEGENERATE_GEOMETRY", "side": chosen, "values": values, "landmarks": a.tolist()}
    return {"valid": True, "reason": None, "side": chosen, "values": values, "landmarks": a.tolist()}
