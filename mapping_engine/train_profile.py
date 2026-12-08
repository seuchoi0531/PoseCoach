"""Calibrate a profile from vetted correct-repetition 33x4 landmark recordings.

This learns *reference curves and rule baselines*, not ST-GCN weights.
Never automatically trust unreviewed user videos as ground truth.
"""
import argparse
import copy
import json
import sys
from pathlib import Path
import numpy as np
from .engine import MappingEngine
from .specs import ROOT, load_spec


def _resample(seq,length,keys):
    a=np.array([[x[k] if x.get(k) is not None else np.nan for k in keys] for x in seq])
    if not np.isfinite(a).all():
        raise ValueError("Selected reference has missing feature values")
    xs=np.linspace(0,1,len(seq)); yy=np.linspace(0,1,length)
    return np.stack([np.interp(yy,xs,a[:,j]) for j in range(len(keys))],axis=1)


def calibrate(exercise,paths,margin_degrees=8.,min_reps=3,approved=False,output=None):
    spec=copy.deepcopy(load_spec(exercise))
    reps=[];turns=[]
    for path in paths:
        d=np.load(path,allow_pickle=False)
        frames=np.asarray(d["landmarks"],dtype=np.float32)
        if frames.ndim!=3 or frames.shape[1:]!=(33,4):
            raise ValueError(f"{path}: must have landmarks (T,33,4)")
        fps=float(d["fps"]) if "fps" in d.files else 30.
        w=int(d["width"]) if "width" in d.files else 1280
        h=int(d["height"]) if "height" in d.files else 720
        if not np.isfinite(fps) or fps<=0 or w<=0 or h<=0:
            raise ValueError('Invalid FPS / image size in reference file')
        times=np.asarray(d['timestamps'],dtype=float) if 'timestamps' in d.files else np.arange(len(frames))/fps
        if times.shape!=(len(frames),) or not np.isfinite(times).all() or np.any(np.diff(times)<=0):
            raise ValueError('Invalid reference timestamps')
        engine=MappingEngine(exercise)
        for i,landmark in enumerate(frames):
            r=engine.update(landmark,w,h,times[i])
            if r["report"] and r["report"]["valid_ratio"]>=.9 and len(engine.rep_samples)>=12:
                reps.append([x["values"] for x in engine.rep_samples])
                turns.append(engine.peak_record["values"])
    if len(reps)<min_reps:
        raise ValueError(f"Only {len(reps)} usable reps; need at least {min_reps} reviewed repetitions")
    if not approved:
        raise ValueError("Only use reviewed CORRECT repetitions. Re-run with --approved after verifying source videos.")
    # Robust reference: median synchronized trajectories, preserving measured units.
    keys=[x["name"] for x in spec["dtw_features"]]
    aligned=[]
    for rep in reps:
        peak=int(np.argmin([x['knee_angle'] for x in rep]))
        if peak<2 or peak>len(rep)-3:continue
        aligned.append(np.concatenate([_resample(rep[:peak+1],30,keys),_resample(rep[peak:],31,keys)[1:]]))
    if len(aligned)<min_reps:raise ValueError('Not enough complete descent/ascent reference repetitions')
    stack=np.stack(aligned)
    median=np.median(stack,axis=0)
    reference={"exercise":spec["id"],"origin":"approved_real_landmarks_local_calibration",
               "camera":spec.get("camera","side"),"calibration_reps":len(reps),
               "note":"User-reviewed correct reference, not a clinically validated target.",
               "frames":[{k:round(float(row[j]),5) for j,k in enumerate(keys)} for row in median]}
    # Rule thresholds: use distribution of accepted correct reps + tolerances.
    for rule in spec["rules"]:
        rule["threshold_source"]="USER_CALIBRATED_NOT_CLINICALLY_VALIDATED"
        key=rule["feature"]
        if rule["when"]=="peak":
            baseline=np.array([p[key] for p in turns if p.get(key) is not None],dtype=float)
        else:
            baseline=np.array([np.percentile([x[key] for x in rep if x.get(key) is not None],95)
                               for rep in reps if any(x.get(key) is not None for x in rep)],dtype=float)
        if not len(baseline):continue
        if rule["operator"]=="max":
            rule["value"]=round(float(np.percentile(baseline,90)+margin_degrees),2)
        else:
            rule["value"]=round(float(np.percentile(baseline,10)-margin_degrees),2)
    # Learn the phase feature endpoints from the approved repetitions too.
    phase_key=spec["phase"]["feature"]
    start_values=[float(np.median([x[phase_key] for x in rep[-4:]])) for rep in reps]
    peak_values=[float(x[phase_key]) for x in turns]
    spec["phase"]["start_value"]=round(float(np.median(start_values)),2)
    spec["phase"]["peak_value"]=round(float(np.median(peak_values)),2)
    if abs(spec["phase"]["start_value"]-spec["phase"]["peak_value"])<15:
        raise ValueError("Approved repetitions did not span enough phase motion to calibrate")
    spec["threshold_source"]="USER_CALIBRATED_NOT_CLINICALLY_VALIDATED"
    base=Path(output) if output else (ROOT/"calibrated"/str(exercise))
    base.mkdir(parents=True,exist_ok=True)
    reference_file=base/(exercise+"_reference.json")
    reference_file.write_text(json.dumps(reference,ensure_ascii=False,indent=2),encoding="utf8")
    # Engine looks in mapping_engine/references, so copy reference there only when installed.
    spec["reference"]=reference_file.name
    profile_file=base/(exercise+"_profile.json")
    profile_file.write_text(json.dumps(spec,ensure_ascii=False,indent=2),encoding="utf8")
    print(f"Approved reps: {len(reps)}\nCalibrated profile: {profile_file}\nReference: {reference_file}")
    print("To activate: copy profile into mapping_engine/configs/<exercise>.json and reference into mapping_engine/references/")
    return profile_file,reference_file


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--exercise",required=True)
    p.add_argument("--inputs",nargs="+",required=True)
    p.add_argument("--approved",action="store_true",help="You have manually reviewed each input as a correct repetition")
    p.add_argument("--min-reps",type=int,default=3)
    p.add_argument("--margin",type=float,default=8.0)
    p.add_argument("--output")
    a=p.parse_args()
    calibrate(a.exercise,a.inputs,a.margin,a.min_reps,a.approved,a.output)
if __name__=="__main__":main()
