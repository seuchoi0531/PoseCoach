"""Inspect original training NPZ without mistaking normalized tensors for video.

This report does not silently change label mappings or feedback thresholds.
Pickled metadata is not executed. The original dataset/classes.txt can accompany
NPZ files whose label_names/video_ids use object dtype.
"""
import argparse
import json
from pathlib import Path
import numpy as np


def inspect_dataset(path):
    path=Path(path)
    with np.load(path,allow_pickle=False) as d:
        report={'file':path.name,'keys':list(d.files),'assumption':'User considers training examples correct',
                'applied_to_feedback':False}
        for key in ('labels','label_names','video_ids','fps','width','height'):
            if key not in d:continue
            try:
                a=d[key]
                if key=='labels':
                    if a.ndim!=1 or not np.issubdtype(a.dtype,np.integer):raise ValueError('labels must be a 1D integer array')
                    ids,n=np.unique(a,return_counts=True)
                    report['label_counts']={str(int(i)):int(c) for i,c in zip(ids,n)}
                elif key=='video_ids':report['videos']=len(np.unique(a))
                else:report[key]=a.tolist()
            except ValueError as exc:
                if 'Object arrays cannot be loaded' not in str(exc):raise
                report[key]='Object metadata: attach the original dataset/classes.txt to resolve labels safely.'
        key=next((k for k in ('joints','joint_windows') if k in d),None)
        if key:
            a=d[key];report['format']='normalized_training_windows';report['shape']=list(a.shape)
            if a.ndim!=5 or a.shape[1]!=3 or a.shape[3:]!=(33,1):raise ValueError('Expected joints shape (N,3,T,33,1)')
            if not len(a) or not np.isfinite(a).all():raise ValueError('Training joints are empty or contain NaN/Inf')
            if 'labels' in d and len(d['labels'])!=len(a):raise ValueError('labels length mismatch')
            report['usable_for']=['class-index verification with label_names/classes.txt',
                'class/phase-specific joint and motion distributions after view separation',
                'embedding-based normal-motion reference with held-out videos']
            report['limits']=['Hip-centered/torso-scaled coordinates do not retain absolute pelvis travel.',
                'Visibility and source image aspect ratio may be absent; do not pretend these are raw image landmarks.',
                'Need source width/height or matching coordinate-space feedback before deriving 2D pixel angles.',
                'Overlapping windows must be grouped by video_id, not treated as independent repetitions.']
            # Coordinate differences preserve joint angles only in the same metric.
            # Without aspect metadata, provide descriptive tensor-space statistics only.
            stats={}
            labels=d['labels'] if 'labels' in d else np.zeros(len(a),dtype=int)
            for idx in np.unique(labels):
                rows=a[labels==idx,:,:, :,0].transpose(0,2,3,1)
                feature={}
                for name,ids in [('left_knee',(23,25,27)),('right_knee',(24,26,28)),('left_elbow',(11,13,15)),('right_elbow',(12,14,16))]:
                    u=rows[:,:,ids[0],:2]-rows[:,:,ids[1],:2]
                    v=rows[:,:,ids[2],:2]-rows[:,:,ids[1],:2]
                    den=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
                    good=den>1e-6
                    angle=np.degrees(np.arccos(np.clip(np.sum(u*v,axis=-1)[good]/den[good],-1,1)))
                    feature[name]={'valid_frame_observations':int(good.sum()),
                        'tensor_xy_angle_p05_p50_p95':np.percentile(angle,[5,50,95]).tolist() if len(angle) else None}
                stats[str(int(idx))]=feature
            report['descriptive_only_not_runtime_thresholds']=stats
        elif 'landmarks' in d:
            a=d['landmarks'];report['format']='raw_landmarks';report['shape']=list(a.shape)
            if a.ndim!=3 or a.shape[1:]!=(33,4):raise ValueError('Expected raw landmarks shape (T,33,4)')
            report['valid_frames']=int(np.isfinite(a).all(axis=(1,2)).sum())
            report['usable_for']=['Aspect-correct joint measurements','View-specific and phase-specific reference extraction']
            report['needed']= [k for k in ('fps','width','height') if k not in d]+['exercise label / video-to-label mapping']
        else:raise ValueError('Expected landmarks or joints/joint_windows in NPZ')
        report['next_step']='Share this NPZ and original dataset/classes.txt; raw cache/landmarks NPZ and annotations_auto.csv are preferred for feedback calibration.'
        return report


def main():
    p=argparse.ArgumentParser();p.add_argument('npz');p.add_argument('--output',default='dataset_report.json')
    args=p.parse_args();report=inspect_dataset(args.npz)
    Path(args.output).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print('Saved descriptive report:',args.output)

if __name__=='__main__':main()
