"""Offline test of a raw or screen-recorded webcam clip; audio is not played.

Example (the December 8 screen recording; crop is x y w h):
  python tools/replay_screen_recording.py input.mp4 --crop 415 151 652 488 --unmirror --stride 2
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import mediapipe as mp
from prototype.runtime import image_landmarks
from prototype.classifier import OptionalClassifier
from prototype.hybrid import HybridFeedback
from prototype.announcements import FeedbackAnnouncements

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video',type=Path)
    parser.add_argument('--crop',nargs=4,type=int,metavar=('X','Y','W','H'))
    parser.add_argument('--unmirror',action='store_true')
    parser.add_argument('--stride',type=int,default=1)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.stride<1:parser.error('--stride must be >= 1')
    cap=cv2.VideoCapture(str(args.video))
    if not cap.isOpened():raise SystemExit('Cannot open input video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not 1<=fps<=120:raise SystemExit('Invalid source FPS')
    model=OptionalClassifier()
    feedback=HybridFeedback();announcements=FeedbackAnnouncements()
    reports=[];issues=[];messages=[];frames=0;i=0
    try:
        with mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=.55,
                min_tracking_confidence=.55,smooth_landmarks=True) as pose:
            while cap.grab():
                idx=i;i+=1
                if idx%args.stride:continue
                ok,frame=cap.retrieve()
                if not ok:break
                if args.crop:
                    x,y,w,h=args.crop
                    if min(x,y)<0 or min(w,h)<=0 or x+w>frame.shape[1] or y+h>frame.shape[0]:
                        raise ValueError('Crop exceeds source frame')
                    frame=frame[y:y+h,x:x+w]
                h,w=frame.shape[:2]
                a=image_landmarks(pose.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
                if args.unmirror:a[:,0]=1-a[:,0]
                t=idx/fps;model.update(a,timestamp=t)
                state=feedback.update(a,w,h,t,model.decision)
                for r in list(state.get('recovered_reports',[]))+([state['report']] if state['report'] else []):
                    reports.append(dict(time=round(t,3),exercise=r['exercise'],rep=r['rep'],scope=r.get('feedback_scope'),issue_codes=[x['code'] for x in r['issues']]))
                for issue in state['issues']:
                    issues.append(dict(time=round(t,3),exercise=state['exercise'],code=issue['code']))
                message=announcements.update(state,t)
                if message:messages.append(dict(time=round(t,3),text=message[0],kind=message[1]))
                frames+=1
    finally:
        cap.release();model.close()
    result=dict(frames=frames,input_fps=fps,stride=args.stride,counts=feedback.counts,
                reports=reports,issues=issues,announcement_candidates=messages,actual_audio_tested=False)
    out=json.dumps(result,ensure_ascii=False,indent=2)
    if args.output:args.output.write_text(out,encoding='utf8')
    else:print(out)

if __name__=='__main__':main()
