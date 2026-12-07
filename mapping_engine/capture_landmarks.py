"""Extract real raw image coordinates and timestamps for reference registration."""
import argparse
from pathlib import Path
import numpy as np


def extract_video(source, output, max_seconds=300):
    import cv2
    import mediapipe as mp
    cap=cv2.VideoCapture(str(source))
    if not cap.isOpened():raise ValueError('영상 파일을 열 수 없습니다: '+str(source))
    frames=[];times=[]
    fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or not 1<=fps<=240:
        cap.release();raise ValueError('영상 FPS를 읽을 수 없습니다. 고정 FPS MP4로 변환해 주세요.')
    w=h=0
    try:
        with mp.solutions.pose.Pose(model_complexity=1,min_detection_confidence=.55,min_tracking_confidence=.55) as pose:
            for i in range(int(max_seconds*fps)+1):
                ok,frame=cap.read()
                if not ok:break
                if i>=max_seconds*fps:raise ValueError('기준 영상은 5분 이하로 잘라주세요.')
                h,w=frame.shape[:2]
                result=pose.process(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
                if result.pose_landmarks:
                    a=np.asarray([[p.x,p.y,p.z,p.visibility] for p in result.pose_landmarks.landmark],dtype=np.float32)
                else:a=np.full((33,4),np.nan,dtype=np.float32)
                frames.append(a);times.append(i/fps)
    finally:cap.release()
    if not frames:raise ValueError('영상에 읽을 수 있는 프레임이 없습니다.')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output,landmarks=np.stack(frames),fps=fps,width=w,height=h,timestamps=np.array(times))
    return output


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--video',required=True);parser.add_argument('--output',required=True)
    a=parser.parse_args();print(extract_video(a.video,a.output))

if __name__=='__main__':main()
