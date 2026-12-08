"""Read-only setup and webcam diagnostics. Run with: python -m prototype.doctor"""
from __future__ import annotations
import importlib
import platform
import struct
import sys
import traceback


def main():
    print('=== FORM | 실시간 환경 진단 ===')
    print('Python:', sys.version.split()[0], f'({struct.calcsize("P")*8}-bit)',platform.system())
    if sys.version_info[:2] not in ((3,11),(3,12)) or struct.calcsize('P')!=8:
        print('[주의] 권장 환경은 64비트 Python 3.11/3.12 입니다.')
    good=True
    for name in ('numpy','cv2','PIL','mediapipe','torch'):
        try:
            module=importlib.import_module(name)
            print('[OK]  ',name,getattr(module,'__version__','version unknown'))
        except Exception as exc:
            print('[FAIL]',name,str(exc));good=False
    if not good:
        print('INSTALL.bat을 다시 실행하세요.');return 1
    import mediapipe as mp
    import numpy as np
    import cv2
    if not hasattr(mp,'solutions') or not hasattr(mp.solutions,'pose'):
        print('[FAIL] MediaPipe Pose Solutions API를 찾을 수 없습니다.');return 1
    try:
        with mp.solutions.pose.Pose(model_complexity=1) as pose:
            result=pose.process(np.zeros((480,640,3),dtype=np.uint8))
            print('[OK]   MediaPipe Pose 실추론 실행 (빈 영상 감지는 0명이어야 정상)')
    except Exception as exc:
        print('[FAIL] MediaPipe 초기화',exc);return 1
    found=[]
    print('카메라 0~3 조사 (다른 앱이 사용 중이면 발견되지 않을 수 있습니다)')
    for idx in range(4):
        cap=cv2.VideoCapture(idx,cv2.CAP_DSHOW) if platform.system()=='Windows' else cv2.VideoCapture(idx)
        try:
            if cap.isOpened():
                ok,frame=cap.read()
                if ok and frame is not None:
                    found.append(idx);print(f'[OK]   카메라 {idx}: {frame.shape[1]}x{frame.shape[0]}')
        finally:cap.release()
    if not found:
        print('[주의] 카메라를 찾지 못했습니다. 권한/USB연결/다른 앱 점유 여부를 확인하세요.')
    print('사용 가능한 카메라 번호:', found)
    return 0

if __name__=='__main__':raise SystemExit(main())
