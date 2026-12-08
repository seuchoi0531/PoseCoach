"""Standalone test, independent of camera and classification."""
import sys
from .windows_voice import speak_windows

def main():
    if sys.platform!='win32':
        print('This diagnostic requires Windows.');return 1
    try:
        print('Testing Korean voice synthesis and default audio output...')
        speak_windows('음성 안내 테스트입니다. 스쿼트 한 회 완료.')
        print('PASS: non-silent WAV generated and playback API returned. If inaudible, check Windows volume/output device.')
        return 0
    except Exception as exc:
        print('FAIL:',exc)
        return 1

if __name__=='__main__':raise SystemExit(main())
