"""Bounded, expiring Korean TTS queue; camera processing never waits for speech."""
import queue
import sys
import threading
import time

PHASES={'hold':'유지 구간','press_up':'밀어 올리는 구간','press_down':'내리는 구간','press_top':'최고점','peak':'최저점','outgoing':'하강 구간','incoming':'상승 구간','complete':'반복 완료'}

class SpeechCoach:
    def __init__(self, notify=lambda message:None, backend_factory=None):
        self.notify=notify
        self.backend_factory=backend_factory
        self.queue=queue.Queue(maxsize=1)
        self.enabled=threading.Event()
        self.closed=threading.Event()
        self.last_spoken=-float('inf')
        self.thread=threading.Thread(target=self._run,daemon=True,name='KoreanSpeech')
        self.thread.start()

    def set_enabled(self,enabled):
        if enabled:self.enabled.set()
        else:self.enabled.clear();self.clear()

    def clear(self):
        while True:
            try:self.queue.get_nowait()
            except queue.Empty:break

    def say(self,text):
        if not self.enabled.is_set() or time.monotonic()-self.last_spoken<4:return
        self.clear()
        try:self.queue.put_nowait((time.monotonic(),str(text)))
        except queue.Full:pass

    def close(self):
        self.closed.set();self.enabled.clear();self.clear()
        self.thread.join(timeout=.25)

    def _backend(self):
        if self.backend_factory:return self.backend_factory()
        if sys.platform=='win32':
            import pythoncom
            pythoncom.CoInitialize()
        import pyttsx3
        engine=pyttsx3.init()
        voices=engine.getProperty('voices') or []
        korean=[v for v in voices if any(token in str(v.id).lower()+' '+str(v.name).lower()+' '+str(v.languages).lower()
                                        for token in ['korean','korea','ko-kr','ko_kr','heami','한국'])]
        if not korean:
            engine.stop()
            raise RuntimeError('한국어 음성이 없습니다. Windows 한국어 음성을 설치하거나 텍스트 안내를 사용하세요.')
        engine.setProperty('voice',korean[0].id);engine.setProperty('rate',175)
        return engine

    def _run(self):
        engine=None
        try:
            while not self.closed.is_set():
                try:created,text=self.queue.get(timeout=.15)
                except queue.Empty:continue
                if not self.enabled.is_set() or time.monotonic()-created>2.5:continue
                if engine is None:engine=self._backend()
                if time.monotonic()-created>2.5:continue
                self.last_spoken=time.monotonic()
                engine.say(text);engine.runAndWait()
        except Exception as exc:
            self.enabled.clear()
            self.notify('음성 안내를 사용할 수 없어 텍스트로 안내합니다: '+str(exc))
        finally:
            if engine is not None:
                try:engine.stop()
                except Exception:pass
            if sys.platform=='win32':
                try:
                    import pythoncom
                    pythoncom.CoUninitialize()
                except Exception:pass
