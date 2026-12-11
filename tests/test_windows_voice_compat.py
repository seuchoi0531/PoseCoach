"""Regression for Windows Python 3.11/3.12 lacking SND_SYNC."""
import contextlib
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import wave

from prototype import windows_voice


class WindowsVoiceCompatibilityTest(unittest.TestCase):
    def _exercise_playback(self, has_sync):
        calls = []
        flags = dict(SND_FILENAME=0x20000, SND_NODEFAULT=2)
        if has_sync:
            flags['SND_SYNC'] = 0
        def play(path, mode):
            self.assertAlmostEqual(windows_voice.validate_wav(path), .1)
            calls.append((path, mode))
        fake = types.SimpleNamespace(PlaySound=play, **flags)
        with tempfile.TemporaryDirectory() as folder:
            wav = Path(folder) / 'voice.wav'
            def synthesize(*args, **kwargs):
                with wave.open(str(wav), 'wb') as f:
                    f.setnchannels(1)
                    f.setsampwidth(2)
                    f.setframerate(16000)
                    f.writeframes(b'\x00\x05' * 1600)
                return types.SimpleNamespace(returncode=0, stdout=b'', stderr=b'')
            with patch.dict(sys.modules, {'winsound': fake}), \
                 patch.object(windows_voice.tempfile, 'TemporaryDirectory',
                              return_value=contextlib.nullcontext(folder)), \
                 patch.object(windows_voice.subprocess, 'run', side_effect=synthesize):
                windows_voice.speak_windows('테스트')
            self.assertEqual(calls, [(str(wav), 0x20002)])

    def test_python_before_314(self):
        self._exercise_playback(False)

    def test_python_314_and_later(self):
        self._exercise_playback(True)


if __name__ == '__main__':
    unittest.main()
