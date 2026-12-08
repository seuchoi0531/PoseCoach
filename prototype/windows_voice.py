"""Offline Windows speech: synthesize a verified WAV, then play it explicitly."""
import base64
import os
from pathlib import Path
import subprocess
import tempfile
import wave

# Input strings are base64 encoded, not interpolated into executable PS syntax.
def _encoded(s):
    return base64.b64encode(s.encode('utf-16le')).decode('ascii')

def _ps_script(text,path):
    return r"""
$ErrorActionPreference = 'Stop'
$text = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('""" + _encoded(text) + r"""'))
$path = [Text.Encoding]::Unicode.GetString([Convert]::FromBase64String('""" + _encoded(str(path)) + r"""'))
try {
  Add-Type -AssemblyName System.Speech
  $s = [System.Speech.Synthesis.SpeechSynthesizer]::new()
  try {
    $ko = $s.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'ko*' } | Select-Object -First 1
    if (-not $ko) { throw 'No Korean System.Speech voice' }
    $s.SelectVoice($ko.VoiceInfo.Name)
    $s.Rate = 1; $s.Volume = 100
    $s.SetOutputToWaveFile($path)
    $s.Speak($text)
  } finally { $s.Dispose() }
} catch {
  # Independent native SAPI route; includes numeric Korean LCID (0x0412).
  if (Test-Path -LiteralPath $path) { Remove-Item -LiteralPath $path }
  $v = New-Object -ComObject SAPI.SpVoice
  $token = $null
  foreach ($candidate in $v.GetVoices()) {
    if ($candidate.GetAttribute('Language') -match '(^|;)0?412($|;)' -or
        $candidate.GetDescription() -match 'Korean|Heami|Korea') { $token = $candidate; break }
  }
  if (-not $token) { throw 'No installed Korean SAPI voice (ko-KR)' }
  $v.Voice = $token; $v.Volume = 100; $v.Rate = 1
  $stream = New-Object -ComObject SAPI.SpFileStream
  $stream.Open($path,3,$false)
  try { $v.AudioOutputStream = $stream; [void]$v.Speak($text,0) }
  finally { $stream.Close() }
}
if (-not (Test-Path -LiteralPath $path)) { throw 'No wave output' }
"""

def validate_wav(path):
    with wave.open(str(path),'rb') as w:
        if w.getnframes()<=0 or w.getsampwidth()!=2:
            raise RuntimeError('음성 WAV 데이터가 비어 있거나 지원되지 않는 형식입니다.')
        data=w.readframes(w.getnframes())
        import array
        samples=array.array('h');samples.frombytes(data)
        if not samples or max(abs(v) for v in samples)<16:
            raise RuntimeError('음성 엔진이 무음 WAV를 반환했습니다.')
        return w.getnframes()/w.getframerate()

def speak_windows(text):
    import winsound
    with tempfile.TemporaryDirectory(prefix='posecoach_voice_') as folder:
        path=Path(folder)/'voice.wav'
        script=_ps_script(text,path)
        result=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-EncodedCommand',_encoded(script)],
            capture_output=True,timeout=22,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        if result.returncode!=0:
            err=(result.stderr or result.stdout).decode('utf-8',errors='replace').strip()
            raise RuntimeError('Windows 한국어 음성 생성 실패: '+err[-300:])
        validate_wav(path)
        # Explicit playback uses the default Windows audio output; successful
        # return is not proof that physical speakers are audible/unmuted.
        # Synchronous playback is the default. SND_SYNC was exposed
        # only in Python 3.14; supported Python 3.11/3.12 lack it.
        # Do not silently substitute a system sound if playback fails.
        winsound.PlaySound(str(path),winsound.SND_FILENAME|winsound.SND_NODEFAULT)

class WindowsVoice:
    def __init__(self):self.text=None
    def say(self,text):self.text=str(text)
    def runAndWait(self):
        if self.text:speak_windows(self.text)
        self.text=None
    def stop(self):self.text=None
