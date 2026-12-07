"""Run the actual camera-processing stack on supplied MP4s (without pacing or audio).
Usage: python tools/verify_press_videos.py clip1.mp4 clip2.mp4 --output result.json
No retraining or correctness calibration is performed.
"""
import argparse
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from prototype.runtime import LiveWorker
from prototype.classifier import OptionalClassifier


def verify(path,mode):
    decisions=[]
    class AuditedClassifier(OptionalClassifier):
        def update(self,*args,**kwargs):
            text=super().update(*args,**kwargs)
            decisions.append(dict(self.decision))
            return text
    worker=LiveWorker(str(path),realtime=False,voice=False,feedback_mode=mode,
                      classifier_factory=AuditedClassifier)
    worker.start();worker.thread.join(120)
    if worker.thread.is_alive():
        worker.stop();worker.thread.join(10)
        raise TimeoutError(str(path))
    events=list(worker.event_queue.queue)
    errors=[event for event in events if event['type']=='error']
    if errors:raise RuntimeError(str(errors))
    stable=[d for d in decisions if d.get('stable') and d.get('label')=='overhead_press']
    return dict(file=Path(path).name,mode=mode,frames=len(decisions),
                first_stable_press_sec=stable[0]['timestamp'] if stable else None,
                counts=worker.engine.counts,
                reports=[event for event in events if event['type']=='report'],
                issues=[event for event in events if event['type']=='issue'],
                last_decision=decisions[-1] if decisions else None)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('videos',nargs='+');parser.add_argument('--output',required=True)
    args=parser.parse_args()
    results=[verify(path,mode) for path in args.videos for mode in ('auto','overhead_press')]
    Path(args.output).write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    for r in results:print(r['file'],r['mode'],r['counts'],r['first_stable_press_sec'])
