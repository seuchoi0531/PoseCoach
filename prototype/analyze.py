"""Run exactly the webcam pipeline on a file and export a reproducible JSON report."""
import argparse
import json
import time
from pathlib import Path
from .runtime import LiveWorker,ROOT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--video',required=True)
    p.add_argument('--output',default='analysis_result.json')
    p.add_argument('--fast',action='store_true',help='Process video as fast as possible while preserving source timestamps')
    p.add_argument('--model',action='store_true',help='Compatibility flag: model is now always enabled')
    a=p.parse_args()
    worker=LiveWorker(a.video,mirror=False,realtime=not a.fast,voice=False,
                      auto_map=str(ROOT/'class_map.json'))
    worker.start()
    reports=[];errors=[];events=[];latencies=[]
    started=time.monotonic()
    while worker.thread.is_alive() or not worker.event_queue.empty() or not worker.video_queue.empty():
        while not worker.event_queue.empty():
            event=worker.event_queue.get_nowait()
            if event['type']=='report':reports.append(event['report'])
            if event['type']=='error':errors.append(event['message'])
            if event['type'] in ('started','stopped','warning','error'):events.append(event)
        while not worker.video_queue.empty():
            _,state,_,_=worker.video_queue.get_nowait();latencies.append(state.get('processing_ms',0))
        worker.thread.join(.03)
    output=dict(source=str(a.video),reports=reports,errors=errors,events=events,
                elapsed_sec=round(time.monotonic()-started,3),
                max_observed_processing_ms=max(latencies,default=None),
                note='Processing time excludes playback pacing; this is not camera-to-screen latency.')
    Path(a.output).write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
    print(f'Saved {len(reports)} repetitions, {len(errors)} errors: {a.output}')
    return int(bool(errors))

if __name__=='__main__':raise SystemExit(main())
