"""Checkpoint inference with bounded landmark-loss recovery and optional async CPU inference."""
from pathlib import Path
import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from .temporal import ActionMemory

ROOT=Path(__file__).resolve().parents[1]

class OptionalClassifier:
    def __init__(self, class_map_path=None, checkpoint=None, window=60):
        import torch
        from model.model import DualStreamGhostSTGCN
        from model.graph import build_mediapipe_graphs
        from data.preprocessor import PosePreprocessor
        torch.set_num_threads(2)
        self.torch=torch
        payload=torch.load(checkpoint or ROOT/'checkpoints/best_model.pt',map_location='cpu',weights_only=True)
        mapping=json.loads(Path(class_map_path or ROOT/'class_map.json').read_text(encoding='utf8'))
        self.names=mapping['labels']
        if len(self.names)!=payload['num_classes'] or len(set(self.names))!=len(self.names):
            raise ValueError('Checkpoint output count does not match unique class labels')
        self.verified=bool(mapping.get('verified',False))
        aj,ab=build_mediapipe_graphs()
        self.model=DualStreamGhostSTGCN(num_classes=payload['num_classes'],A_joint=aj,A_bone=ab,
                    use_ms_tcn=payload.get('use_ms_tcn',False),use_local_att=payload.get('use_local_att',True),
                    head_dropout=payload.get('dropout',.5))
        self.model.load_state_dict(payload['state_dict'],strict=True)
        self.model.eval()
        self.pre=PosePreprocessor(window_size=window,vis_threshold=.5,ema_alpha=.5,adaptive_ema=True)
        self._init_tracking()

    def _init_tracking(self):
        self.frames=0
        self.last_input_t=None
        self.last_good_t=None
        self.next_sample_t=None
        self.last_inference_t=None
        self.memory=ActionMemory()
        self.sample_times=deque(maxlen=self.pre.window_size)
        self.executor=None
        self.pending=None
        self.generation=0
        self.last='동작 분류 준비 중'
        self.decision=dict(label=None,confidence=0.,stable=False,reason='MODEL_WARMUP')

    def enable_async(self):
        """Webcam only: at most one inference in flight, never a backlog."""
        if self.executor is None:self.executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='PoseInference')

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True,cancel_futures=True)
            self.executor=None

    def reset(self,reason='MODEL_WARMUP'):
        self.pre.reset();self.memory.reset();self.sample_times.clear()
        self.generation+=1
        self.last_good_t=self.next_sample_t=self.last_inference_t=None
        self.decision=dict(label=None,confidence=0.,stable=False,reason=reason)
        self.last='동작 분류 준비 중' if reason=='MODEL_WARMUP' else '분류 보류 · 관절 입력 부족'

    def _infer(self,output):
        j,b=output
        with self.torch.inference_mode():
            result=self.model(self.torch.from_numpy(j).unsqueeze(0).squeeze(-1),
                              self.torch.from_numpy(b).unsqueeze(0).squeeze(-1))
            score=result['score']
            return (score/score.sum(dim=-1,keepdim=True))[0].numpy()

    def _poll(self,t):
        if self.pending is None:return
        future,observed,generation=self.pending
        if not future.done():return
        self.pending=None
        probs=future.result()
        # Stale or pre-reset results must not re-activate a previous subject.
        if generation==self.generation and t-observed<=.8:
            self.accept_probabilities(probs,observed)

    def update(self,landmarks,engine=None,timestamp=None):
        t=float(timestamp) if timestamp is not None else self.frames/30.
        self.frames+=1
        if self.last_input_t is not None and (t<=self.last_input_t or t-self.last_input_t>.5):
            self.reset()
        self.last_input_t=t
        a=np.asarray(landmarks)
        # Use the trained visibility mask if at least one complete torso side
        # is observed. If neither side is reliable, skip rather than fabricate.
        valid=a.shape==(33,4) and np.isfinite(a).all() and any(
            min(a[[sh,hip],3])>=.5 and np.linalg.norm(a[sh,:3]-a[hip,:3])>1e-5
            for sh,hip in ((11,23),(12,24)))
        if not valid:
            if self.last_good_t is None or t-self.last_good_t>.4:
                self.reset('LANDMARK_INVALID')
            else:
                self.last='관절 입력 일시 보류'
            return self.last
        if self.last_good_t is not None and t-self.last_good_t>.4:
            self.reset()
        self.last_good_t=t
        self._poll(t)
        # Preserve the trained 60 observed samples; cap high-FPS input near 30Hz.
        # Never fabricate landmarks to fill a low-FPS window.
        if self.next_sample_t is not None and t+.003<self.next_sample_t:return self.last
        self.next_sample_t=max((self.next_sample_t if self.next_sample_t is not None else t)+1/30,t+1/120)
        output=self.pre.update(a)
        self.sample_times.append(t)
        if output is None:
            self.last=f'동작 분류 준비 중 · {self.pre.buffer_size}/{self.pre.window_size}'
            return self.last
        # Do not allow arbitrarily old samples to accumulate during repeated loss.
        if self.sample_times[-1]-self.sample_times[0]>6.:
            self.reset();self.last='분류 보류 · 입력 FPS 또는 관절 가시성 부족';return self.last
        if self.pending is not None:
            if t-self.pending[1]>.8:self.last='동작 분류 중 · 추론 지연'
            return self.last
        if self.last_inference_t is not None and t-self.last_inference_t<.16:return self.last
        self.last_inference_t=t
        if self.executor is not None:
            self.pending=(self.executor.submit(self._infer,output),t,self.generation)
            return self.last
        return self.accept_probabilities(self._infer(output),t)

    def accept_probabilities(self,probs,t):
        grouped={}
        for name,p in zip(self.names,probs):
            name='idle' if name in ('standing','sitting','walking','idle') else name
            grouped[name]=grouped.get(name,0.)+float(p)
        if not hasattr(self,'memory'):self.memory=ActionMemory()
        self.decision=self.memory.update(grouped,t)
        self.decision['raw_probabilities']=dict(grouped)
        if self.decision['stable']:
            label=self.decision['label']
            self.last=f"{label} · {self.decision['confidence']:.0%}"
            if self.decision['retained']:self.last+=' · 이전 동작 유지'
        else:self.last=f"동작 확인 중 · 후보 {self.decision['candidate']} {self.decision['confidence']:.0%}"
        return self.last
