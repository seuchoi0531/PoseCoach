"""Original checkpoint inference, kept separate from posture correction rules."""
from pathlib import Path
import json
from collections import deque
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
        self.history=deque(maxlen=5)
        self.frames=0
        self.last='동작 분류 준비 중'
        self.decision=dict(label=None, confidence=0., stable=False, reason='MODEL_WARMUP')
        self.last_input_t=None
        self.last_inference_t=None
        self.memory=ActionMemory()

    def update(self, landmarks, engine=None, timestamp=None):
        t=float(timestamp) if timestamp is not None else self.frames/30.
        if self.last_input_t is not None and t-self.last_input_t>.5:
            self.pre.reset();self.history.clear();self.memory.reset()
            self.decision=dict(label=None,confidence=0.,stable=False,reason='MODEL_WARMUP')
        self.last_input_t=t
        if np.shape(landmarks)!=(33,4) or not np.isfinite(landmarks).all() or min(landmarks[[11,12,23,24],3])<.5:
            self.pre.reset();self.history.clear();self.memory.reset()
            self.decision=dict(label=None,confidence=0.,stable=False,reason='LANDMARK_INVALID')
            self.last='분류 보류 · 관절 입력 부족'
            return self.last
        output=self.pre.update(landmarks)
        self.frames+=1
        if output is None:return self.last
        if self.frames%5 and self.last_inference_t is not None and t-self.last_inference_t<.25:return self.last
        self.last_inference_t=t
        j,b=output
        with self.torch.inference_mode():
            result=self.model(self.torch.from_numpy(j).unsqueeze(0).squeeze(-1),
                              self.torch.from_numpy(b).unsqueeze(0).squeeze(-1))
            probs=(result['score']/result['score'].sum(dim=-1,keepdim=True))[0].numpy()
        return self.accept_probabilities(probs,t)

    def accept_probabilities(self,probs,t):
        """Collapse non-exercise labels, require repeated high-confidence decisions."""
        grouped={}
        for name,p in zip(self.names,probs):
            name='idle' if name in ('standing','sitting','walking','idle') else name
            grouped[name]=grouped.get(name,0.)+float(p)
        if not hasattr(self,'memory'):self.memory=ActionMemory()
        self.decision=self.memory.update(grouped,t)
        if self.decision['stable']:
            label=self.decision['label']
            self.last=f"{label} · {self.decision['confidence']:.0%}"
            if self.decision['retained']:self.last+=' · 이전 동작 유지'
        else:self.last='동작 확인 중'
        return self.last
