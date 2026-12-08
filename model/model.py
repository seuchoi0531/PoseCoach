"""
model/model.py
==============
Dual-Stream-Ghost-ST-GCN 전체 모델 — 최상위 조합 클래스.

────────────────────────────────────────────────────────────────
파일 역할 (모듈 구조에서의 위치)
────────────────────────────────────────────────────────────────
  ghost_module.py → graph.py → ghost_gcn.py → ghost_tcn.py
      → block.py → stream.py → [model.py]

  이 파일이 프로젝트의 최상위 모델 클래스입니다.
  training/train.py 와 inference/realtime.py 양쪽에서 직접 import.

────────────────────────────────────────────────────────────────
전체 모델 구조
────────────────────────────────────────────────────────────────

  joint_x (N, 3, T, 33)              bone_x (N, 3, T, 35)
        │                                    │
        ▼                                    ▼
  ┌─────────────────────┐        ┌─────────────────────┐
  │   joint_stream      │        │   bone_stream       │
  │                     │        │                     │
  │  data_bn            │        │  data_bn            │
  │  Block  1  64ch s=1 │        │  Block  1  64ch s=1 │
  │  Block  2  64ch s=1 │        │  Block  2  64ch s=1 │
  │  Block  3  64ch s=1 │        │  Block  3  64ch s=1 │
  │  Block  4 128ch s=2 │        │  Block  4 128ch s=2 │
  │  Block  5 128ch s=1 │        │  Block  5 128ch s=1 │
  │  Block  6 128ch s=1 │        │  Block  6 128ch s=1 │
  │  Block  7 256ch s=2 │        │  Block  7 256ch s=2 │
  │  Block  8 256ch s=1 │        │  Block  8 256ch s=1 │
  │  Block  9 256ch s=1 │        │  Block  9 256ch s=1 │
  │  Block 10 256ch s=1 │        │  Block 10 256ch s=1 │
  │  GAP → Drop → FC   │        │  GAP → Drop → FC   │
  └─────────────────────┘        └─────────────────────┘
        │                                    │
   joint_logits (N,K)              bone_logits (N,K)
   joint_feat   (N,256)            bone_feat   (N,256)
        │                                    │
        └──────────────┬─────────────────────┘
                       ▼
              ┌─────────────────┐
              │  Score Fusion   │
              │                 │
              │  훈련 시         │  → CE(joint) + CE(bone)  [loss]
              │  추론 시         │  → softmax(joint)
              │                 │     + softmax(bone) → argmax → pred
              └─────────────────┘

────────────────────────────────────────────────────────────────
Forward 반환 딕셔너리
────────────────────────────────────────────────────────────────
  {
    "joint_logits" : (N, K)     훈련 loss 용
    "bone_logits"  : (N, K)     훈련 loss 용
    "joint_feat"   : (N, 256)   feature (distillation / 분석용)
    "bone_feat"    : (N, 256)   feature (distillation / 분석용)
    "score"        : (N, K)     softmax(joint) + softmax(bone) — 융합 확률
    "pred"         : (N,)       argmax(score) — 최종 예측 클래스
  }

────────────────────────────────────────────────────────────────
사용 예
────────────────────────────────────────────────────────────────
  from model.model import DualStreamGhostSTGCN
  from model.graph import build_mediapipe_graphs

  A_joint, A_bone = build_mediapipe_graphs()
  model = DualStreamGhostSTGCN(num_classes=10, A_joint=A_joint, A_bone=A_bone)

  # 훈련
  model.train()
  out = model(joint_x, bone_x)
  loss = CE(out["joint_logits"], y) + CE(out["bone_logits"], y)

  # 추론
  model.eval()
  with torch.no_grad():
      out = model(joint_x, bone_x)
      pred = out["pred"]          # (N,) — 클래스 인덱스

────────────────────────────────────────────────────────────────
의존성
────────────────────────────────────────────────────────────────
  from model.stream import GhostSTGCNStream
  from model.graph  import build_mediapipe_graphs
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple

try:                                            # 직접 실행 시
    from stream import GhostSTGCNStream
    from graph  import build_mediapipe_graphs
except ImportError:                             # 패키지로 실행 시
    from model.stream import GhostSTGCNStream
    from model.graph  import build_mediapipe_graphs


# ─────────────────────────────────────────────────────────────────────────────
# DualStreamGhostSTGCN
# ─────────────────────────────────────────────────────────────────────────────

class DualStreamGhostSTGCN(nn.Module):
    """
    Dual-Stream Ghost-ST-GCN 전체 모델.

    Joint stream + Bone stream 두 개의 독립적인 GhostSTGCNStream 으로 구성.
    두 스트림은 파라미터를 공유하지 않으며 각자 독립적으로 학습.

    훈련:  loss = CE(joint_logits, y) + CE(bone_logits, y)
    추론:  score = softmax(joint_logits) + softmax(bone_logits)
           pred  = argmax(score)

    Args:
        num_classes   (int)   : 분류 클래스 수 (운동 자세 종류)
        A_joint       (Tensor): Joint adjacency (K=3, V=33, V=33) — graph.py 생성
        A_bone        (Tensor): Bone  adjacency (K=3, V=35, V=35) — graph.py 생성
        in_channels   (int)   : 입력 feature 채널 수 (기본 3 — x,y,z)
        base_channels (int)   : 백본 기본 채널 수 (기본 64 → 128 → 256)
        gcn_ratio     (int)   : GhostGCN 압축 비율 (기본 2)
        tcn_ratio     (int)   : TCN 압축 비율 (기본 2)
        tcn_kernel    (int)   : GhostTCN 시간 커널 크기 (기본 9)
        use_ms_tcn    (bool)  : stride=2 블록에 MultiScaleGhostTCN 사용 (기본 False)
        use_local_att (bool)  : GhostGCN 동적 adjacency 사용 (기본 True)
        gcn_dropout   (float) : GCN adjacency dropout (기본 0.0)
        tcn_dropout   (float) : TCN feature dropout (기본 0.0)
        head_dropout  (float) : 분류 헤드 앞 Dropout (기본 0.5)
    """

    def __init__(
        self,
        num_classes:   int,
        A_joint:       torch.Tensor,
        A_bone:        torch.Tensor,
        in_channels:   int   = 3,
        base_channels: int   = 64,
        gcn_ratio:     int   = 2,
        tcn_ratio:     int   = 2,
        tcn_kernel:    int   = 9,
        use_ms_tcn:    bool  = False,
        use_local_att: bool  = True,
        gcn_dropout:   float = 0.0,
        tcn_dropout:   float = 0.0,
        head_dropout:  float = 0.5,
    ):
        super().__init__()

        self.num_classes = num_classes

        # 공통 하이퍼파라미터 묶음 — 두 스트림에 동일 설정 적용
        stream_kwargs = dict(
            num_classes   = num_classes,
            in_channels   = in_channels,
            base_channels = base_channels,
            gcn_ratio     = gcn_ratio,
            tcn_ratio     = tcn_ratio,
            tcn_kernel    = tcn_kernel,
            use_ms_tcn    = use_ms_tcn,
            use_local_att = use_local_att,
            gcn_dropout   = gcn_dropout,
            tcn_dropout   = tcn_dropout,
            head_dropout  = head_dropout,
        )

        # ── Joint stream (V=33) ───────────────────────────────────────────────
        self.joint_stream = GhostSTGCNStream(A=A_joint, **stream_kwargs)

        # ── Bone stream (V=35) ────────────────────────────────────────────────
        self.bone_stream  = GhostSTGCNStream(A=A_bone,  **stream_kwargs)

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        joint_x: torch.Tensor,
        bone_x:  torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            joint_x : (N, 3, T, 33)  — 정규화된 joint 좌표 시퀀스
            bone_x  : (N, 3, T, 35)  — 계산된 bone vector 시퀀스

        Returns:
            dict:
              "joint_logits" : (N, K)  — joint stream 분류 점수 (softmax 이전)
              "bone_logits"  : (N, K)  — bone  stream 분류 점수 (softmax 이전)
              "joint_feat"   : (N, 256) — joint GAP feature (distillation 용)
              "bone_feat"    : (N, 256) — bone  GAP feature (distillation 용)
              "score"        : (N, K)  — softmax 합산 융합 확률
              "pred"         : (N,)    — argmax 최종 예측 클래스 인덱스
        """
        # 두 스트림 독립 forward
        joint_logits, joint_feat = self.joint_stream(joint_x)   # (N,K), (N,256)
        bone_logits,  bone_feat  = self.bone_stream(bone_x)     # (N,K), (N,256)

        # Score fusion: 두 스트림의 softmax 확률 합산
        # 훈련 중에도 계산하지만 loss는 각 logits 에 CE 를 직접 적용
        score = (
            F.softmax(joint_logits, dim=-1)
            + F.softmax(bone_logits,  dim=-1)
        )                                                        # (N, K)
        pred = score.argmax(dim=-1)                              # (N,)

        return {
            "joint_logits" : joint_logits,
            "bone_logits"  : bone_logits,
            "joint_feat"   : joint_feat,
            "bone_feat"    : bone_feat,
            "score"        : score,
            "pred"         : pred,
        }

    # ── 편의 메서드 ───────────────────────────────────────────────────────────

    def predict(
        self,
        joint_x: torch.Tensor,
        bone_x:  torch.Tensor,
    ) -> torch.Tensor:
        """
        추론 전용 단순 인터페이스. 최종 클래스 인덱스만 반환.

        inference/realtime.py 에서 사용:
            pred = model.predict(joint_x, bone_x)   # (N,)

        내부적으로 torch.no_grad() 는 호출하지 않으므로
        호출 측에서 with torch.no_grad(): 로 감싸야 합니다.
        """
        out = self.forward(joint_x, bone_x)
        return out["pred"]

    def count_parameters(self) -> Dict[str, int]:
        """
        스트림별 / 전체 파라미터 수를 딕셔너리로 반환.

        Returns:
            {
              "joint_stream" : int,
              "bone_stream"  : int,
              "total"        : int,
            }
        """
        def _count(m: nn.Module) -> int:
            return sum(p.numel() for p in m.parameters() if p.requires_grad)

        j = _count(self.joint_stream)
        b = _count(self.bone_stream)
        return {
            "joint_stream" : j,
            "bone_stream"  : b,
            "total"        : j + b,
        }

    def save(self, path: str, extra: Optional[dict] = None) -> None:
        """
        모델 가중치를 저장합니다.

        Args:
            path  : 저장 경로 (.pt 또는 .pth)
            extra : 추가로 함께 저장할 정보 (epoch, acc 등)
                    예) {"epoch": 30, "val_acc": 0.91}

        저장 포맷:
            {
              "state_dict"   : model.state_dict(),
              "num_classes"  : int,
              **extra,
            }
        """
        payload = {
            "state_dict"  : self.state_dict(),
            "num_classes" : self.num_classes,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, path)

    @classmethod
    def load(
        cls,
        path: str,
        A_joint: torch.Tensor,
        A_bone:  torch.Tensor,
        device:  Optional[torch.device] = None,
        **model_kwargs,
    ) -> "DualStreamGhostSTGCN":
        """
        저장된 체크포인트에서 모델을 복원합니다.

        Args:
            path         : 체크포인트 경로
            A_joint      : Joint adjacency (build_mediapipe_graphs() 로 생성)
            A_bone       : Bone  adjacency
            device       : 로드할 device (기본: CPU)
            **model_kwargs: num_classes 외 추가 하이퍼파라미터

        Returns:
            eval() 상태로 설정된 DualStreamGhostSTGCN 인스턴스

        Example:
            >>> A_joint, A_bone = build_mediapipe_graphs()
            >>> model = DualStreamGhostSTGCN.load(
            ...     "checkpoints/best.pt",
            ...     A_joint=A_joint, A_bone=A_bone,
            ... )
        """
        if device is None:
            device = torch.device("cpu")

        payload     = torch.load(path, map_location=device, weights_only=True)
        num_classes = payload.get("num_classes", model_kwargs.pop("num_classes", None))

        if num_classes is None:
            raise ValueError(
                "num_classes 를 체크포인트 파일 또는 model_kwargs 로 전달해야 합니다."
            )

        for key in ('use_ms_tcn', 'use_local_att'):
            if key in payload:model_kwargs.setdefault(key,payload[key])
        if 'dropout' in payload:model_kwargs.setdefault('head_dropout',payload['dropout'])
        model = cls(
            num_classes=num_classes,
            A_joint=A_joint.to(device),
            A_bone=A_bone.to(device),
            **model_kwargs,
        )
        model.load_state_dict(payload["state_dict"])
        model.to(device)
        model.eval()
        return model


# ─────────────────────────────────────────────────────────────────────────────
# 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    import tempfile
    import os

    print("=" * 60)
    print("model/model.py  동작 확인")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    NUM_CLASSES = 10
    T, N = 60, 2

    A_joint, A_bone = build_mediapipe_graphs()
    A_joint = A_joint.to(device)
    A_bone  = A_bone.to(device)

    # 더미 입력
    joint_x = torch.randn(N, 3, T, 33).to(device)
    bone_x  = torch.randn(N, 3, T, 35).to(device)

    # ── [1] 모델 생성 및 기본 forward ──────────────────────────────────────
    print("[1] 모델 생성  (GhostTCN, local_att=True)")
    model = DualStreamGhostSTGCN(
        num_classes=NUM_CLASSES,
        A_joint=A_joint,
        A_bone=A_bone,
        use_ms_tcn=False,
        use_local_att=True,
    ).to(device)

    model.eval()
    with torch.no_grad():
        out = model(joint_x, bone_x)

    print(f"   joint_logits : {tuple(out['joint_logits'].shape)}")
    print(f"   bone_logits  : {tuple(out['bone_logits'].shape)}")
    print(f"   joint_feat   : {tuple(out['joint_feat'].shape)}")
    print(f"   bone_feat    : {tuple(out['bone_feat'].shape)}")
    print(f"   score        : {tuple(out['score'].shape)}")
    print(f"   pred         : {tuple(out['pred'].shape)}  values={out['pred'].tolist()}")

    assert out["joint_logits"].shape == (N, NUM_CLASSES)
    assert out["bone_logits"].shape  == (N, NUM_CLASSES)
    assert out["joint_feat"].shape   == (N, 256)
    assert out["bone_feat"].shape    == (N, 256)
    assert out["score"].shape        == (N, NUM_CLASSES)
    assert out["pred"].shape         == (N,)
    print("   ✓ OK\n")

    # ── [2] score 확률 합 검증 (≈ 2.0, 두 softmax 합산) ──────────────────
    print("[2] score 확률 합산 검증")
    score_sum = out["score"].sum(dim=-1)
    print(f"   score.sum(dim=-1) = {score_sum.tolist()}  (≈ 2.0 기대)")
    assert torch.allclose(score_sum, torch.full_like(score_sum, 2.0), atol=1e-4), \
        f"score 합 오류: {score_sum}"
    print("   ✓ OK\n")

    # ── [3] 훈련 모드 forward ──────────────────────────────────────────────
    print("[3] 훈련 모드 forward (CE loss 계산)")
    model.train()
    out_train = model(joint_x, bone_x)
    labels = torch.randint(0, NUM_CLASSES, (N,)).to(device)
    loss = (
        F.cross_entropy(out_train["joint_logits"], labels)
        + F.cross_entropy(out_train["bone_logits"],  labels)
    )
    loss.backward()
    print(f"   loss = {loss.item():.4f}")
    print(f"   joint_logits grad 존재: {model.joint_stream.fc.weight.grad is not None}")
    print(f"   bone_logits  grad 존재: {model.bone_stream.fc.weight.grad is not None}")
    assert model.joint_stream.fc.weight.grad is not None
    assert model.bone_stream.fc.weight.grad  is not None
    print("   ✓ OK\n")

    # ── [4] predict() 편의 메서드 ──────────────────────────────────────────
    print("[4] predict() 편의 메서드")
    model.eval()
    with torch.no_grad():
        pred = model.predict(joint_x, bone_x)
    assert pred.shape == (N,)
    assert pred.dtype == torch.int64
    print(f"   pred = {pred.tolist()}  dtype={pred.dtype}  ✓ OK\n")

    # ── [5] MS-TCN 모드 ────────────────────────────────────────────────────
    print("[5] use_ms_tcn=True 모드")
    model_ms = DualStreamGhostSTGCN(
        num_classes=NUM_CLASSES,
        A_joint=A_joint, A_bone=A_bone,
        use_ms_tcn=True,
    ).to(device)
    model_ms.eval()
    with torch.no_grad():
        out_ms = model_ms(joint_x, bone_x)
    assert out_ms["pred"].shape == (N,)
    print(f"   pred = {out_ms['pred'].tolist()}  ✓ OK\n")

    # ── [6] 경량 모드: local_att=False ─────────────────────────────────────
    print("[6] use_local_att=False 경량 모드")
    model_lite = DualStreamGhostSTGCN(
        num_classes=NUM_CLASSES,
        A_joint=A_joint, A_bone=A_bone,
        use_local_att=False,
    ).to(device)
    model_lite.eval()
    with torch.no_grad():
        out_lite = model_lite(joint_x, bone_x)
    assert out_lite["pred"].shape == (N,)
    print(f"   pred = {out_lite['pred'].tolist()}  ✓ OK\n")

    # ── [7] 다양한 배치 크기 ───────────────────────────────────────────────
    print("[7] 배치 크기 다양성 확인  (N=1, 4, 8)")
    model.eval()
    for bs in [1, 4, 8]:
        jx = torch.randn(bs, 3, T, 33).to(device)
        bx = torch.randn(bs, 3, T, 35).to(device)
        with torch.no_grad():
            o = model(jx, bx)
        assert o["pred"].shape == (bs,)
        assert o["score"].shape == (bs, NUM_CLASSES)
        print(f"   N={bs:2d}  pred={tuple(o['pred'].shape)}  score={tuple(o['score'].shape)}  ✓")
    print()

    # ── [8] 다양한 클래스 수 ───────────────────────────────────────────────
    print("[8] 다양한 num_classes 확인")
    for nc in [5, 10, 20]:
        m = DualStreamGhostSTGCN(
            num_classes=nc, A_joint=A_joint, A_bone=A_bone
        ).to(device)
        m.eval()
        with torch.no_grad():
            o = m(joint_x, bone_x)
        assert o["joint_logits"].shape == (N, nc)
        assert o["score"].shape        == (N, nc)
        print(f"   num_classes={nc:2d}  logits={tuple(o['joint_logits'].shape)}  ✓")
    print()

    # ── [9] save / load 체크포인트 ─────────────────────────────────────────
    print("[9] save / load 체크포인트")
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = os.path.join(tmp, "test_model.pt")

        # 저장
        model.save(ckpt_path, extra={"epoch": 5, "val_acc": 0.88})
        print(f"   저장 완료: {ckpt_path}")

        # 로드
        A_j2, A_b2 = build_mediapipe_graphs()
        loaded = DualStreamGhostSTGCN.load(
            ckpt_path,
            A_joint=A_j2,
            A_bone=A_b2,
            device=torch.device("cpu"),
        )
        assert not loaded.training, "load 후 eval 모드여야 함"

        # 원본 모델과 예측 일치 확인 (CPU 기준)
        model_cpu = model.cpu().eval()
        jx_cpu = joint_x.cpu()
        bx_cpu = bone_x.cpu()
        with torch.no_grad():
            pred_orig   = model_cpu.predict(jx_cpu, bx_cpu)
            pred_loaded = loaded.predict(jx_cpu, bx_cpu)
        assert torch.equal(pred_orig, pred_loaded), \
            f"로드 후 예측 불일치: {pred_orig} vs {pred_loaded}"
        print("   로드 후 예측 일치 ✓ OK\n")

        # device 재이동
        model = model.to(device)

    # ── [10] 파라미터 수 및 구조 요약 ─────────────────────────────────────
    print("[10] 파라미터 수 요약")
    configs = [
        ("GhostTCN + local_att=True ",  dict(use_ms_tcn=False, use_local_att=True)),
        ("MS-TCN   + local_att=True ",  dict(use_ms_tcn=True,  use_local_att=True)),
        ("GhostTCN + local_att=False",  dict(use_ms_tcn=False, use_local_att=False)),
    ]
    for label, kwargs in configs:
        m = DualStreamGhostSTGCN(
            num_classes=NUM_CLASSES,
            A_joint=A_joint, A_bone=A_bone,
            **kwargs,
        )
        counts = m.count_parameters()
        print(f"   [{label}]")
        print(f"     joint_stream : {counts['joint_stream']:>10,}")
        print(f"     bone_stream  : {counts['bone_stream']:>10,}")
        print(f"     TOTAL        : {counts['total']:>10,}")
    print()

    # ── [11] train / eval 모드 전환 ────────────────────────────────────────
    print("[11] train / eval 모드 전환")
    model.to(device)
    model.train()
    assert model.training
    assert model.joint_stream.training
    assert model.bone_stream.training
    print("   train mode ✓")

    model.eval()
    assert not model.training
    assert not model.joint_stream.training
    assert not model.bone_stream.training
    print("   eval  mode ✓")

    print("\n모든 테스트 통과 ✓")
    sys.exit(0)
