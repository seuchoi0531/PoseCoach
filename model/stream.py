"""
model/stream.py
===============
Ghost-ST-GCN 단일 스트림 백본 — Dual-Stream-Ghost-ST-GCN용.

────────────────────────────────────────────────────────────────
파일 역할 (모듈 구조에서의 위치)
────────────────────────────────────────────────────────────────
  ghost_module.py → graph.py → ghost_gcn.py → ghost_tcn.py → block.py
                                                                    ↓
                                                             [stream.py]
                                                                    ↓
                                                               model.py

이 파일은 하나의 스트림(Joint 또는 Bone)을 구성합니다.
  - block.py 의 build_block_schedule() 로 10개 블록 생성
  - 입력 정규화(BN) → 10 blocks → GAP → Dropout → FC 분류 헤드
  - model.py 에서 Joint stream + Bone stream 두 개를 조합

────────────────────────────────────────────────────────────────
스트림 구조
────────────────────────────────────────────────────────────────

  x (N, C_in, T, V)
  │
  ├─ data_bn   : BatchNorm1d(C_in × V)  — 입력 정규화
  │              reshape → (N, C_in, T, V) 복원
  │
  ├─ blocks[0]  : GhostSTGCNBlock  64ch,  stride=1  (Block 1)
  ├─ blocks[1]  : GhostSTGCNBlock  64ch,  stride=1  (Block 2)
  ├─ blocks[2]  : GhostSTGCNBlock  64ch,  stride=1  (Block 3)
  ├─ blocks[3]  : GhostSTGCNBlock  128ch, stride=2  (Block 4)  T: 60→30
  ├─ blocks[4]  : GhostSTGCNBlock  128ch, stride=1  (Block 5)
  ├─ blocks[5]  : GhostSTGCNBlock  128ch, stride=1  (Block 6)
  ├─ blocks[6]  : GhostSTGCNBlock  256ch, stride=2  (Block 7)  T: 30→15
  ├─ blocks[7]  : GhostSTGCNBlock  256ch, stride=1  (Block 8)
  ├─ blocks[8]  : GhostSTGCNBlock  256ch, stride=1  (Block 9)
  ├─ blocks[9]  : GhostSTGCNBlock  256ch, stride=1  (Block 10)
  │
  ├─ gap        : AdaptiveAvgPool2d(1)   (N, 256, T', V) → (N, 256)
  ├─ drop       : Dropout(p)
  └─ fc         : Linear(256, num_classes) → logits (N, num_classes)

────────────────────────────────────────────────────────────────
입출력
────────────────────────────────────────────────────────────────
  Joint stream:
    in  (N, 3, T=60, V=33)  →  logits (N, num_classes),  feat (N, 256)
  Bone stream:
    in  (N, 3, T=60, V=35)  →  logits (N, num_classes),  feat (N, 256)

────────────────────────────────────────────────────────────────
입력 정규화 — data_bn 설계
────────────────────────────────────────────────────────────────
  ST-GCN 원 논문의 방식을 따릅니다.
  (N, C, T, V) → (N, T, V, C) → (N·T, C·V) → BN1d(C·V)
  → 복원 → (N, C, T, V)

  C·V 개 채널을 한꺼번에 정규화하므로 joint 위치·채널 전반의
  스케일을 고르게 맞춤. 첫 블록 GCN 수렴을 안정화.

────────────────────────────────────────────────────────────────
의존성
────────────────────────────────────────────────────────────────
  from model.block import build_block_schedule
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

try:                                             # 직접 실행 시
    from block import build_block_schedule
except ImportError:                              # 패키지로 실행 시
    from model.block import build_block_schedule


# ─────────────────────────────────────────────────────────────────────────────
# GhostSTGCNStream
# ─────────────────────────────────────────────────────────────────────────────

class GhostSTGCNStream(nn.Module):
    """
    Ghost-ST-GCN 단일 스트림 백본.

    Joint stream 또는 Bone stream 하나를 담당.
    10개 GhostSTGCNBlock 쌓기 + 분류 헤드(GAP → Dropout → FC).

    Args:
        num_classes   (int)   : 분류 클래스 수
        A             (Tensor): Adjacency matrix (K, V, V) — graph.py 생성
        in_channels   (int)   : 입력 feature 채널 (기본 3 — x,y,z)
        base_channels (int)   : 첫 블록 출력 채널 (기본 64)
        gcn_ratio     (int)   : GhostGCN Ghost 압축 비율 (기본 2)
        tcn_ratio     (int)   : TCN Ghost 압축 비율 (기본 2)
        tcn_kernel    (int)   : GhostTCN 시간 커널 크기 (기본 9)
        use_ms_tcn    (bool)  : stride=2 블록에 MultiScaleGhostTCN 적용 (기본 False)
        use_local_att (bool)  : GhostGCN 동적 adjacency 사용 (기본 True)
        gcn_dropout   (float) : GCN adjacency dropout (기본 0.0)
        tcn_dropout   (float) : TCN feature dropout (기본 0.0)
        head_dropout  (float) : 분류 헤드 앞 Dropout (기본 0.5)

    Forward:
        x      : (N, C_in, T, V)
        returns: logits (N, num_classes),  feat (N, 256)
                 feat 은 model.py 에서 knowledge distillation 이나
                 dual-stream score fusion 에 활용.
    """

    def __init__(
        self,
        num_classes:   int,
        A:             torch.Tensor,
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

        self.in_channels   = in_channels
        self.num_classes   = num_classes
        self.base_channels = base_channels
        # 최종 채널 수: base × 4 (64→128→256)
        self.feat_dim = base_channels * 4   # 256

        # V: adjacency 에서 자동 추출 (Joint=33, Bone=35)
        V = A.shape[1]
        self.num_nodes = V

        # ── 입력 정규화 ───────────────────────────────────────────────────────
        # ST-GCN 원 논문 방식: BN1d(C × V) 로 전체 joint·채널을 일괄 정규화
        self.data_bn = nn.BatchNorm1d(in_channels * V)

        # ── 10-Block 백본 ─────────────────────────────────────────────────────
        self.blocks = build_block_schedule(
            A=A,
            in_channels=in_channels,
            base_channels=base_channels,
            gcn_ratio=gcn_ratio,
            tcn_ratio=tcn_ratio,
            tcn_kernel=tcn_kernel,
            use_ms_tcn=use_ms_tcn,
            use_local_att=use_local_att,
            gcn_dropout=gcn_dropout,
            tcn_dropout=tcn_dropout,
        )

        # ── 분류 헤드 ─────────────────────────────────────────────────────────
        # GAP: (N, 256, T', V) → (N, 256, 1, 1) → (N, 256)
        self.gap  = nn.AdaptiveAvgPool2d(1)
        self.drop = nn.Dropout(head_dropout)
        self.fc   = nn.Linear(self.feat_dim, num_classes)

        self._init_weights()

    # ── Weight init ───────────────────────────────────────────────────────────

    def _init_weights(self):
        # FC: He (fanin 방향)
        nn.init.kaiming_normal_(self.fc.weight, mode="fan_in", nonlinearity="linear")
        nn.init.zeros_(self.fc.bias)
        # data_bn: 기본 BN 초기값 (weight=1, bias=0) — 이미 default지만 명시
        nn.init.ones_(self.data_bn.weight)
        nn.init.zeros_(self.data_bn.bias)

    # ── 입력 정규화 헬퍼 ──────────────────────────────────────────────────────

    def _apply_data_bn(self, x: torch.Tensor) -> torch.Tensor:
        """
        ST-GCN 원 논문 방식의 입력 배치 정규화.

        (N, C, T, V)
          → permute → (N, T, V, C)
          → view    → (N, T, C·V)  [T를 배치처럼 취급]
          → view    → (N·T, C·V)
          → BN1d(C·V)
          → view    → (N, T, C·V)
          → view    → (N, T, V, C)
          → permute → (N, C, T, V)
        """
        N, C, T, V = x.shape
        # (N, C, T, V) → (N, T, V, C) → (N·T, V·C)
        x = x.permute(0, 2, 3, 1).contiguous()   # (N, T, V, C)
        x = x.view(N * T, V * C)                  # (N·T, V·C)
        x = self.data_bn(x)                        # BN1d
        # 복원: (N·T, V·C) → (N, T, V, C) → (N, C, T, V)
        x = x.view(N, T, V, C)
        x = x.permute(0, 3, 1, 2).contiguous()   # (N, C, T, V)
        return x

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x : (N, C_in, T, V)

        Returns:
            logits : (N, num_classes)  — 분류 점수 (softmax 이전)
            feat   : (N, feat_dim)     — GAP 후 Dropout 이전 feature
                     model.py 에서 score fusion / distillation 에 사용
        """
        # 1) 입력 정규화
        x = self._apply_data_bn(x)           # (N, C, T, V)

        # 2) 10-Block 백본
        for blk in self.blocks:
            x = blk(x)                       # 최종: (N, 256, T'=15, V)

        # 3) Global Average Pooling: (N, 256, T', V) → (N, 256)
        x = self.gap(x)                      # (N, 256, 1, 1)
        feat = x.view(x.size(0), -1)         # (N, 256)

        # 4) Dropout + FC
        out = self.drop(feat)
        logits = self.fc(out)                # (N, num_classes)

        return logits, feat


# ─────────────────────────────────────────────────────────────────────────────
# 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    try:
        from graph import build_mediapipe_graphs
    except ImportError:
        from model.graph import build_mediapipe_graphs

    print("=" * 60)
    print("model/stream.py  동작 확인")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    NUM_CLASSES = 10
    A_joint, A_bone = build_mediapipe_graphs()
    A_joint = A_joint.to(device)
    A_bone  = A_bone.to(device)

    def count_params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    # ── [1] Joint stream 기본 forward ──────────────────────────────────────
    print("[1] Joint stream  (V=33, T=60, GhostTCN)")
    stream_j = GhostSTGCNStream(
        num_classes=NUM_CLASSES,
        A=A_joint,
        in_channels=3,
        use_ms_tcn=False,
        use_local_att=True,
    ).to(device)

    x_j = torch.randn(2, 3, 60, 33).to(device)
    logits_j, feat_j = stream_j(x_j)

    print(f"   input   : {tuple(x_j.shape)}")
    print(f"   logits  : {tuple(logits_j.shape)}")
    print(f"   feat    : {tuple(feat_j.shape)}")
    assert logits_j.shape == (2, NUM_CLASSES), f"logits shape 오류: {logits_j.shape}"
    assert feat_j.shape   == (2, 256),         f"feat shape 오류: {feat_j.shape}"
    print("   ✓ OK\n")

    # ── [2] Bone stream 기본 forward ───────────────────────────────────────
    print("[2] Bone stream  (V=35, T=60, GhostTCN)")
    stream_b = GhostSTGCNStream(
        num_classes=NUM_CLASSES,
        A=A_bone,
        in_channels=3,
        use_ms_tcn=False,
        use_local_att=True,
    ).to(device)

    x_b = torch.randn(2, 3, 60, 35).to(device)
    logits_b, feat_b = stream_b(x_b)

    print(f"   input   : {tuple(x_b.shape)}")
    print(f"   logits  : {tuple(logits_b.shape)}")
    print(f"   feat    : {tuple(feat_b.shape)}")
    assert logits_b.shape == (2, NUM_CLASSES)
    assert feat_b.shape   == (2, 256)
    print("   ✓ OK\n")

    # ── [3] MS-TCN 모드 (stride=2 블록에 MultiScale 적용) ──────────────────
    print("[3] Joint stream  use_ms_tcn=True  (Block 4, 7 → MS-TCN)")
    stream_ms = GhostSTGCNStream(
        num_classes=NUM_CLASSES,
        A=A_joint,
        use_ms_tcn=True,
        use_local_att=True,
    ).to(device)

    logits_ms, feat_ms = stream_ms(torch.randn(2, 3, 60, 33).to(device))
    assert logits_ms.shape == (2, NUM_CLASSES)
    assert feat_ms.shape   == (2, 256)
    print(f"   logits  : {tuple(logits_ms.shape)}  ✓ OK\n")

    # ── [4] 경량 모드: local_att=False ─────────────────────────────────────
    print("[4] Joint stream  use_local_att=False  (경량 모드)")
    stream_light = GhostSTGCNStream(
        num_classes=NUM_CLASSES,
        A=A_joint,
        use_local_att=False,
    ).to(device)

    logits_l, feat_l = stream_light(torch.randn(2, 3, 60, 33).to(device))
    assert logits_l.shape == (2, NUM_CLASSES)
    print(f"   logits  : {tuple(logits_l.shape)}  ✓ OK\n")

    # ── [5] 다양한 배치 크기 ───────────────────────────────────────────────
    print("[5] 배치 크기 다양성 확인  (N=1, 4, 8)")
    for N in [1, 4, 8]:
        x_ = torch.randn(N, 3, 60, 33).to(device)
        logits_, feat_ = stream_j(x_)
        assert logits_.shape == (N, NUM_CLASSES)
        assert feat_.shape   == (N, 256)
        print(f"   N={N:2d}  logits={tuple(logits_.shape)}  feat={tuple(feat_.shape)}  ✓")
    print()

    # ── [6] 다양한 클래스 수 ───────────────────────────────────────────────
    print("[6] 다양한 num_classes 확인")
    for nc in [5, 10, 20]:
        s = GhostSTGCNStream(num_classes=nc, A=A_joint).to(device)
        lg, _ = s(torch.randn(2, 3, 60, 33).to(device))
        assert lg.shape == (2, nc)
        print(f"   num_classes={nc:2d}  logits={tuple(lg.shape)}  ✓")
    print()

    # ── [7] train / eval 모드 전환 ─────────────────────────────────────────
    print("[7] train / eval 모드 전환")
    stream_j.train()
    assert stream_j.training
    _ = stream_j(torch.randn(2, 3, 60, 33).to(device))
    print("   train mode ✓")

    stream_j.eval()
    assert not stream_j.training
    with torch.no_grad():
        _ = stream_j(torch.randn(2, 3, 60, 33).to(device))
    print("   eval  mode ✓\n")

    # ── [8] data_bn 형상 검증 ──────────────────────────────────────────────
    print("[8] data_bn 입출력 형상 검증")
    x_bn = torch.randn(2, 3, 60, 33).to(device)
    x_after = stream_j._apply_data_bn(x_bn)
    assert x_after.shape == x_bn.shape, f"data_bn shape 오류: {x_after.shape}"
    print(f"   input → BN → output : {tuple(x_bn.shape)} → {tuple(x_after.shape)}  ✓\n")

    # ── [9] 중간 feature (feat) 검증 ──────────────────────────────────────
    print("[9] feat 벡터 값 범위 확인 (Dropout 이전)")
    stream_j.eval()
    with torch.no_grad():
        _, feat_eval = stream_j(torch.randn(4, 3, 60, 33).to(device))
    print(f"   feat mean  : {feat_eval.mean().item():.4f}")
    print(f"   feat std   : {feat_eval.std().item():.4f}")
    print(f"   feat shape : {tuple(feat_eval.shape)}  ✓\n")

    # ── [10] 파라미터 수 및 구조 요약 ─────────────────────────────────────
    print("[10] 파라미터 수 요약")
    stream_ghost = GhostSTGCNStream(
        num_classes=NUM_CLASSES, A=A_joint,
        use_ms_tcn=False, use_local_att=True,
    )
    stream_ms2 = GhostSTGCNStream(
        num_classes=NUM_CLASSES, A=A_joint,
        use_ms_tcn=True, use_local_att=True,
    )
    stream_lite = GhostSTGCNStream(
        num_classes=NUM_CLASSES, A=A_joint,
        use_ms_tcn=False, use_local_att=False,
    )

    def param_breakdown(s: GhostSTGCNStream, name: str):
        total   = count_params(s)
        bn_p    = count_params(s.data_bn)
        block_p = count_params(s.blocks)
        head_p  = count_params(s.fc)
        print(f"   [{name}]")
        print(f"     data_bn  : {bn_p:>10,}")
        print(f"     blocks   : {block_p:>10,}")
        print(f"     fc head  : {head_p:>10,}")
        print(f"     TOTAL    : {total:>10,}")

    param_breakdown(stream_ghost, "GhostTCN + local_att=True ")
    param_breakdown(stream_ms2,   "MS-TCN   + local_att=True ")
    param_breakdown(stream_lite,  "GhostTCN + local_att=False")

    print("\n모든 테스트 통과 ✓")
    sys.exit(0)
