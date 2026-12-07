"""
model/block.py
==============
Ghost-ST-GCN 잔차 블록 — Dual-Stream-Ghost-ST-GCN용.

────────────────────────────────────────────────────────────────
파일 역할 (모듈 구조에서의 위치)
────────────────────────────────────────────────────────────────
  ghost_module.py → graph.py → ghost_gcn.py → ghost_tcn.py
                                                      ↓
                                               [block.py]
                                                      ↓
                                              stream.py → model.py

이 파일은 ST-GCN의 기본 반복 단위인 잔차 블록을 정의합니다.
  - GhostGCN (공간 집계) + GhostTCN 또는 MultiScaleGhostTCN (시간 모델링)
  - Residual connection 은 각 서브모듈 내부에서 처리
  - stream.py 가 이 블록을 10개 쌓아 백본을 구성

────────────────────────────────────────────────────────────────
블록 구조
────────────────────────────────────────────────────────────────

  x (N, C_in, T, V)
  │
  ├─── GhostGCN ──────────────────── 공간 집계 (V 축)
  │      Adaptive A = A_phys + α·A_global + β·A_local
  │      subset k: A_k @ x → Ghost conv_k → Σ → BN → ReLU(+res)
  │
  ├─── TCN ───────────────────────── 시간 모델링 (T 축)
  │      GhostTCN        : 단일 k=9 브랜치 (Block 1-3, 5-6, 8-10)
  │      MultiScaleGhostTCN : 3-브랜치 병렬 (Block 4, 7 — stride=2)
  │
  └─── out (N, C_out, T', V)

────────────────────────────────────────────────────────────────
10-Block 채널 스케줄 (stream.py 에서 조립)
────────────────────────────────────────────────────────────────
  Block  1-3 :  in=64,   out=64,   stride=1  — GhostTCN
  Block  4   :  in=64,   out=128,  stride=2  — MultiScaleGhostTCN  ← T: 60→30
  Block  5-6 :  in=128,  out=128,  stride=1  — GhostTCN
  Block  7   :  in=128,  out=256,  stride=2  — MultiScaleGhostTCN  ← T: 30→15
  Block  8-10:  in=256,  out=256,  stride=1  — GhostTCN

  use_ms_tcn=True  → MultiScaleGhostTCN (표현력 ↑)
  use_ms_tcn=False → GhostTCN           (속도 ↑, 모바일 최적)

────────────────────────────────────────────────────────────────
의존성
────────────────────────────────────────────────────────────────
  from model.ghost_gcn import GhostGCN
  from model.ghost_tcn import GhostTCN, MultiScaleGhostTCN
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional

try:                                         # 직접 실행 시
    from ghost_gcn import GhostGCN
    from ghost_tcn import GhostTCN, MultiScaleGhostTCN
except ImportError:                          # 패키지로 실행 시
    from model.ghost_gcn import GhostGCN
    from model.ghost_tcn import GhostTCN, MultiScaleGhostTCN


# ─────────────────────────────────────────────────────────────────────────────
# GhostSTGCNBlock
# ─────────────────────────────────────────────────────────────────────────────

class GhostSTGCNBlock(nn.Module):
    """
    Ghost-ST-GCN 잔차 블록 — GhostGCN + TCN 조합.

    한 블록의 흐름:
        x → GhostGCN (공간, BN+ReLU+residual 내장)
          → TCN      (시간, BN+ReLU+residual 내장)
          → out

    residual connection 은 GhostGCN / TCN 각 서브모듈 내부에서 독립적으로 처리
    되므로, 이 블록 자체에는 별도의 skip 연결이 없습니다.
    블록 전체 차원이 바뀌는 경우(채널 확장 or stride=2)에는 각 서브모듈이
    자신의 residual shortcut을 1×1 conv로 자동 보정합니다.

    Args:
        in_channels   (int)    : 입력 채널 C_in
        out_channels  (int)    : 출력 채널 C_out
        A             (Tensor) : Adjacency matrix (K, V, V) — graph.py 생성
        stride        (int)    : 시간 stride; 1(유지) 또는 2(다운샘플). 기본 1.
        gcn_ratio     (int)    : GhostGCN Ghost 압축 비율. 기본 2.
        tcn_ratio     (int)    : TCN Ghost 압축 비율. 기본 2.
        tcn_kernel    (int)    : GhostTCN 시간 커널 크기. 기본 9.
        use_ms_tcn    (bool)   : True → MultiScaleGhostTCN,
                                 False → GhostTCN (기본 False).
                                 stride=2 블록에 True 권장.
        use_local_att (bool)   : GhostGCN의 동적 adjacency 사용 여부. 기본 True.
        gcn_dropout   (float)  : GhostGCN adjacency dropout. 기본 0.0.
        tcn_dropout   (float)  : TCN feature dropout. 기본 0.0.

    Shape:
        in  : (N, C_in,  T,  V)
        out : (N, C_out, T', V)   stride=1 → T'=T, stride=2 → T'=T//2
    """

    def __init__(
        self,
        in_channels:   int,
        out_channels:  int,
        A:             torch.Tensor,
        stride:        int   = 1,
        gcn_ratio:     int   = 2,
        tcn_ratio:     int   = 2,
        tcn_kernel:    int   = 9,
        use_ms_tcn:    bool  = False,
        use_local_att: bool  = True,
        gcn_dropout:   float = 0.0,
        tcn_dropout:   float = 0.0,
    ):
        super().__init__()

        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.stride       = stride
        self.use_ms_tcn   = use_ms_tcn

        # ── GhostGCN : 공간 집계 ─────────────────────────────────────────────
        # GCN은 T와 stride에 영향받지 않음 (V 축만 처리)
        # 채널 in→out 변환은 GCN에서 수행 → TCN은 out→out
        self.gcn = GhostGCN(
            in_channels=in_channels,
            out_channels=out_channels,
            A=A,
            ratio=gcn_ratio,
            use_local_att=use_local_att,
            dropout=gcn_dropout,
        )

        # ── TCN : 시간 모델링 ────────────────────────────────────────────────
        # GCN 출력 채널(out_channels) → out_channels
        # stride 는 여기서만 적용 (T 다운샘플)
        if use_ms_tcn:
            self.tcn: nn.Module = MultiScaleGhostTCN(
                in_channels=out_channels,
                out_channels=out_channels,
                stride=stride,
                ratio=tcn_ratio,
                dropout=tcn_dropout,
            )
        else:
            self.tcn = GhostTCN(
                in_channels=out_channels,
                out_channels=out_channels,
                kernel_size=tcn_kernel,
                stride=stride,
                ratio=tcn_ratio,
                dropout=tcn_dropout,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x   : (N, C_in, T, V)
        Returns:
            out : (N, C_out, T', V)
        """
        x = self.gcn(x)   # (N, C_out, T,  V) — 공간 집계 + 채널 변환
        x = self.tcn(x)   # (N, C_out, T', V) — 시간 모델링 + stride
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 10-Block 스케줄 팩토리
# ─────────────────────────────────────────────────────────────────────────────

def build_block_schedule(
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
) -> nn.ModuleList:
    """
    이전 대화에서 확정된 10-block 채널·stride 스케줄을 생성합니다.

    채널 스케줄:
        Block 1-3  : base_ch=64,       stride=1
        Block 4    : 64→128,           stride=2  ← T 절반
        Block 5-6  : 128,              stride=1
        Block 7    : 128→256,          stride=2  ← T 절반
        Block 8-10 : 256,              stride=1

    Args:
        A             : Adjacency matrix (K, V, V)
        in_channels   : 첫 번째 블록의 입력 채널 (기본 3 — x,y,z 좌표)
        base_channels : 기본 채널 수 (기본 64)
        gcn_ratio     : GhostGCN 압축 비율
        tcn_ratio     : TCN 압축 비율
        tcn_kernel    : GhostTCN 시간 커널
        use_ms_tcn    : stride=2 블록에 MultiScaleGhostTCN 적용 여부
        use_local_att : GhostGCN 동적 adjacency 여부
        gcn_dropout   : GCN adjacency dropout
        tcn_dropout   : TCN feature dropout

    Returns:
        nn.ModuleList of 10 GhostSTGCNBlocks

    Example:
        >>> A_joint, _ = build_mediapipe_graphs()
        >>> blocks = build_block_schedule(A_joint)
        >>> x = torch.randn(2, 3, 60, 33)
        >>> for blk in blocks:
        ...     x = blk(x)
        >>> x.shape  # (2, 256, 15, 33)
    """
    ch = base_channels  # 64

    # (in_ch, out_ch, stride)
    schedule = [
        (in_channels, ch,     1),   # Block 1
        (ch,          ch,     1),   # Block 2
        (ch,          ch,     1),   # Block 3
        (ch,          ch * 2, 2),   # Block 4  ← stride=2, 64→128
        (ch * 2,      ch * 2, 1),   # Block 5
        (ch * 2,      ch * 2, 1),   # Block 6
        (ch * 2,      ch * 4, 2),   # Block 7  ← stride=2, 128→256
        (ch * 4,      ch * 4, 1),   # Block 8
        (ch * 4,      ch * 4, 1),   # Block 9
        (ch * 4,      ch * 4, 1),   # Block 10
    ]

    blocks = nn.ModuleList()
    for in_c, out_c, s in schedule:
        # stride=2 블록에 MS-TCN 적용 (use_ms_tcn=True 시)
        ms = use_ms_tcn and (s == 2)
        blocks.append(
            GhostSTGCNBlock(
                in_channels=in_c,
                out_channels=out_c,
                A=A,
                stride=s,
                gcn_ratio=gcn_ratio,
                tcn_ratio=tcn_ratio,
                tcn_kernel=tcn_kernel,
                use_ms_tcn=ms,
                use_local_att=use_local_att,
                gcn_dropout=gcn_dropout,
                tcn_dropout=tcn_dropout,
            )
        )
    return blocks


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
    print("model/block.py  동작 확인")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    A_joint, A_bone = build_mediapipe_graphs()
    A_joint = A_joint.to(device)
    A_bone  = A_bone.to(device)

    def count_params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    # ── [1] 기본 블록: 동채널, stride=1, GhostTCN ───────────────────────────
    print("[1] GhostSTGCNBlock  64→64, stride=1, GhostTCN")
    blk1 = GhostSTGCNBlock(64, 64, A_joint, stride=1, use_ms_tcn=False).to(device)
    x = torch.randn(2, 64, 60, 33).to(device)
    y = blk1(x)
    print(f"   input  : {tuple(x.shape)}")
    print(f"   output : {tuple(y.shape)}")
    assert y.shape == (2, 64, 60, 33)
    assert isinstance(blk1.tcn, GhostTCN)
    print("   ✓ OK\n")

    # ── [2] 채널 확장 블록: 64→128, stride=2, GhostTCN ─────────────────────
    print("[2] GhostSTGCNBlock  64→128, stride=2, GhostTCN  (Block 4 유사)")
    blk2 = GhostSTGCNBlock(64, 128, A_joint, stride=2, use_ms_tcn=False).to(device)
    x2 = torch.randn(2, 64, 60, 33).to(device)
    y2 = blk2(x2)
    print(f"   input  : {tuple(x2.shape)}")
    print(f"   output : {tuple(y2.shape)}")
    assert y2.shape == (2, 128, 30, 33)
    print("   ✓ OK\n")

    # ── [3] stride=2 + MultiScaleGhostTCN (권장 Block 4) ───────────────────
    print("[3] GhostSTGCNBlock  64→128, stride=2, MS-TCN  (Block 4 권장)")
    blk3 = GhostSTGCNBlock(64, 128, A_joint, stride=2, use_ms_tcn=True).to(device)
    x3 = torch.randn(2, 64, 60, 33).to(device)
    y3 = blk3(x3)
    print(f"   input  : {tuple(x3.shape)}")
    print(f"   output : {tuple(y3.shape)}")
    assert y3.shape == (2, 128, 30, 33)
    assert isinstance(blk3.tcn, MultiScaleGhostTCN)
    print("   ✓ OK\n")

    # ── [4] 128→256, stride=2, MS-TCN (Block 7) ────────────────────────────
    print("[4] GhostSTGCNBlock  128→256, stride=2, MS-TCN  (Block 7)")
    blk4 = GhostSTGCNBlock(128, 256, A_joint, stride=2, use_ms_tcn=True).to(device)
    x4 = torch.randn(2, 128, 30, 33).to(device)
    y4 = blk4(x4)
    print(f"   input  : {tuple(x4.shape)}")
    print(f"   output : {tuple(y4.shape)}")
    assert y4.shape == (2, 256, 15, 33)
    print("   ✓ OK\n")

    # ── [5] Bone stream (V=35) ──────────────────────────────────────────────
    print("[5] GhostSTGCNBlock  Bone stream (V=35), 64→64, stride=1")
    blk5 = GhostSTGCNBlock(64, 64, A_bone, stride=1, use_ms_tcn=False).to(device)
    x5 = torch.randn(2, 64, 60, 35).to(device)
    y5 = blk5(x5)
    print(f"   input  : {tuple(x5.shape)}")
    print(f"   output : {tuple(y5.shape)}")
    assert y5.shape == (2, 64, 60, 35)
    print("   ✓ OK\n")

    # ── [6] local_att=False (경량 모드) ────────────────────────────────────
    print("[6] GhostSTGCNBlock  local_att=False (경량 모드)")
    blk6 = GhostSTGCNBlock(
        64, 64, A_joint, stride=1,
        use_local_att=False,
    ).to(device)
    y6 = blk6(torch.randn(2, 64, 60, 33).to(device))
    assert y6.shape == (2, 64, 60, 33)
    print(f"   output : {tuple(y6.shape)}  ✓ OK\n")

    # ── [7] dropout 포함 (훈련 모드) ───────────────────────────────────────
    print("[7] GhostSTGCNBlock  gcn_dropout=0.1, tcn_dropout=0.2 (train)")
    blk7 = GhostSTGCNBlock(
        64, 64, A_joint, stride=1,
        gcn_dropout=0.1, tcn_dropout=0.2,
    ).to(device)
    blk7.train()
    y7 = blk7(torch.randn(2, 64, 60, 33).to(device))
    assert y7.shape == (2, 64, 60, 33)
    print(f"   output : {tuple(y7.shape)}  ✓ OK\n")

    # ── [8] build_block_schedule: GhostTCN 전용 ────────────────────────────
    print("[8] build_block_schedule  use_ms_tcn=False (전체 GhostTCN)")
    blocks_ghost = build_block_schedule(
        A_joint,
        in_channels=3,
        use_ms_tcn=False,
        use_local_att=True,
    ).to(device)
    x_sim = torch.randn(2, 3, 60, 33).to(device)
    for i, blk in enumerate(blocks_ghost, 1):
        x_sim = blk(x_sim)
        print(f"   Block {i:2d} ({blk.out_channels}ch, s={blk.stride},"
              f" {'MS-TCN' if blk.use_ms_tcn else 'GhostTCN':9s})"
              f" → {tuple(x_sim.shape)}")
    assert x_sim.shape == (2, 256, 15, 33)
    print("   ✓ 최종 shape (2, 256, 15, 33)\n")

    # ── [9] build_block_schedule: MS-TCN (stride=2 블록) ───────────────────
    print("[9] build_block_schedule  use_ms_tcn=True (stride=2 → MS-TCN)")
    blocks_ms = build_block_schedule(
        A_joint,
        in_channels=3,
        use_ms_tcn=True,
        use_local_att=True,
    ).to(device)
    x_sim2 = torch.randn(2, 3, 60, 33).to(device)
    for i, blk in enumerate(blocks_ms, 1):
        x_sim2 = blk(x_sim2)
        tcn_type = "MS-TCN  " if blk.use_ms_tcn else "GhostTCN"
        print(f"   Block {i:2d} ({blk.out_channels}ch, s={blk.stride},"
              f" {tcn_type}) → {tuple(x_sim2.shape)}")
    assert x_sim2.shape == (2, 256, 15, 33)
    print("   ✓ 최종 shape (2, 256, 15, 33)\n")

    # ── [10] 파라미터 수 비교 ──────────────────────────────────────────────
    print("[10] 파라미터 수 비교")

    blk_ghost = GhostSTGCNBlock(
        64, 64, A_joint,
        use_ms_tcn=False, use_local_att=True,
    ).to(device)
    blk_ms = GhostSTGCNBlock(
        64, 64, A_joint,
        use_ms_tcn=True, use_local_att=True,
    ).to(device)
    blk_light = GhostSTGCNBlock(
        64, 64, A_joint,
        use_ms_tcn=False, use_local_att=False,
    ).to(device)

    total_ghost = sum(count_params(b) for b in blocks_ghost)
    total_ms    = sum(count_params(b) for b in blocks_ms)

    print(f"   단일 블록 (GhostTCN, local_att=True ) : {count_params(blk_ghost):>10,} params")
    print(f"   단일 블록 (MS-TCN,   local_att=True ) : {count_params(blk_ms):>10,} params")
    print(f"   단일 블록 (GhostTCN, local_att=False) : {count_params(blk_light):>10,} params")
    print(f"   10블록 합계 (GhostTCN, use_ms=False)  : {total_ghost:>10,} params")
    print(f"   10블록 합계 (MS-TCN,   use_ms=True)   : {total_ms:>10,} params")

    # ── [11] train / eval 모드 전환 ────────────────────────────────────────
    print("\n[11] train / eval 모드 전환 확인")
    blk_test = GhostSTGCNBlock(64, 64, A_joint).to(device)

    blk_test.train()
    assert blk_test.training
    _ = blk_test(torch.randn(2, 64, 60, 33).to(device))
    print("   train mode ✓")

    blk_test.eval()
    assert not blk_test.training
    with torch.no_grad():
        _ = blk_test(torch.randn(2, 64, 60, 33).to(device))
    print("   eval  mode ✓")

    print("\n모든 테스트 통과 ✓")
    sys.exit(0)
