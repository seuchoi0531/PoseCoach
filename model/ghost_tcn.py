"""
model/ghost_tcn.py
==================
Ghost 기반 Temporal Convolution (GhostTCN) — Dual-Stream-Ghost-ST-GCN용.

────────────────────────────────────────────────────────────────
파일 역할 (모듈 구조에서의 위치)
────────────────────────────────────────────────────────────────
  ghost_module.py → graph.py → ghost_gcn.py → [ghost_tcn.py]
                                                     ↓
                                                  block.py → stream.py → model.py

이 파일은 시간(Temporal) 축 처리만 담당합니다.
  - GhostGCN 이후 공간 정보가 집계된 (N, C, T, V) 텐서를 받아
  - T 축 방향으로 슬라이딩하여 동작의 시간적 패턴을 포착합니다.
  - Ghost Module로 FLOP을 절감하면서 다양한 시간 스케일을 처리합니다.

────────────────────────────────────────────────────────────────
핵심 설계 결정
────────────────────────────────────────────────────────────────
[1] V 축 → 배치 병합 방식
    (N, C, T, V) 를 (N·V, C, T) 로 reshape해 Conv1d 적용.
    V개 노드가 같은 시간 커널을 공유 → 파라미터 효율 극대화.
    처리 후 다시 (N, C_out, T', V) 로 복원.

[2] Multi-Scale Temporal Convolution (MS-TCN)
    단일 kernel_size=9 대신 3가지 수용 영역을 병렬로 처리:
      branch_1  : kernel=3  (단기 동작 - 손목 흔들림 등)
      branch_2  : kernel=9  (중기 동작 - 관절 궤적)
      branch_3  : dilated=2 (장기 동작 - 전체 동작 구간)
    3가지 출력을 채널 축으로 concat → 1×1 Ghost로 C_out으로 압축.
    use_ms=False이면 단일 kernel_size=9 GhostTCN으로 fallback.

[3] stride=2 위치 (채널 스케줄과 연동)
    block.py에서 결정되지만, stride=2 시:
      T: 60 → 30 (Block 4, 128ch)
      T: 30 → 15 (Block 7, 256ch)
    stride>1이면 residual shortcut도 동일 stride 적용.

[4] Depthwise Ghost (cheap op) 방향
    1d conv이므로 cheap op 커널은 dw_size (기본 3) 크기의 1D depthwise.
    T 축으로만 슬라이딩 — V 축은 이미 배치로 분리되어 있음.

────────────────────────────────────────────────────────────────
입출력 shape
────────────────────────────────────────────────────────────────
    in  : (N, C_in,  T,  V)
    out : (N, C_out, T', V)   (stride=1이면 T'=T, stride=2이면 T'=T//2)

────────────────────────────────────────────────────────────────
의존성
────────────────────────────────────────────────────────────────
    from model.ghost_module import GhostModule
"""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import List

try:
    from ghost_module import GhostModule    # 직접 실행 시
except ImportError:
    from model.ghost_module import GhostModule  # 패키지로 실행 시


# ─────────────────────────────────────────────────────────────────────────────
# 내부 헬퍼: 단일 Ghost 1D 브랜치
# ─────────────────────────────────────────────────────────────────────────────

class _GhostTCNBranch(nn.Module):
    """
    하나의 시간 커널 크기에 해당하는 Ghost 1D Conv 브랜치.

    (N·V, C_in, T) → primary Ghost conv → cheap depthwise → BN → (N·V, C_out, T')

    dilation=1: GhostModule 그대로 사용 (kernel_size//2 padding → same).
    dilation>1: primary_conv를 직접 dilated Conv1d로 구성해 정확한 same padding 보장.
                cheap_op(depthwise)는 dilation 없이 T' 크기에 맞춰 적용.

    Args:
        in_channels  (int)  : 입력 채널
        out_channels (int)  : 출력 채널
        kernel_size  (int)  : 시간 커널 크기
        stride       (int)  : 시간 stride (1 또는 2)
        dilation     (int)  : dilation rate (기본 1)
        ratio        (int)  : Ghost 압축 비율
        dw_size      (int)  : cheap op 커널 크기
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        dilation: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
    ):
        super().__init__()
        import math as _math

        intrinsic  = _math.ceil(out_channels / ratio)
        ghost_num  = out_channels - intrinsic
        self.out_channels = out_channels
        self.intrinsic    = intrinsic
        self.ghost_num    = ghost_num

        # same-padding for dilated conv: (k-1)*d//2
        pad_primary = (kernel_size - 1) * dilation // 2
        pad_dw      = dw_size // 2

        # ── Primary conv (dilated 지원) ──────────────────────────────────
        self.primary_conv = nn.Sequential(
            nn.Conv1d(
                in_channels, intrinsic,
                kernel_size=kernel_size,
                stride=stride,
                padding=pad_primary,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(intrinsic),
            # relu=False: 외부 BN 후 ReLU 적용
        )

        # ── Cheap depthwise op ───────────────────────────────────────────
        if ghost_num > 0:
            self.cheap_op = nn.Sequential(
                nn.Conv1d(
                    intrinsic, ghost_num,
                    kernel_size=dw_size,
                    stride=1,
                    padding=pad_dw,
                    groups=intrinsic if ghost_num >= intrinsic else 1,
                    bias=False,
                ),
                nn.BatchNorm1d(ghost_num),
            )
        else:
            self.cheap_op = None

        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (N·V, C_in, T)  →  (N·V, C_out, T')"""
        intrinsic_out = self.primary_conv(x)          # (N·V, intrinsic, T')

        if self.cheap_op is not None:
            ghost_out = self.cheap_op(intrinsic_out)  # (N·V, ghost_num, T')
            out = torch.cat([intrinsic_out, ghost_out], dim=1)
        else:
            out = intrinsic_out

        return self.bn(out[:, :self.out_channels])


# ─────────────────────────────────────────────────────────────────────────────
# 1. GhostTCN — Temporal Convolution (Ghost 버전, 단일 스케일)
# ─────────────────────────────────────────────────────────────────────────────

class GhostTCN(nn.Module):
    """
    Ghost 기반 단일 스케일 Temporal Convolution.

    block.py의 GhostSTGCNBlock에서 기본으로 사용.
    단순하고 가벼우며 실시간 추론에 적합.

    처리 흐름:
        (N, C, T, V)
          → reshape (N·V, C, T)
          → Ghost1D conv
          → BN
          → reshape (N, C_out, T', V)
          → ReLU(+ residual)

    Args:
        in_channels  (int)   : 입력 채널
        out_channels (int)   : 출력 채널
        kernel_size  (int)   : 시간 커널 크기 (기본 9)
        stride       (int)   : 시간 stride, 1 또는 2 (기본 1)
        ratio        (int)   : Ghost 압축 비율 s (기본 2)
        dw_size      (int)   : cheap depthwise 커널 크기 (기본 3)
        dropout      (float) : feature dropout 확률 (기본 0.0)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 9,
        stride: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.stride       = stride

        # ── Ghost 1D conv 브랜치 ──────────────────────────────────────────
        self.branch = _GhostTCNBranch(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            dilation=1,
            ratio=ratio,
            dw_size=dw_size,
        )

        # ── 출력 후처리 ───────────────────────────────────────────────────
        self.relu    = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # ── Residual shortcut ─────────────────────────────────────────────
        # stride>1 이거나 채널이 달라지면 1×1 conv로 맞춤
        if stride != 1 or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1,
                    stride=(stride, 1),
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(
            self.branch.primary_conv[0].weight,
            mode="fan_out", nonlinearity="relu",
        )
        if self.branch.cheap_op is not None:
            nn.init.kaiming_normal_(
                self.branch.cheap_op[0].weight,
                mode="fan_out", nonlinearity="relu",
            )
        if isinstance(self.residual, nn.Sequential):
            nn.init.kaiming_normal_(
                self.residual[0].weight,
                mode="fan_out", nonlinearity="relu",
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (N, C_in, T, V)
        Returns:
            out : (N, C_out, T', V)
        """
        N, C, T, V = x.shape
        residual = self.residual(x)       # (N, C_out, T', V)

        # V → 배치 병합 후 1D Ghost conv
        x_ = x.permute(0, 3, 1, 2).contiguous()  # (N, V, C, T)
        x_ = x_.view(N * V, C, T)                 # (N·V, C, T)

        x_ = self.branch(x_)                       # (N·V, C_out, T')
        T_out = x_.shape[-1]

        # 복원: (N·V, C_out, T') → (N, C_out, T', V)
        x_ = x_.view(N, V, self.out_channels, T_out)   # (N, V, C_out, T')
        x_ = x_.permute(0, 2, 3, 1).contiguous()       # (N, C_out, T', V)

        out = self.dropout(x_)
        out = self.relu(out + residual)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 2. MultiScaleGhostTCN — 다중 시간 스케일 TCN (MS-TCN)
# ─────────────────────────────────────────────────────────────────────────────

class MultiScaleGhostTCN(nn.Module):
    """
    다중 시간 수용 영역(Multi-Scale Temporal Convolution).

    3가지 브랜치를 병렬로 처리 후 채널 concat → 1×1 Ghost 압축:

      branch A : kernel=3,         stride (단기 동작 — 손끝 떨림, 빠른 전환)
      branch B : kernel=9,         stride (중기 동작 — 관절 궤적, 기본 스케일)
      branch C : kernel=3, dil=2   stride (장기 맥락 — 전체 동작 구간, 효율적 확장)
                 (실제 수용 영역 = 5)

    concat 후 채널 수 = C_in × 3 → Ghost 1×1으로 C_out 압축.

    stride=2 시 모든 브랜치에 동일하게 적용되어 T 절반으로 다운샘플.

    Args:
        in_channels  (int)   : 입력 채널
        out_channels (int)   : 출력 채널
        stride       (int)   : 시간 stride, 1 또는 2 (기본 1)
        ratio        (int)   : 각 브랜치와 압축 Ghost의 압축 비율 (기본 2)
        dw_size      (int)   : cheap depthwise 커널 크기 (기본 3)
        dropout      (float) : feature dropout 확률 (기본 0.0)

    Note:
        브랜치별 out = in_channels (원본 채널 유지) → concat = 3×in_channels
        → 1×1 Ghost로 out_channels로 변환.
        파라미터 수가 GhostTCN보다 많지만 표현력이 높아
        Block 4, 7 (stride=2 채널 전환 블록)에 적합.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.stride       = stride

        # ── 각 브랜치: in_channels → in_channels (채널 유지) ─────────────
        # concat 후 3 × in_channels → 1×1 Ghost로 압축
        branch_out = in_channels  # 브랜치 개별 출력 채널

        self.branch_short = _GhostTCNBranch(   # 단기: kernel=3
            in_channels=in_channels,
            out_channels=branch_out,
            kernel_size=3,
            stride=stride,
            dilation=1,
            ratio=ratio,
            dw_size=dw_size,
        )
        self.branch_mid = _GhostTCNBranch(     # 중기: kernel=9
            in_channels=in_channels,
            out_channels=branch_out,
            kernel_size=9,
            stride=stride,
            dilation=1,
            ratio=ratio,
            dw_size=dw_size,
        )
        self.branch_long = _GhostTCNBranch(    # 장기: kernel=3, dilation=2
            in_channels=in_channels,
            out_channels=branch_out,
            kernel_size=3,
            stride=stride,
            dilation=2,
            ratio=ratio,
            dw_size=dw_size,
        )

        # ── 채널 압축: 3×branch_out → out_channels ───────────────────────
        # conv_dim="1d" Ghost로 처리 (T축 통합, kernel=1)
        self.fuse = GhostModule(
            in_channels=branch_out * 3,
            out_channels=out_channels,
            kernel_size=1,
            ratio=ratio,
            dw_size=dw_size,
            stride=1,
            relu=False,
            conv_dim="1d",
        )
        self.fuse_bn = nn.BatchNorm1d(out_channels)

        # ── 출력 후처리 ───────────────────────────────────────────────────
        self.relu    = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # ── Residual shortcut ─────────────────────────────────────────────
        if stride != 1 or in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size=1,
                    stride=(stride, 1),
                    bias=False,
                ),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        # 브랜치별 가중치 초기화 (새 _GhostTCNBranch 구조: primary_conv / cheap_op)
        for branch in [self.branch_short, self.branch_mid, self.branch_long]:
            nn.init.kaiming_normal_(
                branch.primary_conv[0].weight,
                mode="fan_out", nonlinearity="relu",
            )
            if branch.cheap_op is not None:
                nn.init.kaiming_normal_(
                    branch.cheap_op[0].weight,
                    mode="fan_out", nonlinearity="relu",
                )

        # fuse Ghost 초기화 (GhostModule 구조 유지)
        nn.init.kaiming_normal_(
            self.fuse.primary_conv[0].weight,
            mode="fan_out", nonlinearity="relu",
        )
        if self.fuse.cheap_op is not None:
            nn.init.kaiming_normal_(
                self.fuse.cheap_op[0].weight,
                mode="fan_out", nonlinearity="relu",
            )

        if isinstance(self.residual, nn.Sequential):
            nn.init.kaiming_normal_(
                self.residual[0].weight,
                mode="fan_out", nonlinearity="relu",
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (N, C_in, T, V)
        Returns:
            out : (N, C_out, T', V)
        """
        N, C, T, V = x.shape
        residual = self.residual(x)       # (N, C_out, T', V)

        # V → 배치 병합
        x_ = x.permute(0, 3, 1, 2).contiguous().view(N * V, C, T)  # (N·V, C, T)

        # 3개 브랜치 병렬 처리
        out_a = self.branch_short(x_)    # (N·V, C_branch, T')
        out_b = self.branch_mid(x_)      # (N·V, C_branch, T')
        out_c = self.branch_long(x_)     # (N·V, C_branch, T')

        T_out = out_a.shape[-1]

        # 채널 concat → 1×1 Ghost 압축
        fused = torch.cat([out_a, out_b, out_c], dim=1)  # (N·V, 3·C_branch, T')
        fused = self.fuse_bn(self.fuse(fused))            # (N·V, C_out, T')

        # 복원: (N·V, C_out, T') → (N, C_out, T', V)
        fused = fused.view(N, V, self.out_channels, T_out)   # (N, V, C_out, T')
        fused = fused.permute(0, 2, 3, 1).contiguous()       # (N, C_out, T', V)

        out = self.dropout(fused)
        out = self.relu(out + residual)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("model/ghost_tcn.py  동작 확인")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    def count_params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    # ── [1] GhostTCN 기본 (stride=1, 채널 유지) ────────────────────────────
    print("[1] GhostTCN  stride=1, 64→64")
    tcn = GhostTCN(64, 64, kernel_size=9, stride=1, ratio=2).to(device)
    x = torch.randn(2, 64, 60, 33).to(device)
    y = tcn(x)
    print(f"   input  : {tuple(x.shape)}")
    print(f"   output : {tuple(y.shape)}")
    assert y.shape == (2, 64, 60, 33)
    assert isinstance(tcn.residual, nn.Identity), "stride=1 동채널: residual=Identity 이어야 함"
    print("   ✓ OK\n")

    # ── [2] GhostTCN stride=1, 채널 확장 ──────────────────────────────────
    print("[2] GhostTCN  stride=1, 64→128")
    tcn2 = GhostTCN(64, 128, kernel_size=9, stride=1, ratio=2).to(device)
    y2 = tcn2(torch.randn(2, 64, 60, 33).to(device))
    print(f"   output : {tuple(y2.shape)}")
    assert y2.shape == (2, 128, 60, 33)
    print("   ✓ OK\n")

    # ── [3] GhostTCN stride=2 (Block 4: T 60→30) ──────────────────────────
    print("[3] GhostTCN  stride=2, 64→128  (T: 60→30)")
    tcn3 = GhostTCN(64, 128, kernel_size=9, stride=2, ratio=2).to(device)
    x3 = torch.randn(2, 64, 60, 33).to(device)
    y3 = tcn3(x3)
    print(f"   input  : {tuple(x3.shape)}")
    print(f"   output : {tuple(y3.shape)}")
    assert y3.shape == (2, 128, 30, 33)
    assert isinstance(tcn3.residual, nn.Sequential), "stride=2: residual=Sequential 이어야 함"
    print("   ✓ OK\n")

    # ── [4] GhostTCN stride=2 (Block 7: T 30→15) ──────────────────────────
    print("[4] GhostTCN  stride=2, 128→256  (T: 30→15)")
    tcn4 = GhostTCN(128, 256, kernel_size=9, stride=2, ratio=2).to(device)
    x4 = torch.randn(2, 128, 30, 33).to(device)
    y4 = tcn4(x4)
    print(f"   input  : {tuple(x4.shape)}")
    print(f"   output : {tuple(y4.shape)}")
    assert y4.shape == (2, 256, 15, 33)
    print("   ✓ OK\n")

    # ── [5] GhostTCN Bone stream (V=35) ───────────────────────────────────
    print("[5] GhostTCN  Bone stream (V=35), 64→64")
    tcn5 = GhostTCN(64, 64, kernel_size=9, stride=1, ratio=2).to(device)
    x5 = torch.randn(2, 64, 60, 35).to(device)
    y5 = tcn5(x5)
    print(f"   input  : {tuple(x5.shape)}")
    print(f"   output : {tuple(y5.shape)}")
    assert y5.shape == (2, 64, 60, 35)
    print("   ✓ OK\n")

    # ── [6] GhostTCN dropout ──────────────────────────────────────────────
    print("[6] GhostTCN  dropout=0.2 (train mode)")
    tcn6 = GhostTCN(64, 64, stride=1, dropout=0.2).to(device)
    tcn6.train()
    y6 = tcn6(torch.randn(2, 64, 60, 33).to(device))
    assert y6.shape == (2, 64, 60, 33)
    print(f"   output : {tuple(y6.shape)}  ✓ OK\n")

    # ── [7] MultiScaleGhostTCN stride=1 ───────────────────────────────────
    print("[7] MultiScaleGhostTCN  stride=1, 64→128")
    ms_tcn = MultiScaleGhostTCN(64, 128, stride=1, ratio=2).to(device)
    x7 = torch.randn(2, 64, 60, 33).to(device)
    y7 = ms_tcn(x7)
    print(f"   input  : {tuple(x7.shape)}")
    print(f"   output : {tuple(y7.shape)}")
    assert y7.shape == (2, 128, 60, 33)
    print("   ✓ OK\n")

    # ── [8] MultiScaleGhostTCN stride=2 (Block 4) ─────────────────────────
    print("[8] MultiScaleGhostTCN  stride=2, 64→128  (T: 60→30)")
    ms_tcn2 = MultiScaleGhostTCN(64, 128, stride=2, ratio=2).to(device)
    x8 = torch.randn(2, 64, 60, 33).to(device)
    y8 = ms_tcn2(x8)
    print(f"   input  : {tuple(x8.shape)}")
    print(f"   output : {tuple(y8.shape)}")
    assert y8.shape == (2, 128, 30, 33)
    print("   ✓ OK\n")

    # ── [9] MultiScaleGhostTCN stride=2 (Block 7) ─────────────────────────
    print("[9] MultiScaleGhostTCN  stride=2, 128→256  (T: 30→15)")
    ms_tcn3 = MultiScaleGhostTCN(128, 256, stride=2, ratio=2).to(device)
    x9 = torch.randn(2, 128, 30, 33).to(device)
    y9 = ms_tcn3(x9)
    print(f"   input  : {tuple(x9.shape)}")
    print(f"   output : {tuple(y9.shape)}")
    assert y9.shape == (2, 256, 15, 33)
    print("   ✓ OK\n")

    # ── [10] 10블록 채널 스케줄 시뮬레이션 ───────────────────────────────
    print("[10] 10-block 채널 스케줄 시뮬레이션  (T=60, V=33)")
    #  Block : (in_ch, out_ch, stride)
    BLOCK_SCHEDULE = [
        (3,   64,  1),  # 1
        (64,  64,  1),  # 2
        (64,  64,  1),  # 3
        (64,  128, 2),  # 4  ← stride=2, T:60→30
        (128, 128, 1),  # 5
        (128, 128, 1),  # 6
        (128, 256, 2),  # 7  ← stride=2, T:30→15
        (256, 256, 1),  # 8
        (256, 256, 1),  # 9
        (256, 256, 1),  # 10
    ]

    x_sim = torch.randn(2, 3, 60, 33).to(device)
    for i, (in_c, out_c, s) in enumerate(BLOCK_SCHEDULE, 1):
        use_ms = s == 2  # stride=2 블록에 MS-TCN 사용
        if use_ms:
            layer = MultiScaleGhostTCN(in_c, out_c, stride=s, ratio=2).to(device)
        else:
            layer = GhostTCN(in_c, out_c, stride=s, ratio=2).to(device)
        x_sim = layer(x_sim)
        T_now = x_sim.shape[2]
        label = "MS-TCN" if use_ms else "GhostTCN"
        print(f"   Block {i:2d} ({label:9s}) : {tuple(x_sim.shape)}")

    assert x_sim.shape == (2, 256, 15, 33), f"최종 shape 오류: {x_sim.shape}"
    print("   ✓ 최종 shape (2, 256, 15, 33)\n")

    # ── [11] 파라미터 수 비교 ─────────────────────────────────────────────
    print("[11] 파라미터 수 비교  (64→128)")
    std_tcn_ref = nn.Sequential(
        nn.Conv1d(64, 128, kernel_size=9, padding=4, bias=False),
        nn.BatchNorm1d(128),
    )
    ghost_tcn_ref  = GhostTCN(64, 128, kernel_size=9, ratio=2)
    ms_tcn_ref     = MultiScaleGhostTCN(64, 128, ratio=2)

    print(f"   Standard TCN (참고)    : {count_params(std_tcn_ref):>10,} params")
    print(f"   GhostTCN    (ratio=2)  : {count_params(ghost_tcn_ref):>10,} params")
    print(f"   MS-GhostTCN (ratio=2)  : {count_params(ms_tcn_ref):>10,} params")

    print("\n모든 테스트 통과 ✓")
    sys.exit(0)
