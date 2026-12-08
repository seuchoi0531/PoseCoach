"""
model/ghost_module.py
=====================
Ghost Module for Dual-Stream-Ghost-ST-GCN
------------------------------------------
GhostNet 논문(Han et al., 2020)의 Ghost Module을 ST-GCN 구조에 맞게 구현.

핵심 원리:
  1. Primary conv : 전체 출력 채널의 1/s 만큼만 표준 conv로 생성 (intrinsic feature maps)
  2. Cheap ops    : 각 intrinsic map에 depthwise conv를 적용해 나머지 채널(ghost maps) 생성
  3. Concat       : intrinsic + ghost → 원래 출력 채널 수와 동일

FLOP 절감:
  표준 conv 대비 약 1/s 수준의 FLOP으로 동일한 출력 shape 생성
  예) s=2 → ~50% 절감, s=4 → ~75% 절감

사용 위치:
  - GhostGCN  : Spatial graph convolution (V 축 집계)
  - GhostTCN  : Temporal convolution     (T 축 슬라이딩)

입력 텐서 shape 규약:
  Joint stream : (N, C, T, V)  — N=batch, C=채널, T=시간, V=33 joints
  Bone  stream : (N, C, T, V)  — V=32 bones
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ─────────────────────────────────────────────────────────────────────────────
# 1. GhostModule — 핵심 빌딩 블록
# ─────────────────────────────────────────────────────────────────────────────

class GhostModule(nn.Module):
    """
    Ghost Module (1-D / 2-D 범용).

    Args:
        in_channels  (int)  : 입력 채널 수
        out_channels (int)  : 출력 채널 수 (= intrinsic + ghost)
        kernel_size  (int)  : primary conv의 커널 크기 (기본 1)
        ratio        (int)  : 압축 비율 s; intrinsic = ceil(out / s) (기본 2)
        dw_size      (int)  : cheap depthwise conv의 커널 크기 (기본 3)
        stride       (int)  : primary conv의 stride (기본 1)
        relu         (bool) : 출력에 ReLU 적용 여부 (기본 True)
        conv_dim     (str)  : '1d' — TCN용 / '2d' — GCN spatial용 (기본 '1d')

    Forward:
        x : (N, C_in, L)        when conv_dim='1d'
            (N, C_in, H, W)     when conv_dim='2d'
        → out : (N, out_channels, ...)  (same spatial size unless stride>1)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 1,
        ratio: int = 2,
        dw_size: int = 3,
        stride: int = 1,
        relu: bool = True,
        conv_dim: str = "1d",
    ):
        super().__init__()

        # intrinsic feature map 수 (≥1, ≤out_channels)
        self.intrinsic = math.ceil(out_channels / ratio)
        self.ghost_num = out_channels - self.intrinsic  # cheap op으로 생성할 수
        self.out_channels = out_channels
        self.conv_dim = conv_dim

        # ── Primary conv (intrinsic feature maps 생성) ──────────────────────
        if conv_dim == "2d":
            Conv = nn.Conv2d
            dw_groups = self.intrinsic
            primary_padding = kernel_size // 2
            dw_padding = dw_size // 2
        else:  # '1d'
            Conv = nn.Conv1d
            dw_groups = self.intrinsic
            primary_padding = kernel_size // 2
            dw_padding = dw_size // 2

        self.primary_conv = nn.Sequential(
            Conv(
                in_channels,
                self.intrinsic,
                kernel_size=kernel_size,
                stride=stride,
                padding=primary_padding,
                bias=False,
            ),
            nn.BatchNorm2d(self.intrinsic) if conv_dim == "2d" else nn.BatchNorm1d(self.intrinsic),
            nn.ReLU(inplace=True) if relu else nn.Identity(),
        )

        # ── Cheap depthwise op (ghost maps 생성) ────────────────────────────
        # ghost_num == 0 이면 cheap op 불필요 (ratio=1 극단 케이스)
        if self.ghost_num > 0:
            self.cheap_op = nn.Sequential(
                Conv(
                    self.intrinsic,
                    self.ghost_num,
                    kernel_size=dw_size,
                    stride=1,
                    padding=dw_padding,
                    groups=dw_groups if self.ghost_num >= dw_groups else 1,
                    bias=False,
                ),
                nn.BatchNorm2d(self.ghost_num) if conv_dim == "2d" else nn.BatchNorm1d(self.ghost_num),
                nn.ReLU(inplace=True) if relu else nn.Identity(),
            )
        else:
            self.cheap_op = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        intrinsic = self.primary_conv(x)          # (N, intrinsic, ...)

        if self.cheap_op is not None:
            ghost = self.cheap_op(intrinsic)      # (N, ghost_num, ...)
            out = torch.cat([intrinsic, ghost], dim=1)  # (N, out_channels, ...)
        else:
            out = intrinsic

        # 채널 수가 정확히 맞지 않을 경우 슬라이스 (ceil 반올림 보정)
        return out[:, : self.out_channels, ...]


# ─────────────────────────────────────────────────────────────────────────────
# 2. GhostGCN — Spatial Graph Convolution (Ghost 버전)
# ─────────────────────────────────────────────────────────────────────────────

class GhostGCN(nn.Module):
    """
    Ghost 기반 Spatial Graph Convolution.

    ST-GCN의 graph conv를 Ghost Module로 대체:
        x' = Σ_k  A_k · x · W_k   (standard)
      → x' = Σ_k  A_k · Ghost(x, W_k)  (Ghost 적용)

    입력  x : (N, C_in, T, V)
    출력    : (N, C_out, T, V)

    Args:
        in_channels  (int)        : 입력 채널
        out_channels (int)        : 출력 채널
        A            (Tensor)     : adjacency matrix (K, V, V) — learnable 포함
        ratio        (int)        : Ghost 압축 비율
        dw_size      (int)        : cheap op 커널 크기
        dropout      (float)      : feature dropout 확률
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        ratio: int = 2,
        dw_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.K = A.shape[0]          # partition 수 (보통 3: self / centripetal / centrifugal)
        self.register_buffer("A", A) # (K, V, V)

        # Adaptive learnable adjacency (AGCN 방식)
        self.A_adapt = nn.Parameter(torch.zeros_like(A))

        # Ghost conv : (N, C_in, T, V) → reshape to 2d → (N, C_in·K, T, V) → Ghost2d
        # 실제로는 partition별로 선형 변환 후 그래프 집계
        self.ghost = GhostModule(
            in_channels,
            out_channels * self.K,
            kernel_size=1,
            ratio=ratio,
            dw_size=dw_size,
            relu=False,
            conv_dim="2d",
        )

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # 채널 수가 다를 때 residual 맞춤용
        self.residual_conv = (
            nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            if in_channels != out_channels
            else nn.Identity()
        )

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(
            self.ghost.primary_conv[0].weight, mode="fan_out", nonlinearity="relu"
        )
        if self.ghost.cheap_op is not None:
            nn.init.kaiming_normal_(
                self.ghost.cheap_op[0].weight, mode="fan_out", nonlinearity="relu"
            )
        nn.init.zeros_(self.A_adapt)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (N, C, T, V)
        """
        N, C, T, V = x.shape
        residual = self.residual_conv(x)

        # Ghost conv → (N, C_out·K, T, V)
        feat = self.ghost(x)
        feat = feat.view(N, self.K, self.ghost.out_channels // self.K, T, V)
        # feat : (N, K, C_out, T, V)

        # Adaptive adjacency
        A = self.A + self.A_adapt  # (K, V, V)

        # 그래프 집계: Σ_k  A_k @ feat_k  over V
        # feat_k : (N, C_out, T, V)  →  A_k(V,V) 오른쪽 곱
        out = torch.einsum("nkctv,kvw->nctw", feat, A)  # (N, C_out, T, V)

        out = self.bn(out)
        out = self.dropout(out)
        out = self.relu(out + residual)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. GhostTCN — Temporal Convolution (Ghost 버전)
# ─────────────────────────────────────────────────────────────────────────────

class GhostTCN(nn.Module):
    """
    Ghost 기반 Temporal Convolution.

    (N, C, T, V) 입력에서 T 축 방향으로 커널을 슬라이딩하며
    시간적 의존성을 포착. Ghost Module로 FLOP 절감.

    Args:
        in_channels  (int)  : 입력 채널
        out_channels (int)  : 출력 채널
        kernel_size  (int)  : 시간 커널 크기 (기본 9)
        stride       (int)  : 시간 축 stride — 2이면 T를 절반으로 다운샘플 (기본 1)
        ratio        (int)  : Ghost 압축 비율 (기본 2)
        dw_size      (int)  : cheap op 커널 크기 (기본 3)
        dropout      (float): dropout 확률 (기본 0.0)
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
        padding = (kernel_size - 1) // 2  # same padding for T axis

        # (N, C, T, V) → reshape to (N*V, C, T) → 1d Ghost → reshape back
        self.ghost = GhostModule(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            ratio=ratio,
            dw_size=dw_size,
            stride=stride,
            relu=False,
            conv_dim="1d",
        )
        # padding은 GhostModule 내부에서 처리되지만
        # stride>1 시 T 크기 변화를 맞추기 위해 명시적 패딩 보존
        self._padding = padding
        self._stride = stride

        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # residual shortcut
        if stride > 1 or in_channels != out_channels:
            self.residual_conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1), bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual_conv = nn.Identity()

        self._init_weights()

    def _init_weights(self):
        nn.init.kaiming_normal_(
            self.ghost.primary_conv[0].weight, mode="fan_out", nonlinearity="relu"
        )
        if self.ghost.cheap_op is not None:
            nn.init.kaiming_normal_(
                self.ghost.cheap_op[0].weight, mode="fan_out", nonlinearity="relu"
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (N, C, T, V)
        """
        N, C, T, V = x.shape
        residual = self.residual_conv(x)

        # V 축을 배치로 병합해 1D conv 적용
        x_ = x.permute(0, 3, 1, 2).contiguous().view(N * V, C, T)  # (N*V, C, T)
        x_ = self.ghost(x_)                                          # (N*V, C_out, T')
        T_out = x_.shape[-1]
        x_ = x_.view(N, V, -1, T_out).permute(0, 2, 3, 1)          # (N, C_out, T', V)

        out = self.bn(x_)
        out = self.dropout(out)
        out = self.relu(out + residual)
        return out


# ─────────────────────────────────────────────────────────────────────────────
# 4. GhostSTGCNBlock — 하나의 잔차 블록 (GCN + TCN)
# ─────────────────────────────────────────────────────────────────────────────

class GhostSTGCNBlock(nn.Module):
    """
    Ghost-ST-GCN 기본 블록.

    구조:
        x → GhostGCN → GhostTCN → BN → ReLU → (+ residual) → out

    Args:
        in_channels  (int)   : 입력 채널
        out_channels (int)   : 출력 채널
        A            (Tensor): adjacency (K, V, V)
        stride       (int)   : TCN의 시간 stride (기본 1)
        gcn_ratio    (int)   : GhostGCN 압축 비율 (기본 2)
        tcn_ratio    (int)   : GhostTCN 압축 비율 (기본 2)
        tcn_kernel   (int)   : TCN 시간 커널 크기 (기본 9)
        dropout      (float) : dropout 확률 (기본 0.0)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        stride: int = 1,
        gcn_ratio: int = 2,
        tcn_ratio: int = 2,
        tcn_kernel: int = 9,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.gcn = GhostGCN(
            in_channels,
            out_channels,
            A,
            ratio=gcn_ratio,
            dropout=dropout,
        )
        self.tcn = GhostTCN(
            out_channels,
            out_channels,
            kernel_size=tcn_kernel,
            stride=stride,
            ratio=tcn_ratio,
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (N, C, T, V)"""
        x = self.gcn(x)
        x = self.tcn(x)
        return x


# ─────────────────────────────────────────────────────────────────────────────
# 5. 간단한 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import time

    print("=" * 60)
    print("Ghost Module 동작 확인")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── GhostModule 1d (TCN 내부용) ────────────────────────────────────────
    print("[GhostModule 1d]")
    gm1d = GhostModule(64, 128, kernel_size=9, ratio=2, dw_size=3, conv_dim="1d").to(device)
    x1d = torch.randn(4, 64, 60).to(device)       # (N*V, C, T)
    y1d = gm1d(x1d)
    print(f"  input : {tuple(x1d.shape)}")
    print(f"  output: {tuple(y1d.shape)}")
    assert y1d.shape == (4, 128, 60), "shape mismatch"
    print("  ✓ OK\n")

    # ── GhostModule 2d (GCN 내부용) ────────────────────────────────────────
    print("[GhostModule 2d]")
    gm2d = GhostModule(64, 128, kernel_size=1, ratio=2, dw_size=3, conv_dim="2d").to(device)
    x2d = torch.randn(2, 64, 60, 33).to(device)   # (N, C, T, V)
    y2d = gm2d(x2d)
    print(f"  input : {tuple(x2d.shape)}")
    print(f"  output: {tuple(y2d.shape)}")
    assert y2d.shape == (2, 128, 60, 33), "shape mismatch"
    print("  ✓ OK\n")

    # ── GhostGCN ───────────────────────────────────────────────────────────
    print("[GhostGCN]")
    K, V = 3, 33
    A = torch.rand(K, V, V).to(device)
    gcn = GhostGCN(64, 128, A, ratio=2).to(device)
    xg = torch.randn(2, 64, 60, 33).to(device)
    yg = gcn(xg)
    print(f"  input : {tuple(xg.shape)}")
    print(f"  output: {tuple(yg.shape)}")
    assert yg.shape == (2, 128, 60, 33), "shape mismatch"
    print("  ✓ OK\n")

    # ── GhostTCN ───────────────────────────────────────────────────────────
    print("[GhostTCN]")
    tcn = GhostTCN(128, 128, kernel_size=9, stride=1, ratio=2).to(device)
    xt = torch.randn(2, 128, 60, 33).to(device)
    yt = tcn(xt)
    print(f"  input : {tuple(xt.shape)}")
    print(f"  output: {tuple(yt.shape)}")
    assert yt.shape == (2, 128, 60, 33), "shape mismatch"
    print("  ✓ OK\n")

    # ── GhostTCN with stride=2 (downsampling) ──────────────────────────────
    print("[GhostTCN stride=2]")
    tcn_s2 = GhostTCN(128, 256, kernel_size=9, stride=2, ratio=2).to(device)
    yt2 = tcn_s2(yt)
    print(f"  input : {tuple(yt.shape)}")
    print(f"  output: {tuple(yt2.shape)}")
    assert yt2.shape == (2, 256, 30, 33), "shape mismatch"
    print("  ✓ OK\n")

    # ── GhostSTGCNBlock ────────────────────────────────────────────────────
    print("[GhostSTGCNBlock]")
    block = GhostSTGCNBlock(64, 128, A, stride=1, gcn_ratio=2, tcn_ratio=2).to(device)
    xb = torch.randn(2, 64, 60, 33).to(device)
    yb = block(xb)
    print(f"  input : {tuple(xb.shape)}")
    print(f"  output: {tuple(yb.shape)}")
    assert yb.shape == (2, 128, 60, 33), "shape mismatch"
    print("  ✓ OK\n")

    # ── 파라미터 수 비교 ───────────────────────────────────────────────────
    print("[Parameter count comparison]")

    def count_params(m):
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    # Ghost GCN block
    ghost_block = GhostSTGCNBlock(64, 64, A, gcn_ratio=2, tcn_ratio=2).to(device)
    # 표준 ST-GCN block (대략 비교용)
    std_gcn = nn.Sequential(
        nn.Conv2d(64, 64 * K, 1, bias=False),
        nn.BatchNorm2d(64 * K),
        nn.Conv2d(64, 64, kernel_size=(9, 1), padding=(4, 0), bias=False),
        nn.BatchNorm2d(64),
    )
    print(f"  Ghost ST-GCN Block params : {count_params(ghost_block):,}")
    print(f"  Standard ST-GCN Block params (approx): {count_params(std_gcn):,}")

    print("\n모든 테스트 통과 ✓")
