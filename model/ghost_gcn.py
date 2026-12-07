"""
model/ghost_gcn.py
==================
Ghost 기반 Spatial Graph Convolution (GhostGCN) — Dual-Stream-Ghost-ST-GCN용.

────────────────────────────────────────────────────────────────
파일 역할 (모듈 구조에서의 위치)
────────────────────────────────────────────────────────────────
  ghost_module.py  →  graph.py  →  [ghost_gcn.py]  →  ghost_tcn.py
                                         ↓
                                      block.py  →  stream.py  →  model.py

이 파일은 공간(Spatial) 축 처리만 담당합니다.
  - graph.py 의 Graph / BoneGraph → Adjacency (K, V, V)
  - ghost_module.py 의 GhostModule → FLOP-efficient conv
  두 모듈을 결합해 그래프 집계 + Ghost 변환을 한 번에 수행.

────────────────────────────────────────────────────────────────
핵심 설계 결정
────────────────────────────────────────────────────────────────
[1] Partition 3-subset
    ST-GCN 논문의 spatial configuration partitioning 방식을 채택.
    K=3 subset (self / inward / outward) 각각에 독립적인 Ghost 변환을 적용한 뒤
    합산(sum)하여 출력. subset마다 특징을 분리 학습할 수 있음.

[2] Adaptive Graph (AGCN 방식)
    A_total = A_physical (고정, graph.py에서 생성)
            + A_global   (전역 학습 파라미터, nn.Parameter)
            + A_local    (입력 기반 동적, content-adaptive)
    A_physical: 물리적 골격 구조 (BFS 기반 inward/outward)
    A_global  : 훈련 전반에 걸쳐 공통적으로 학습되는 그래프 bias
    A_local   : 현재 프레임 시퀀스의 joint 상관관계 (θ·φᵀ)

[3] Ghost 변환 순서
    x → 그래프 집계(A@x) → Ghost conv → BN → (residual) → ReLU
    Ghost conv는 1×1 primary conv + depthwise cheap op으로 구성.
    GCN 내부에서는 relu=False로 Ghost 호출 → 외부에서 BN+ReLU 적용.

[4] Ghost conv 적용 방식 (2D)
    (N, C, T, V) → (N·T, C, 1, V) 로 reshape 후 Conv2d(kernel=(1,1)) 적용.
    V 축을 W로, T를 배치로 처리해 ST-GCN의 graph conv를 2D conv로 표현.

────────────────────────────────────────────────────────────────
입출력 shape
────────────────────────────────────────────────────────────────
  Joint stream:
    in  (N, C_in,  T, 33)  →  out (N, C_out, T, 33)
  Bone stream:
    in  (N, C_in,  T, 35)  →  out (N, C_out, T, 35)

────────────────────────────────────────────────────────────────
의존성
────────────────────────────────────────────────────────────────
  from model.ghost_module import GhostModule
  from model.graph import build_mediapipe_graphs   # 사용 예시용
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

# 같은 model/ 패키지에서 import (실행 시 sys.path 설정 필요)
try:
    from ghost_module import GhostModule   # 직접 실행 시
except ImportError:
    from model.ghost_module import GhostModule  # 패키지로 실행 시


# ─────────────────────────────────────────────────────────────────────────────
# 1. LocalGraphAttention — 입력 기반 동적 adjacency (A_local)
# ─────────────────────────────────────────────────────────────────────────────

class LocalGraphAttention(nn.Module):
    """
    Content-adaptive adjacency 생성기.

    AGCN (Shi et al., 2019)의 data-dependent graph 컴포넌트.
    현재 입력 x에서 joint 간 상관관계를 학습해 동적 adjacency를 생성.

        A_local = softmax(θ(x) · φ(x)ᵀ / √d)

    θ, φ 는 각각 embedding을 위한 1×1 conv.
    scaled dot-product (√d)로 gradient 안정화.

    Args:
        in_channels (int) : 입력 채널 C
        num_nodes   (int) : 노드 수 V
        num_subsets (int) : subset 수 K (각 subset에 독립 attention)
    """

    def __init__(
        self,
        in_channels: int,
        num_nodes: int,
        num_subsets: int = 3,
    ):
        super().__init__()
        self.num_subsets = num_subsets
        self.scale = math.sqrt(in_channels)

        # subset별 독립적인 θ, φ embedding
        self.theta = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
            for _ in range(num_subsets)
        ])
        self.phi = nn.ModuleList([
            nn.Conv2d(in_channels, in_channels, kernel_size=1, bias=False)
            for _ in range(num_subsets)
        ])

        self._init_weights()

    def _init_weights(self):
        for conv in list(self.theta) + list(self.phi):
            nn.init.xavier_uniform_(conv.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (N, C, T, V)

        Returns:
            A_local : (N, K, V, V)  — 배치마다 다른 동적 adjacency
        """
        N, C, T, V = x.shape

        # 시간 축 평균 → (N, C, 1, V), 공간 상관관계만 추출
        x_avg = x.mean(dim=2, keepdim=True)  # (N, C, 1, V)

        A_list = []
        for k in range(self.num_subsets):
            # θ, φ embedding: (N, C, 1, V)
            q = self.theta[k](x_avg)  # (N, C, 1, V)
            k_ = self.phi[k](x_avg)   # (N, C, 1, V)

            # (N, C, V) → scaled dot-product → (N, V, V)
            q = q.squeeze(2).permute(0, 2, 1)  # (N, V, C)
            k_ = k_.squeeze(2)                  # (N, C, V)
            attn = torch.bmm(q, k_) / self.scale  # (N, V, V)
            attn = F.softmax(attn, dim=-1)
            A_list.append(attn)

        # (N, K, V, V)
        return torch.stack(A_list, dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. GhostGCN — Spatial Graph Convolution (Ghost 버전)
# ─────────────────────────────────────────────────────────────────────────────

class GhostGCN(nn.Module):
    """
    Ghost Module 기반 Spatial Graph Convolution.

    ST-GCN의 graph conv를 Ghost Module로 대체해 FLOP 절감:
        표준: x_out = Σ_k  A_k @ x @ W_k
        Ghost: x_out = Σ_k  A_k @ GhostConv_k(x)

    Adaptive Graph:
        A_k_total = A_physical_k + α · A_global_k + β · A_local_k

    Args:
        in_channels   (int)         : 입력 채널 C_in
        out_channels  (int)         : 출력 채널 C_out
        A             (Tensor)      : 물리적 adjacency (K, V, V) — graph.py 생성
        ratio         (int)         : Ghost 압축 비율 s (기본 2)
        dw_size       (int)         : cheap depthwise 커널 크기 (기본 3)
        use_local_att (bool)        : 입력 기반 동적 adjacency 사용 여부 (기본 True)
        alpha         (float)       : A_global 가중치 초기값 (기본 1.0)
        beta          (float)       : A_local  가중치 초기값 (기본 0.5)
        dropout       (float)       : adjacency dropout 확률 (기본 0.0)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: torch.Tensor,
        ratio: int = 2,
        dw_size: int = 3,
        use_local_att: bool = True,
        alpha: float = 1.0,
        beta: float = 0.5,
        dropout: float = 0.0,
    ):
        super().__init__()

        self.K = A.shape[0]           # subset 수 (3)
        self.num_nodes = A.shape[1]   # V
        self.out_channels = out_channels
        self.use_local_att = use_local_att

        # ── Adjacency ───────────────────────────────────────────────────────
        # A_physical: 고정 (buffer — 학습 안 됨, device 자동 이동)
        self.register_buffer("A_physical", A.clone())  # (K, V, V)

        # A_global: 전역 학습 파라미터
        self.A_global = nn.Parameter(torch.zeros_like(A))  # (K, V, V)

        # α, β: 각 adjacency 컴포넌트의 기여도 조절 (학습 가능 스칼라)
        self.alpha = nn.Parameter(torch.tensor(alpha))
        self.beta  = nn.Parameter(torch.tensor(beta))

        # A_local: 동적 attention (입력 기반)
        if use_local_att:
            self.local_att = LocalGraphAttention(
                in_channels=in_channels,
                num_nodes=self.num_nodes,
                num_subsets=self.K,
            )
        else:
            self.local_att = None

        # ── Ghost Conv (subset별 독립) ───────────────────────────────────────
        # 각 subset에 별도 Ghost 변환 적용 → 표현력 ↑
        # 입력: 그래프 집계 후 (N·T, C_in, 1, V)
        # 출력: (N·T, C_out, 1, V)
        self.ghost_convs = nn.ModuleList([
            GhostModule(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=1,
                ratio=ratio,
                dw_size=dw_size,
                stride=1,
                relu=False,     # 외부에서 BN+ReLU 적용
                conv_dim="2d",
            )
            for _ in range(self.K)
        ])

        # ── BN + ReLU (전체 출력에 한 번) ───────────────────────────────────
        self.bn   = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        # ── Adjacency dropout ────────────────────────────────────────────────
        self.adj_dropout = (
            nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        )

        # ── Residual shortcut ────────────────────────────────────────────────
        if in_channels != out_channels:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.residual = nn.Identity()

        self._init_weights()

    # ── Weight init ──────────────────────────────────────────────────────────

    def _init_weights(self):
        # A_global: 0으로 시작 → 물리적 adjacency에서 점진적으로 보정
        nn.init.zeros_(self.A_global)

        for gm in self.ghost_convs:
            # primary conv: He init
            nn.init.kaiming_normal_(
                gm.primary_conv[0].weight,
                mode="fan_out",
                nonlinearity="relu",
            )
            # cheap op: 작은 값으로 시작 (ghost maps는 보조 역할)
            if gm.cheap_op is not None:
                nn.init.kaiming_normal_(
                    gm.cheap_op[0].weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

        # residual conv
        if isinstance(self.residual, nn.Sequential):
            nn.init.kaiming_normal_(
                self.residual[0].weight,
                mode="fan_out",
                nonlinearity="relu",
            )

    # ── Adaptive adjacency 계산 ──────────────────────────────────────────────

    def _get_adaptive_A(self, x: torch.Tensor) -> torch.Tensor:
        """
        A_total = A_physical + α · A_global + β · A_local

        Returns:
            A_total : (K, V, V)        if not use_local_att
                      (N, K, V, V)     if use_local_att
        """
        A = self.A_physical + self.alpha * self.A_global  # (K, V, V)

        if self.local_att is not None:
            # A_local: (N, K, V, V)
            A_local = self.local_att(x)
            # broadcast (K,V,V) → (N,K,V,V) 후 합산
            A = A.unsqueeze(0) + self.beta * A_local  # (N, K, V, V)

        return A

    # ── Graph aggregation ────────────────────────────────────────────────────

    def _graph_aggregate(
        self,
        x: torch.Tensor,
        A: torch.Tensor,
    ) -> list[torch.Tensor]:
        """
        각 subset k에 대해  A_k @ x  집계.

        Args:
            x : (N, C, T, V)
            A : (K, V, V)  or  (N, K, V, V)

        Returns:
            x_agg_list : [Tensor(N, C, T, V)] × K
        """
        N, C, T, V = x.shape
        has_batch = (A.dim() == 4)  # A_local 있는 경우

        x_agg_list = []
        for k in range(self.K):
            if has_batch:
                A_k = A[:, k, :, :]  # (N, V, V)
                # (N, C, T, V) × (N, V, V) → einsum으로 V 축 집계
                x_k = torch.einsum("nctv,nvw->nctw", x, A_k)
            else:
                A_k = A[k]           # (V, V)
                x_k = torch.einsum("nctv,vw->nctw", x, A_k)

            x_k = self.adj_dropout(x_k)
            x_agg_list.append(x_k)

        return x_agg_list

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (N, C_in, T, V)

        Returns:
            out : (N, C_out, T, V)
        """
        N, C, T, V = x.shape
        residual = self.residual(x)  # (N, C_out, T, V)

        # 1) Adaptive adjacency
        A = self._get_adaptive_A(x)  # (K,V,V) or (N,K,V,V)

        # 2) 각 subset: 그래프 집계 → Ghost conv → 누적합
        x_agg_list = self._graph_aggregate(x, A)  # [(N,C,T,V)] × K

        out = None
        for k, x_k in enumerate(x_agg_list):
            # (N, C, T, V) → (N·T, C, 1, V): Conv2d 적용 위해 reshape
            x_2d = x_k.permute(0, 2, 1, 3).contiguous()  # (N, T, C, V)
            x_2d = x_2d.view(N * T, C, 1, V)              # (N·T, C, 1, V)

            # Ghost conv: (N·T, C_out, 1, V)
            feat = self.ghost_convs[k](x_2d)

            # (N·T, C_out, 1, V) → (N, C_out, T, V)
            feat = feat.view(N, T, self.out_channels, V)   # (N, T, C_out, V)
            feat = feat.permute(0, 2, 1, 3)                # (N, C_out, T, V)

            out = feat if out is None else out + feat

        # 3) BN + residual + ReLU
        out = self.bn(out)
        out = self.relu(out + residual)

        return out


# ─────────────────────────────────────────────────────────────────────────────
# 3. 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    # graph.py 와 같은 디렉터리에서 실행 시 import
    try:
        from graph import build_mediapipe_graphs
    except ImportError:
        from model.graph import build_mediapipe_graphs

    print("=" * 60)
    print("model/ghost_gcn.py  동작 확인")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}\n")

    A_joint, A_bone = build_mediapipe_graphs()
    A_joint = A_joint.to(device)
    A_bone  = A_bone.to(device)

    # ── 기본 shape 확인 ────────────────────────────────────────────────────
    print("[1] Joint stream  (V=33, 64→128ch, local_att=True)")
    gcn_j = GhostGCN(
        in_channels=64,
        out_channels=128,
        A=A_joint,
        ratio=2,
        use_local_att=True,
    ).to(device)

    x_j = torch.randn(2, 64, 60, 33).to(device)
    y_j = gcn_j(x_j)
    print(f"   input  : {tuple(x_j.shape)}")
    print(f"   output : {tuple(y_j.shape)}")
    assert y_j.shape == (2, 128, 60, 33), f"shape 오류: {y_j.shape}"
    print("   ✓ OK\n")

    # ── Bone stream ─────────────────────────────────────────────────────────
    print("[2] Bone stream  (V=35, 64→128ch, local_att=True)")
    gcn_b = GhostGCN(
        in_channels=64,
        out_channels=128,
        A=A_bone,
        ratio=2,
        use_local_att=True,
    ).to(device)

    x_b = torch.randn(2, 64, 60, 35).to(device)
    y_b = gcn_b(x_b)
    print(f"   input  : {tuple(x_b.shape)}")
    print(f"   output : {tuple(y_b.shape)}")
    assert y_b.shape == (2, 128, 60, 35), f"shape 오류: {y_b.shape}"
    print("   ✓ OK\n")

    # ── local_att=False (ablation) ──────────────────────────────────────────
    print("[3] local_att=False (static adaptive graph)")
    gcn_static = GhostGCN(
        in_channels=64,
        out_channels=64,
        A=A_joint,
        ratio=2,
        use_local_att=False,
    ).to(device)

    x_s = torch.randn(2, 64, 60, 33).to(device)
    y_s = gcn_static(x_s)
    assert y_s.shape == (2, 64, 60, 33), f"shape 오류: {y_s.shape}"
    print(f"   output : {tuple(y_s.shape)}  ✓ OK\n")

    # ── 동일 채널 (residual = Identity) ────────────────────────────────────
    print("[4] Same-channel pass (64→64, residual=Identity)")
    gcn_same = GhostGCN(64, 64, A_joint, ratio=2).to(device)
    y_same = gcn_same(torch.randn(2, 64, 60, 33).to(device))
    assert y_same.shape == (2, 64, 60, 33)
    assert isinstance(gcn_same.residual, nn.Identity)
    print(f"   output : {tuple(y_same.shape)}  ✓ OK\n")

    # ── dropout 포함 ────────────────────────────────────────────────────────
    print("[5] adjacency dropout=0.1")
    gcn_drop = GhostGCN(64, 128, A_joint, ratio=2, dropout=0.1).to(device)
    gcn_drop.train()
    y_drop = gcn_drop(torch.randn(2, 64, 60, 33).to(device))
    assert y_drop.shape == (2, 128, 60, 33)
    print(f"   output : {tuple(y_drop.shape)}  ✓ OK\n")

    # ── 파라미터 수 ─────────────────────────────────────────────────────────
    def count_params(m: nn.Module) -> int:
        return sum(p.numel() for p in m.parameters() if p.requires_grad)

    # 표준 GCN 참고용 (K=3, 64→128, 1×1 conv)
    std_gcn_ref = nn.Sequential(
        nn.Conv2d(64, 128 * 3, 1, bias=False),
        nn.BatchNorm2d(128 * 3),
    )

    print("[파라미터 수 비교]")
    print(f"   GhostGCN (local_att=True , ratio=2) : {count_params(gcn_j):>10,} params")
    print(f"   GhostGCN (local_att=False, ratio=2) : {count_params(gcn_static):>10,} params")
    print(f"   Standard GCN (K=3, 64→128, 참고)   : {count_params(std_gcn_ref):>10,} params")

    # ── Adaptive adjacency 값 확인 ─────────────────────────────────────────
    print("\n[Adaptive adjacency 구성 확인]")
    print(f"   A_physical 합계 : {A_joint.sum().item():.4f}")
    print(f"   alpha (학습 가능) : {gcn_j.alpha.item():.4f}")
    print(f"   beta  (학습 가능) : {gcn_j.beta.item():.4f}")
    A_adapt = gcn_j._get_adaptive_A(x_j)
    print(f"   A_total shape    : {tuple(A_adapt.shape)}")  # (N,K,V,V) or (K,V,V)

    # ── LocalGraphAttention 독립 확인 ──────────────────────────────────────
    print("\n[LocalGraphAttention 독립 테스트]")
    att = LocalGraphAttention(in_channels=64, num_nodes=33, num_subsets=3).to(device)
    x_att = torch.randn(2, 64, 60, 33).to(device)
    A_local = att(x_att)
    print(f"   input  : {tuple(x_att.shape)}")
    print(f"   A_local: {tuple(A_local.shape)}")  # (2, 3, 33, 33)
    assert A_local.shape == (2, 3, 33, 33)
    # softmax → 행 합 = 1.0 검증
    row_sum = A_local.sum(dim=-1)
    assert torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5), \
        "A_local 행 합 ≠ 1"
    print("   A_local 행 합 = 1.0  ✓ OK")

    print("\n모든 테스트 통과 ✓")
    sys.exit(0)
