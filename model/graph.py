"""
model/graph.py
==============
MediaPipe Pose 기반 Dual-Stream 그래프 정의 및 Adjacency Matrix 빌더.

────────────────────────────────────────────────────────────────
구성
────────────────────────────────────────────────────────────────
[1] MEDIAPIPE_EDGES          : 33-joint 물리적 연결 목록 (32개 엣지)
[2] JOINT_NAMES              : 33개 관절 이름 (디버깅·시각화용)
[3] Graph                    : 그래프 토폴로지 클래스
      ├─ 3-subset partition  : self-link / inward(centripetal) / outward(centrifugal)
      ├─ 행 정규화            : D^{-1} A
      └─ get_adjacency()     : (K, V, V) Tensor 반환
[4] BoneGraph                : Bone stream용 bone-bone 그래프 (32 × 32)
[5] build_mediapipe_graphs() : Joint + Bone 두 Adjacency Tensor 한 번에 반환

────────────────────────────────────────────────────────────────
사용 예
────────────────────────────────────────────────────────────────
    from model.graph import build_mediapipe_graphs

    A_joint, A_bone = build_mediapipe_graphs()
    # A_joint : (3, 33, 33)  float32 Tensor
    # A_bone  : (3, 32, 32)  float32 Tensor

    model = DualStreamGhostSTGCN(
        num_class=10,
        A_joint=A_joint,
        A_bone=A_bone,
    )

────────────────────────────────────────────────────────────────
3-Subset Partition (ST-GCN 방식)
────────────────────────────────────────────────────────────────
  subset 0 — Self-link    : 자기 자신 (대각선)
  subset 1 — Inward       : 말단 → 중심 방향 엣지  (centripetal)
  subset 2 — Outward      : 중심 → 말단 방향 엣지  (centrifugal)

  "중심"은 hip 중점(joint 23/24 평균)으로 정의하며,
  각 엣지의 src/tgt 중 중심에 더 가까운 쪽이 tgt(inward 방향)가 됩니다.
  거리는 BFS depth를 기준으로 계산합니다.
"""

from __future__ import annotations

import numpy as np
import torch
from collections import deque
from typing import List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# 1. MediaPipe Pose 33-joint 연결 정의
# ─────────────────────────────────────────────────────────────────────────────

# (source_joint_idx, target_joint_idx) — 무방향
# MediaPipe Pose Landmark 인덱스 기준
MEDIAPIPE_EDGES: List[Tuple[int, int]] = [
    # ── 얼굴 ──────────────────────────────────────────────────────────
    (0, 1),   # nose → left_eye_inner
    (1, 2),   # left_eye_inner → left_eye
    (2, 3),   # left_eye → left_eye_outer
    (3, 7),   # left_eye_outer → left_ear
    (0, 4),   # nose → right_eye_inner
    (4, 5),   # right_eye_inner → right_eye
    (5, 6),   # right_eye → right_eye_outer
    (6, 8),   # right_eye_outer → right_ear
    (9, 10),  # mouth_left → mouth_right
    # ── 상체 ──────────────────────────────────────────────────────────
    (11, 12), # left_shoulder → right_shoulder
    (11, 13), # left_shoulder → left_elbow
    (13, 15), # left_elbow → left_wrist
    (15, 17), # left_wrist → left_pinky
    (15, 19), # left_wrist → left_index
    (15, 21), # left_wrist → left_thumb
    (17, 19), # left_pinky → left_index
    (12, 14), # right_shoulder → right_elbow
    (14, 16), # right_elbow → right_wrist
    (16, 18), # right_wrist → right_pinky
    (16, 20), # right_wrist → right_index
    (16, 22), # right_wrist → right_thumb
    (18, 20), # right_pinky → right_index
    # ── 몸통 ──────────────────────────────────────────────────────────
    (11, 23), # left_shoulder → left_hip
    (12, 24), # right_shoulder → right_hip
    (23, 24), # left_hip → right_hip
    # ── 왼쪽 다리 ─────────────────────────────────────────────────────
    (23, 25), # left_hip → left_knee
    (25, 27), # left_knee → left_ankle
    (27, 29), # left_ankle → left_heel
    (27, 31), # left_ankle → left_foot_index
    (29, 31), # left_heel → left_foot_index
    # ── 오른쪽 다리 ───────────────────────────────────────────────────
    (24, 26), # right_hip → right_knee
    (26, 28), # right_knee → right_ankle
    (28, 30), # right_ankle → right_heel
    (28, 32), # right_ankle → right_foot_index
    (30, 32), # right_heel → right_foot_index
]

NUM_JOINTS: int = 33
NUM_BONES: int = len(MEDIAPIPE_EDGES)   # 35

# 중심 노드: hip 중점을 대표하는 두 joint (23: left_hip, 24: right_hip)
_HIP_CENTER_JOINTS: Tuple[int, int] = (23, 24)

# ─────────────────────────────────────────────────────────────────────────────
# 2. 관절 이름 (시각화·디버깅용)
# ─────────────────────────────────────────────────────────────────────────────

JOINT_NAMES: List[str] = [
    "nose",             # 0
    "left_eye_inner",   # 1
    "left_eye",         # 2
    "left_eye_outer",   # 3
    "right_eye_inner",  # 4
    "right_eye",        # 5
    "right_eye_outer",  # 6
    "left_ear",         # 7
    "right_ear",        # 8
    "mouth_left",       # 9
    "mouth_right",      # 10
    "left_shoulder",    # 11
    "right_shoulder",   # 12
    "left_elbow",       # 13
    "right_elbow",      # 14
    "left_wrist",       # 15
    "right_wrist",      # 16
    "left_pinky",       # 17
    "right_pinky",      # 18
    "left_index",       # 19
    "right_index",      # 20
    "left_thumb",       # 21
    "right_thumb",      # 22
    "left_hip",         # 23
    "right_hip",        # 24
    "left_knee",        # 25
    "right_knee",       # 26
    "left_ankle",       # 27
    "right_ankle",      # 28
    "left_heel",        # 29
    "right_heel",       # 30
    "left_foot_index",  # 31
    "right_foot_index", # 32
]

assert len(JOINT_NAMES) == NUM_JOINTS, "JOINT_NAMES 길이 오류"


# ─────────────────────────────────────────────────────────────────────────────
# 3. Graph — Joint stream 그래프
# ─────────────────────────────────────────────────────────────────────────────

class Graph:
    """
    MediaPipe 33-joint 그래프 토폴로지.

    Adjacency matrix를 3-subset partition으로 구성:
      - subset 0 : Self-link          (V × V 대각)
      - subset 1 : Inward edges       (말단 → 중심, centripetal)
      - subset 2 : Outward edges      (중심 → 말단, centrifugal)

    중심-말단 방향은 hip center에서 BFS로 계산한 depth 기준.

    Args:
        edges       : 엣지 목록 (src, tgt) — 기본값 MEDIAPIPE_EDGES
        num_nodes   : 노드 수 — 기본값 NUM_JOINTS (33)
        center      : 중심 노드 인덱스 (BFS 시작점) — 기본값 23 (left_hip)
        normalize   : 행 정규화 적용 여부 (D^{-1} A) — 기본값 True
    """

    def __init__(
        self,
        edges: List[Tuple[int, int]] = MEDIAPIPE_EDGES,
        num_nodes: int = NUM_JOINTS,
        center: int = 23,
        normalize: bool = True,
    ):
        self.edges = edges
        self.num_nodes = num_nodes
        self.center = center
        self.normalize = normalize

        self._depth = self._bfs_depth(center)
        self.A = self._build_adjacency()  # (3, V, V) numpy array

    # ── BFS depth ──────────────────────────────────────────────────────────

    def _bfs_depth(self, root: int) -> np.ndarray:
        """각 노드의 root까지의 BFS 거리를 반환. shape: (V,)"""
        depth = np.full(self.num_nodes, fill_value=np.inf)
        depth[root] = 0
        # 인접 리스트 (무방향)
        adj: List[List[int]] = [[] for _ in range(self.num_nodes)]
        for src, tgt in self.edges:
            adj[src].append(tgt)
            adj[tgt].append(src)

        q = deque([root])
        while q:
            node = q.popleft()
            for nb in adj[node]:
                if depth[nb] == np.inf:
                    depth[nb] = depth[node] + 1
                    q.append(nb)
        return depth

    # ── 3-subset adjacency 생성 ─────────────────────────────────────────────

    def _build_adjacency(self) -> np.ndarray:
        """
        Returns:
            A : (3, V, V) float32 numpy array
                [0] self-link
                [1] inward (말단→중심, depth[src] > depth[tgt])
                [2] outward (중심→말단, depth[src] < depth[tgt])
        """
        V = self.num_nodes
        A = np.zeros((3, V, V), dtype=np.float32)

        # subset 0: self-link
        np.fill_diagonal(A[0], 1.0)

        # subsets 1 & 2: 엣지 방향을 depth 기준으로 분류
        for src, tgt in self.edges:
            d_src = self._depth[src]
            d_tgt = self._depth[tgt]

            if d_src == d_tgt:
                # 같은 depth → 양방향 모두 inward로 처리 (예: 양 hip)
                A[1, src, tgt] = 1.0
                A[1, tgt, src] = 1.0
            elif d_src > d_tgt:
                # src가 말단 → inward (src→tgt: 중심으로 향함)
                A[1, src, tgt] = 1.0
                # tgt가 중심 → outward (tgt→src: 말단으로 향함)
                A[2, tgt, src] = 1.0
            else:
                # tgt가 말단 → inward (tgt→src)
                A[1, tgt, src] = 1.0
                # src가 중심 → outward (src→tgt)
                A[2, src, tgt] = 1.0

        if self.normalize:
            A = self._row_normalize(A)

        return A

    @staticmethod
    def _row_normalize(A: np.ndarray) -> np.ndarray:
        """각 subset을 행 기준으로 D^{-1}A 정규화."""
        A_norm = A.copy()
        for k in range(A.shape[0]):
            row_sum = A_norm[k].sum(axis=1, keepdims=True)
            row_sum = np.where(row_sum == 0, 1.0, row_sum)  # zero-div 방지
            A_norm[k] /= row_sum
        return A_norm

    def get_adjacency(self) -> torch.Tensor:
        """(3, V, V) float32 Tensor 반환."""
        return torch.from_numpy(self.A)

    # ── 유틸리티 ────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"Graph(num_nodes={self.num_nodes}, "
            f"num_edges={len(self.edges)}, "
            f"subsets=3, "
            f"normalize={self.normalize})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. BoneGraph — Bone stream 그래프 (bone-bone 연결)
# ─────────────────────────────────────────────────────────────────────────────

class BoneGraph:
    """
    Bone stream용 그래프.

    각 bone은 MEDIAPIPE_EDGES의 엣지 하나에 대응 (총 NUM_BONES개).
    두 bone이 하나의 joint를 공유하면 연결된 것으로 정의.

    Subset 구성:
      - subset 0 : self-link
      - subset 1 : inward  (말단 bone → 중심 bone)
      - subset 2 : outward (중심 bone → 말단 bone)

    bone 방향성은 두 bone을 구성하는 joint의 평균 depth 비교로 결정.

    Args:
        joint_edges : joint-level 엣지 목록 — 기본값 MEDIAPIPE_EDGES
        center      : joint-level 중심 노드 — 기본값 23
        normalize   : 행 정규화 여부 — 기본값 True
    """

    def __init__(
        self,
        joint_edges: List[Tuple[int, int]] = MEDIAPIPE_EDGES,
        center: int = 23,
        normalize: bool = True,
    ):
        self.joint_edges = joint_edges
        self.num_bones = len(joint_edges)
        self.normalize = normalize

        # joint graph의 depth 재활용
        self._joint_depth = Graph(joint_edges, NUM_JOINTS, center, normalize=False)._depth
        self.A = self._build_bone_adjacency()  # (3, B, B)

    def _bone_depth(self, bone_idx: int) -> float:
        """bone의 중심도: 구성 joint 두 개의 평균 depth."""
        src, tgt = self.joint_edges[bone_idx]
        return (self._joint_depth[src] + self._joint_depth[tgt]) / 2.0

    def _build_bone_adjacency(self) -> np.ndarray:
        """
        Returns:
            A : (3, B, B) float32 numpy array
        """
        B = self.num_bones
        A = np.zeros((3, B, B), dtype=np.float32)

        # subset 0: self-link
        np.fill_diagonal(A[0], 1.0)

        # bone-bone 연결: joint 공유 여부
        for i in range(B):
            s1, t1 = self.joint_edges[i]
            d_i = self._bone_depth(i)
            for j in range(B):
                if i == j:
                    continue
                s2, t2 = self.joint_edges[j]
                # joint 공유 조건
                if not ({s1, t1} & {s2, t2}):
                    continue

                d_j = self._bone_depth(j)

                if not (np.isfinite(d_i) and np.isfinite(d_j)):
                    # 고립 bone → inward로 양방향 처리
                    A[1, i, j] = 1.0
                    continue
                if abs(d_i - d_j) < 1e-6:
                    # 같은 depth → 양방향 inward
                    A[1, i, j] = 1.0
                elif d_i > d_j:
                    # i가 더 말단 → inward (i→j)
                    A[1, i, j] = 1.0
                    A[2, j, i] = 1.0
                else:
                    # j가 더 말단 → inward (j→i)
                    A[1, j, i] = 1.0
                    A[2, i, j] = 1.0

        if self.normalize:
            A = Graph._row_normalize(A)

        return A

    def get_adjacency(self) -> torch.Tensor:
        """(3, B, B) float32 Tensor 반환."""
        return torch.from_numpy(self.A)

    def __repr__(self) -> str:
        return (
            f"BoneGraph(num_bones={self.num_bones}, "
            f"subsets=3, "
            f"normalize={self.normalize})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 5. build_mediapipe_graphs() — 최상위 팩토리 함수
# ─────────────────────────────────────────────────────────────────────────────

def build_mediapipe_graphs(
    normalize: bool = True,
    center: int = 23,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    MediaPipe Pose 기반 Joint / Bone adjacency matrix를 한 번에 반환.

    Args:
        normalize : 행 정규화 여부 (기본 True)
        center    : BFS 시작 관절 인덱스 (기본 23, left_hip)

    Returns:
        A_joint : (3, 33, 33) float32 Tensor  — Joint stream용
        A_bone  : (3, 35, 35) float32 Tensor  — Bone stream용

    Example:
        >>> A_joint, A_bone = build_mediapipe_graphs()
        >>> A_joint.shape
        torch.Size([3, 33, 33])
        >>> A_bone.shape
        torch.Size([3, 35, 35])
    """
    joint_graph = Graph(
        edges=MEDIAPIPE_EDGES,
        num_nodes=NUM_JOINTS,
        center=center,
        normalize=normalize,
    )
    bone_graph = BoneGraph(
        joint_edges=MEDIAPIPE_EDGES,
        center=center,
        normalize=normalize,
    )
    return joint_graph.get_adjacency(), bone_graph.get_adjacency()


# ─────────────────────────────────────────────────────────────────────────────
# 6. 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 60)
    print("model/graph.py  동작 확인")
    print("=" * 60)

    # ── 기본 생성 ──────────────────────────────────────────────────────────
    joint_graph = Graph()
    bone_graph  = BoneGraph()
    print(f"\n{joint_graph}")
    print(f"{bone_graph}")

    A_j = joint_graph.get_adjacency()
    A_b = bone_graph.get_adjacency()
    print(f"\nA_joint shape : {tuple(A_j.shape)}")   # (3, 33, 33)
    print(f"A_bone  shape : {tuple(A_b.shape)}")     # (3, 35, 35)

    # ── shape 검증 ─────────────────────────────────────────────────────────
    assert A_j.shape == (3, 33, 33), f"Joint shape 오류: {A_j.shape}"
    assert A_b.shape == (3, NUM_BONES, NUM_BONES), f"Bone shape 오류: {A_b.shape}"
    print("\n[shape 검증] ✓")

    # ── dtype 검증 ─────────────────────────────────────────────────────────
    assert A_j.dtype == torch.float32
    assert A_b.dtype == torch.float32
    print("[dtype  검증] ✓  (float32)")

    # ── self-link 검증 (subset 0 대각선 = 1) ──────────────────────────────
    diag_j = A_j[0].diag()
    diag_b = A_b[0].diag()
    # 정규화 후에는 자기 자신만 있는 노드는 diag=1, 아니면 < 1
    assert (diag_j > 0).all(), "Joint self-link 누락"
    assert (diag_b > 0).all(), "Bone self-link 누락"
    print("[self-link 검증] ✓")

    # ── 행 합 검증 (정규화 후 ≤ 1.0) ──────────────────────────────────────
    row_sum_j = A_j.sum(dim=-1)   # (3, 33)
    row_sum_b = A_b.sum(dim=-1)   # (3, 35)
    assert (row_sum_j <= 1.0 + 1e-5).all(), "Joint 행 합 오류"
    assert (row_sum_b <= 1.0 + 1e-5).all(), "Bone 행 합 오류"
    print("[행 합 검증] ✓  (모든 값 ≤ 1.0)")

    # ── inward + outward 비대칭 확인 ──────────────────────────────────────
    # subset1과 subset2가 전치 관계가 아닌지 확인 (방향 있는 그래프)
    A_raw = Graph(normalize=False)
    inward  = A_raw.A[1]
    outward = A_raw.A[2]
    assert not np.allclose(inward, outward.T, atol=1e-6), \
        "inward/outward가 동일 — 방향성 없는 그래프로 처리됨"
    print("[방향성 검증] ✓  (inward ≠ outward.T)")

    # ── build_mediapipe_graphs() ───────────────────────────────────────────
    A_joint, A_bone = build_mediapipe_graphs()
    assert A_joint.shape == (3, 33, 33)
    assert A_bone.shape  == (3, NUM_BONES, NUM_BONES)
    print("\n[build_mediapipe_graphs()] ✓")

    # ── BFS depth 확인 ─────────────────────────────────────────────────────
    g = Graph()
    print("\n[BFS depth from left_hip (23)]")
    for idx in [23, 24, 11, 12, 25, 0, 15, 27, 31]:
        name = JOINT_NAMES[idx]
        d = g._depth[idx]
        d_str = str(int(d)) if np.isfinite(d) else "∞ (고립 노드)"
        print(f"  joint {idx:2d} ({name:<20s}) : depth = {d_str}")

    # ── subset 분포 출력 ───────────────────────────────────────────────────
    A_raw2 = Graph(normalize=False)
    print("\n[Subset 엣지 수 (정규화 전)]")
    print(f"  subset 0 (self)    : {int(A_raw2.A[0].sum()):3d} 항목")
    print(f"  subset 1 (inward)  : {int(A_raw2.A[1].sum()):3d} 항목")
    print(f"  subset 2 (outward) : {int(A_raw2.A[2].sum()):3d} 항목")

    A_bone_raw = BoneGraph(normalize=False)
    print(f"\n[Bone Subset 엣지 수 (정규화 전)]")
    print(f"  subset 0 (self)    : {int(A_bone_raw.A[0].sum()):3d} 항목")
    print(f"  subset 1 (inward)  : {int(A_bone_raw.A[1].sum()):3d} 항목")
    print(f"  subset 2 (outward) : {int(A_bone_raw.A[2].sum()):3d} 항목")

    print("\n모든 테스트 통과 ✓")
    sys.exit(0)
