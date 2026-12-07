"""
utils/adjacency.py
==================
Adjacency Matrix 빌드·변환·정규화를 위한 순수 유틸리티 함수 모음
— Dual-Stream-Ghost-ST-GCN 프로젝트 전반에서 재사용.

────────────────────────────────────────────────────────────────
파일 역할 (프로젝트 구조에서의 위치)
────────────────────────────────────────────────────────────────
    utils/
    ├── adjacency.py   ◀── 이 파일 (그래프 수학 도구)
    ├── checkpoint.py
    └── visualize.py

`model/graph.py` 와의 관계:
    - model/graph.py  : MediaPipe 33-joint 토폴로지를 캡슐화한 도메인 클래스
                        (Graph, BoneGraph, build_mediapipe_graphs)
    - utils/adjacency.py : 그래프 수학의 *원자적 빌딩 블록*
                        (edges→A 변환, 정규화, partition, BFS, validation)

설계 원칙:
    1. **PyTorch 비의존**: 핵심 연산은 모두 numpy. as_torch_tensor() 헬퍼만
       torch를 import 한다. → 단위 테스트와 오프라인 분석이 가볍다.
    2. **순수 함수**: 모든 함수는 입력을 변경하지 않고 새 배열을 반환.
    3. **shape 규약**: 단일 인접행렬 = (V, V), 파티션된 인접행렬 = (K, V, V)
    4. **dtype 규약**: float32 (모델 입력과 일치)

────────────────────────────────────────────────────────────────
주요 API (이 파일이 외부에 노출하는 함수)
────────────────────────────────────────────────────────────────
[1] edges_to_adjacency(edges, num_nodes, directed=False)
        엣지 리스트 → 0/1 인접행렬 (V, V)

[2] bfs_depths(adj, root)
        루트 노드 기준 BFS 거리 (V,) — partition_spatial 의 입력

[3] add_self_loops(adj)
        대각선을 1로 채워 self-loop 추가

[4] row_normalize(adj)
        D⁻¹ A  — 행 합으로 나누어 신호 발산 방지

[5] symmetric_normalize(adj)
        D⁻¹ᐟ² A D⁻¹ᐟ²  — Kipf & Welling GCN 식 정규화

[6] partition_uniform(adj)
        (1, V, V)  — 단일 인접행렬 + self-loop

[7] partition_distance(adj, root)
        (2, V, V) — [self, neighbours]

[8] partition_spatial(adj, depths)
        (3, V, V) — [self, inward(centripetal), outward(centrifugal)]
        ▶ Dual-Stream-Ghost-ST-GCN 의 기본 파티션 전략

[9] k_hop_adjacency(adj, k)
        k-hop 도달 가능 여부를 0/1로 표현 (수용영역 확장 실험용)

[10] validate_adjacency(A, name="A")
        shape / dtype / 비음수 / 비-NaN 등을 한 번에 검증

[11] as_torch_tensor(arr, dtype=torch.float32)
        numpy → torch.Tensor 변환 헬퍼

[12] build_adjacency(edges, num_nodes, *, strategy, center, normalize)
        ★ 최상위 팩토리. 한 줄로 (K, V, V) torch.Tensor 생성.

────────────────────────────────────────────────────────────────
사용 예
────────────────────────────────────────────────────────────────
    >>> from utils.adjacency import build_adjacency
    >>> edges = [(0, 1), (1, 2), (2, 3)]
    >>> A = build_adjacency(edges, num_nodes=4, strategy="spatial", center=0)
    >>> A.shape
    torch.Size([3, 4, 4])

    또는 단계별로 직접 조립:
    >>> A0 = edges_to_adjacency(edges, num_nodes=4)
    >>> depths = bfs_depths(A0, root=0)
    >>> A = partition_spatial(A0, depths)
    >>> A = np.stack([row_normalize(A[k]) for k in range(3)])
"""

from __future__ import annotations

from collections import deque
from typing import Iterable, Literal, Sequence, Tuple

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# 타입 alias
# ─────────────────────────────────────────────────────────────────────────────

Edge = Tuple[int, int]
PartitionStrategy = Literal["uniform", "distance", "spatial"]

_EPS: float = 1e-6  # 0-나누기 방지용


# ─────────────────────────────────────────────────────────────────────────────
# 1. Edge list → Adjacency matrix
# ─────────────────────────────────────────────────────────────────────────────

def edges_to_adjacency(
    edges: Sequence[Edge],
    num_nodes: int,
    *,
    directed: bool = False,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    """
    엣지 리스트로부터 0/1 인접행렬을 만든다.

    Parameters
    ----------
    edges : sequence of (src, tgt)
        그래프 엣지. 인덱스는 0 ≤ src,tgt < num_nodes.
    num_nodes : int
        노드 수 V.
    directed : bool, default False
        False: 무방향 그래프 (A[src,tgt] = A[tgt,src] = 1)
        True : 방향 그래프 (A[src,tgt] = 1 만 세팅)
    dtype : numpy dtype, default float32

    Returns
    -------
    A : (V, V) ndarray
        self-loop는 포함되지 않음. 필요 시 add_self_loops() 별도 호출.

    Raises
    ------
    ValueError : 잘못된 인덱스 또는 num_nodes <= 0
    """
    if num_nodes <= 0:
        raise ValueError(f"num_nodes must be positive, got {num_nodes}")

    A = np.zeros((num_nodes, num_nodes), dtype=dtype)
    for src, tgt in edges:
        if not (0 <= src < num_nodes and 0 <= tgt < num_nodes):
            raise ValueError(
                f"Edge ({src}, {tgt}) out of range for num_nodes={num_nodes}"
            )
        A[src, tgt] = 1.0
        if not directed:
            A[tgt, src] = 1.0
    return A


# ─────────────────────────────────────────────────────────────────────────────
# 2. BFS depth
# ─────────────────────────────────────────────────────────────────────────────

def bfs_depths(adj: np.ndarray, root: int) -> np.ndarray:
    """
    루트 노드 기준 BFS 거리(홉 수)를 계산.

    도달 불가능한 노드는 무한대(np.inf)를 반환.
    이 무한대 처리는 호출부(예: partition_spatial)에서 자체 정책으로 다룸.

    Parameters
    ----------
    adj : (V, V) ndarray
        무방향 0/1 인접행렬을 가정 (방향 그래프도 동작은 하지만 의미가 달라짐).
    root : int
        시작 노드 인덱스.

    Returns
    -------
    depth : (V,) float32 ndarray
        depth[root] = 0. 도달 불가 노드는 np.inf.

    Notes
    -----
    MediaPipe 토폴로지는 hip(23/24)으로부터 얼굴 서브그래프(0~10)가
    분리되어 있어 일부 노드는 np.inf depth를 가진다. 이는 정상.
    """
    V = adj.shape[0]
    if not (0 <= root < V):
        raise ValueError(f"root={root} out of range [0, {V})")

    depth = np.full(V, np.inf, dtype=np.float32)
    depth[root] = 0.0

    # 이웃 사전 계산 (희소 그래프일 때 O(V+E))
    neighbors = [np.flatnonzero(adj[v] > 0).tolist() for v in range(V)]

    q = deque([root])
    while q:
        v = q.popleft()
        for u in neighbors[v]:
            if depth[u] == np.inf:
                depth[u] = depth[v] + 1.0
                q.append(u)
    return depth


# ─────────────────────────────────────────────────────────────────────────────
# 3. Self-loop / Normalization
# ─────────────────────────────────────────────────────────────────────────────

def add_self_loops(adj: np.ndarray) -> np.ndarray:
    """대각선을 1로 채워 self-loop을 추가 (원본 변경 없이 새 배열 반환)."""
    out = adj.copy()
    np.fill_diagonal(out, 1.0)
    return out


def row_normalize(adj: np.ndarray) -> np.ndarray:
    """
    D⁻¹ A 형식 행 정규화.

    각 노드의 row sum 으로 나누어 인접 노드 가중치 합이 1이 되도록 만든다.
    row sum 이 0인 노드(고립 노드)는 0으로 둔다 (clip 으로 nan 방지).

    Returns
    -------
    A_norm : (..., V, V) ndarray
    """
    row_sum = adj.sum(axis=-1, keepdims=True)
    row_sum = np.clip(row_sum, a_min=_EPS, a_max=None)
    return (adj / row_sum).astype(adj.dtype, copy=False)


def symmetric_normalize(adj: np.ndarray) -> np.ndarray:
    """
    D⁻¹ᐟ² A D⁻¹ᐟ²  — Kipf & Welling (2017) 식 대칭 정규화.

    스펙트럴 GCN 분석에서 자주 쓰이는 형식. 무방향 그래프에서만 의미 있음.
    self-loop 가 없는 경우 호출 전 add_self_loops()를 먼저 적용하는 것을 권장.

    Parameters
    ----------
    adj : (V, V) ndarray

    Returns
    -------
    A_sym : (V, V) ndarray
    """
    if adj.ndim != 2:
        raise ValueError(
            f"symmetric_normalize expects 2D (V, V), got shape {adj.shape}"
        )
    deg = adj.sum(axis=-1)
    deg_inv_sqrt = np.zeros_like(deg, dtype=adj.dtype)
    mask = deg > _EPS
    deg_inv_sqrt[mask] = 1.0 / np.sqrt(deg[mask])
    D_inv_sqrt = np.diag(deg_inv_sqrt)
    return D_inv_sqrt @ adj @ D_inv_sqrt


# ─────────────────────────────────────────────────────────────────────────────
# 4. Partition 전략 (ST-GCN 논문의 3가지 분할)
# ─────────────────────────────────────────────────────────────────────────────

def partition_uniform(adj: np.ndarray) -> np.ndarray:
    """
    Uniform partition (ST-GCN 논문의 Strategy 1).

    하나의 단일 인접행렬에 self-loop만 더해 반환.
    학습 파라미터 수가 가장 적음.

    Returns
    -------
    A : (1, V, V) ndarray
    """
    A = add_self_loops(adj)
    return A[np.newaxis, ...]  # (1, V, V)


def partition_distance(adj: np.ndarray, root: int = 0) -> np.ndarray:
    """
    Distance partition (ST-GCN 논문의 Strategy 2).

    self-link 와 neighbour 를 분리하여 2개 서브셋으로 구성.

    Returns
    -------
    A : (2, V, V) ndarray
        A[0] : self-loop only (대각선 = 1)
        A[1] : neighbours (원본 adj, 대각선 제외)
    """
    V = adj.shape[0]
    A_self = np.eye(V, dtype=adj.dtype)
    A_neigh = adj.copy()
    np.fill_diagonal(A_neigh, 0.0)
    return np.stack([A_self, A_neigh], axis=0)


def partition_spatial(
    adj: np.ndarray,
    depths: np.ndarray,
) -> np.ndarray:
    """
    Spatial configuration partition (ST-GCN 논문의 Strategy 3).

    각 엣지를 self / inward(centripetal) / outward(centrifugal) 로 분할.
    Dual-Stream-Ghost-ST-GCN 의 기본 파티션 전략.

      subset 0 : self-loop
      subset 1 : 인접 노드 중 root 에 더 *가까운* 쪽 (말단 → 중심)
      subset 2 : 인접 노드 중 root 에서 더 *먼* 쪽   (중심 → 말단)

    동일 depth(예: hip-hip 좌우 대칭)의 엣지는 inward 로 분류한다 — 양방향 엣지를
    inward 와 outward 에 동시에 넣으면 두 서브셋이 동일해지는 퇴화를 막기 위해
    한 쪽으로만 배치하는 관례를 따름.

    무한대 depth(도달 불가) 노드를 가진 엣지는 inward 로 분류
    (서브그래프 내부에서만 본다는 의미). 이는 MediaPipe 의 얼굴-몸통 단절
    상황에서도 graph conv 가 동작하도록 보장.

    Parameters
    ----------
    adj : (V, V) ndarray
        self-loop 가 *없는* 원본 인접행렬을 권장.
    depths : (V,) ndarray
        bfs_depths() 의 결과.

    Returns
    -------
    A : (3, V, V) ndarray
    """
    V = adj.shape[0]
    if depths.shape != (V,):
        raise ValueError(
            f"depths shape {depths.shape} does not match V={V}"
        )

    A_self = np.eye(V, dtype=adj.dtype)
    A_in   = np.zeros((V, V), dtype=adj.dtype)
    A_out  = np.zeros((V, V), dtype=adj.dtype)

    rows, cols = np.where(adj > 0)
    for i, j in zip(rows.tolist(), cols.tolist()):
        if i == j:
            # self-loop 가 원본에 섞여 있던 경우는 A_self 에만 반영
            continue
        d_i, d_j = depths[i], depths[j]

        # 도달 불가능한 노드를 포함하는 엣지는 inward 로 통일
        if np.isinf(d_i) or np.isinf(d_j):
            A_in[i, j] = 1.0
            continue

        if d_i > d_j:
            # i가 더 말단 → i→j 는 중심 방향 (inward)
            A_in[i, j] = 1.0
        elif d_i < d_j:
            # i가 더 중심 → i→j 는 말단 방향 (outward)
            A_out[i, j] = 1.0
        else:
            # 같은 depth(좌우 대칭 등) → 관례적으로 inward 에 배치
            A_in[i, j] = 1.0

    return np.stack([A_self, A_in, A_out], axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. K-hop adjacency
# ─────────────────────────────────────────────────────────────────────────────

def k_hop_adjacency(adj: np.ndarray, k: int) -> np.ndarray:
    """
    k-hop 도달 가능 여부를 0/1 로 표현한 인접행렬.

    A_k[i, j] = 1  ↔  i 에서 j 까지 *정확히* k 홉 이내로 도달 가능.
    수용영역(receptive field) 확장 실험용.

    Parameters
    ----------
    adj : (V, V) ndarray
        self-loop 없는 원본 인접행렬 권장. 행렬 거듭제곱을 사용.
    k : int, k >= 1

    Returns
    -------
    A_k : (V, V) ndarray  (0/1 binary)
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")

    # A + A² + ... + A^k  > 0  → 0/1 변환
    V = adj.shape[0]
    acc = np.zeros((V, V), dtype=np.float32)
    power = np.eye(V, dtype=np.float32)
    for _ in range(k):
        power = power @ adj.astype(np.float32)
        acc = acc + power
    return (acc > 0).astype(adj.dtype)


# ─────────────────────────────────────────────────────────────────────────────
# 6. Validation
# ─────────────────────────────────────────────────────────────────────────────

def validate_adjacency(A: np.ndarray, name: str = "A") -> None:
    """
    인접행렬의 기본 무결성 검증.

    체크 항목:
      - ndim ∈ {2, 3}
      - 마지막 두 축이 정사각형
      - dtype 이 float
      - NaN / inf 없음
      - 모든 원소 >= 0

    Raises
    ------
    AssertionError : 검증 실패 시 어떤 항목이 어긋났는지 메시지에 포함.
    """
    assert A.ndim in (2, 3), \
        f"[{name}] expected 2D or 3D adjacency, got ndim={A.ndim}"
    V1, V2 = A.shape[-2], A.shape[-1]
    assert V1 == V2, \
        f"[{name}] last two dims must be square, got ({V1}, {V2})"
    assert np.issubdtype(A.dtype, np.floating), \
        f"[{name}] dtype must be float, got {A.dtype}"
    assert not np.isnan(A).any(), f"[{name}] contains NaN"
    assert not np.isinf(A).any(), f"[{name}] contains Inf"
    assert (A >= 0).all(), f"[{name}] contains negative values"


# ─────────────────────────────────────────────────────────────────────────────
# 7. numpy → torch
# ─────────────────────────────────────────────────────────────────────────────

def as_torch_tensor(arr: np.ndarray, dtype=None):
    """
    numpy ndarray 를 torch.Tensor 로 변환.

    torch 는 lazy-import 한다 — 이 파일이 torch 가 없는 환경(예: 데이터 전처리
    스크립트)에서도 import 만큼은 통과하도록 하기 위함.

    Parameters
    ----------
    arr : ndarray
    dtype : torch.dtype, optional
        기본값: torch.float32

    Returns
    -------
    torch.Tensor
    """
    import torch  # 지연 import
    if dtype is None:
        dtype = torch.float32
    return torch.from_numpy(np.ascontiguousarray(arr)).to(dtype)


# ─────────────────────────────────────────────────────────────────────────────
# 8. 최상위 팩토리
# ─────────────────────────────────────────────────────────────────────────────

def build_adjacency(
    edges: Sequence[Edge],
    num_nodes: int,
    *,
    strategy: PartitionStrategy = "spatial",
    center: int = 0,
    normalize: bool = True,
    add_self_loop_before_partition: bool = False,
    return_tensor: bool = True,
):
    """
    엣지 리스트 → (K, V, V) 인접행렬을 한 번에 생성.

    `model/graph.py` 의 Graph / BoneGraph 클래스가 내부적으로 거치는 단계와
    동일한 변환을 수행한다 — 클래스 인스턴스화 없이 함수 한 번으로 끝내고
    싶을 때 사용.

    Parameters
    ----------
    edges : sequence of (src, tgt)
        무방향 그래프의 엣지 목록.
    num_nodes : int
        노드 수 V.
    strategy : {"uniform", "distance", "spatial"}, default "spatial"
        Partition 전략. "spatial" 이 ST-GCN / Dual-Stream-Ghost-ST-GCN 의 기본.
    center : int, default 0
        BFS 의 시작 노드. spatial partition 의 inward/outward 방향 기준점.
        ▶ MediaPipe 의 경우 23 (left_hip) 권장.
    normalize : bool, default True
        D⁻¹ A 행 정규화 적용 여부.
    add_self_loop_before_partition : bool, default False
        True 이면 partition 전에 원본 adj 에 self-loop 을 추가.
        spatial partition 은 별도 self-loop 서브셋을 따로 만들므로 False 권장.
        uniform partition 도 내부에서 self-loop 을 처리하므로 False 권장.
    return_tensor : bool, default True
        True : torch.Tensor (float32) 반환
        False: numpy.ndarray (float32) 반환

    Returns
    -------
    A : (K, V, V)
        - strategy="uniform"  : K = 1
        - strategy="distance" : K = 2
        - strategy="spatial"  : K = 3

    Examples
    --------
    >>> edges = [(0,1),(1,2),(2,3),(3,4)]
    >>> A = build_adjacency(edges, 5, strategy="spatial", center=0)
    >>> A.shape
    torch.Size([3, 5, 5])
    """
    # [1] 기본 0/1 인접행렬
    A0 = edges_to_adjacency(edges, num_nodes=num_nodes, directed=False)
    if add_self_loop_before_partition:
        A0 = add_self_loops(A0)

    # [2] partition
    if strategy == "uniform":
        A = partition_uniform(A0)
    elif strategy == "distance":
        A = partition_distance(A0, root=center)
    elif strategy == "spatial":
        depths = bfs_depths(A0, root=center)
        A = partition_spatial(A0, depths)
    else:
        raise ValueError(
            f"Unknown strategy '{strategy}'. "
            f"Expected one of: 'uniform', 'distance', 'spatial'."
        )

    # [3] subset 별 정규화
    if normalize:
        A = np.stack([row_normalize(A[k]) for k in range(A.shape[0])], axis=0)

    # [4] 검증
    validate_adjacency(A, name=f"A({strategy})")

    # [5] 반환 형식
    return as_torch_tensor(A) if return_tensor else A.astype(np.float32)


# ─────────────────────────────────────────────────────────────────────────────
# 9. 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("utils/adjacency.py  동작 확인")
    print("=" * 60)

    # ── 작은 toy 그래프: 0-1-2-3 체인 ───────────────────────────────────────
    toy_edges = [(0, 1), (1, 2), (2, 3)]
    V = 4

    print("\n[1] edges_to_adjacency()")
    A0 = edges_to_adjacency(toy_edges, num_nodes=V)
    print(A0)
    assert A0.shape == (4, 4)
    assert A0[0, 1] == 1 and A0[1, 0] == 1  # 대칭

    print("\n[2] bfs_depths(root=0)")
    d = bfs_depths(A0, root=0)
    print(d)
    assert (d == np.array([0, 1, 2, 3], dtype=np.float32)).all()

    print("\n[3] partition_spatial()")
    A_sp = partition_spatial(A0, d)
    print(f"shape: {A_sp.shape}")
    assert A_sp.shape == (3, 4, 4)
    # subset 0 = self-loop
    assert (A_sp[0] == np.eye(4)).all()
    # subset 1 (inward) : 1→0, 2→1, 3→2
    assert A_sp[1, 1, 0] == 1 and A_sp[1, 2, 1] == 1 and A_sp[1, 3, 2] == 1
    # subset 2 (outward): 0→1, 1→2, 2→3
    assert A_sp[2, 0, 1] == 1 and A_sp[2, 1, 2] == 1 and A_sp[2, 2, 3] == 1
    print("  ✓ self / inward / outward 분할 정상")

    print("\n[4] row_normalize()")
    A_norm = row_normalize(A_sp[2])  # outward 만 정규화 확인
    print(A_norm)
    row_sums = A_norm.sum(axis=1)
    # leaf 노드(3) 는 outward 가 없으므로 row sum 이 0
    assert np.allclose(row_sums[:3], 1.0), f"row sums: {row_sums}"

    print("\n[5] symmetric_normalize()")
    A_sym = symmetric_normalize(add_self_loops(A0))
    print(A_sym)
    # 대칭성 확인
    assert np.allclose(A_sym, A_sym.T), "대칭 정규화 결과가 대칭이 아님"
    print("  ✓ 대칭 정규화 결과가 대칭")

    print("\n[6] k_hop_adjacency(k=2)")
    A_k = k_hop_adjacency(A0, k=2)
    print(A_k)
    # 2-hop 이내 도달성 (A + A²): 무방향 그래프에서는 i→j→i 같은
    # 자기 자신으로 돌아오는 경로도 2-hop 으로 잡혀 대각선이 1이 된다.
    # leaf 노드(0, 3) 끼리는 4-hop 거리라 0 으로 남는다.
    expected = (np.array([
        [1, 1, 1, 0],
        [1, 1, 1, 1],
        [1, 1, 1, 1],
        [0, 1, 1, 1],
    ], dtype=np.float32))
    assert (A_k == expected).all(), f"k_hop 결과 불일치\n{A_k}\nvs\n{expected}"
    print("  ✓ 2-hop 도달성 정상 (cycle 포함)")

    # ── 최상위 팩토리 검증 ───────────────────────────────────────────────
    print("\n[7] build_adjacency() — 3가지 전략")
    for strat in ("uniform", "distance", "spatial"):
        A = build_adjacency(
            toy_edges, num_nodes=V,
            strategy=strat, center=0, normalize=True,
            return_tensor=False,
        )
        expected_K = {"uniform": 1, "distance": 2, "spatial": 3}[strat]
        assert A.shape == (expected_K, V, V), \
            f"{strat}: expected ({expected_K},{V},{V}), got {A.shape}"
        validate_adjacency(A, name=strat)
        print(f"  ✓ strategy='{strat}'  →  shape {A.shape}")

    # ── torch 변환 ───────────────────────────────────────────────────────
    print("\n[8] as_torch_tensor()")
    A_torch = build_adjacency(
        toy_edges, num_nodes=V,
        strategy="spatial", center=0, return_tensor=True,
    )
    print(f"  type={type(A_torch).__name__}, "
          f"shape={tuple(A_torch.shape)}, dtype={A_torch.dtype}")
    assert tuple(A_torch.shape) == (3, 4, 4)

    # ── MediaPipe 시나리오 ─────────────────────────────────────────────────
    print("\n[9] MediaPipe Joint 그래프 시뮬레이션 (33 nodes, 35 edges)")
    MEDIAPIPE_EDGES = [
        (0,1),(1,2),(2,3),(3,7),
        (0,4),(4,5),(5,6),(6,8),
        (9,10),
        (11,12),(11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
        (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
        (11,23),(12,24),(23,24),
        (23,25),(25,27),(27,29),(27,31),(29,31),
        (24,26),(26,28),(28,30),(28,32),(30,32),
    ]
    assert len(MEDIAPIPE_EDGES) == 35, "MediaPipe edges 개수 오류"
    A_joint = build_adjacency(
        MEDIAPIPE_EDGES, num_nodes=33,
        strategy="spatial", center=23, normalize=True,
        return_tensor=True,
    )
    print(f"  A_joint shape: {tuple(A_joint.shape)}  (expected (3, 33, 33))")
    assert tuple(A_joint.shape) == (3, 33, 33)

    # 얼굴 서브그래프(0~10) 가 hip(23)과 단절 → 일부 노드 depth = inf
    A0_mp = edges_to_adjacency(MEDIAPIPE_EDGES, num_nodes=33)
    d_mp = bfs_depths(A0_mp, root=23)
    n_inf = int(np.isinf(d_mp).sum())
    print(f"  hip(23) 으로부터 도달 불가 노드: {n_inf} 개 "
          f"(MediaPipe 얼굴-몸통 단절 — 정상)")
    assert n_inf > 0, "MediaPipe 토폴로지에서 단절 노드가 있어야 함"

    print("\n" + "=" * 60)
    print("✓ 모든 검증 통과 — utils/adjacency.py 정상 동작")
    print("=" * 60)
