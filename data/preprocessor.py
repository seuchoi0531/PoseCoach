"""
data/preprocessor.py
====================
(T, 33, 4) landmark 배열 → Dual-Stream 모델 입력 텐서 변환 모듈.

Dual-Stream Ghost-ST-GCN 파이프라인의 네 번째 단계.

  영상 파일
      → extractor.py      (프레임 → 랜드마크)
      → annotator.py      (구간 타임스탬프 적용)
      → filter.py         (품질 낮은 구간 제외)
      → preprocessor.py   ◀── (정규화 + bone + 윈도우)  ← 여기
      → dataset.py        (Dataset / DataLoader)

이 모듈은 다음을 담당합니다.
  1. visibility 마스킹        vis < threshold 인 관절 좌표를 0 으로 처리
  2. hip-center 정규화        hip 중점을 원점으로 평행이동
  3. torso-length 스케일링    어깨-골반 간 거리로 나눠 카메라 거리 보정
  4. EMA 평활화               프레임 간 jitter 감소 (적응형: 가려진 관절은 α 낮춤)
  5. bone vector 계산         smoothed joint 좌표의 차분 (끝 − 시작)
  6. 슬라이딩 윈도우 버퍼    실시간: deque push-pop / 오프라인: stride 슬라이싱
  7. 모델 입력 텐서 생성      (C, T, V, 1) float32 — 배치 차원 N 은 dataset 에서 추가

── 처리 순서 (학습/추론 완전 동일) ──────────────────────────────
  raw (T,33,4)
    → apply_visibility_mask()   (T,33,3)
    → normalize_joints()        (T,33,3)   hip-center + torso-scale
    → EMAFilter.step()          (T,33,3)   adaptive EMA smoothing
    → compute_bones()           (T,32,3)   bone vector
    → sliding window            (T,33,3) / (T,32,3)  윈도우별 슬라이스
    → to_model_tensor()         (3,T,33,1) / (3,T,35,1)  모델 입력

── 출력 텐서 형식 ────────────────────────────────────────────────
  joint_tensor  : (3, T, 33, 1)   float32
  bone_tensor   : (3, T, NUM_BONES, 1)   float32
     C=3  (x, y, z)
     T    window_size (예: 60)
     V    33 joints / 32 bones
     M=1  단일 인물

  모델이 기대하는 배치 입력:
     joint_batch : (N, 3, T, 33, 1)
     bone_batch  : (N, 3, T, NUM_BONES, 1)
  → dataset.py 가 N 차원을 추가해줍니다 (np.stack 또는 DataLoader collate).

── MediaPipe 33-Joint Skeleton (bone edges) ─────────────────────
  인덱스 참조: https://developers.google.com/mediapipe/solutions/vision/pose_landmarker
  아래 32개 엣지는 MediaPipe skeleton 의 물리적 연결 구조를 따릅니다.
  각 엣지 (src, dst) → bone vector = joint[dst] - joint[src]
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Iterator

import numpy as np

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────────────────────

NUM_JOINTS: int = 33   # MediaPipe Pose landmark 수
NUM_BONES:  int = 35   # MediaPipe 공식 POSE_CONNECTIONS 수 (아래 BONE_EDGES 길이)

# MediaPipe Pose skeleton — 35개 물리적 연결 엣지
# 출처: mediapipe/python/solutions/pose.py POSE_CONNECTIONS
# (src_idx, dst_idx)  → bone vector = joint[dst] - joint[src]
#
# 노드 인덱스 요약:
#   0=코, 1=왼눈내, 2=왼눈, 3=왼눈외, 4=오른눈내, 5=오른눈, 6=오른눈외
#   7=왼귀, 8=오른귀, 9=입왼쪽, 10=입오른쪽
#   11=왼어깨, 12=오른어깨, 13=왼팔꿈치, 14=오른팔꿈치
#   15=왼손목, 16=오른손목, 17=왼새끼, 18=오른새끼
#   19=왼검지, 20=오른검지, 21=왼엄지, 22=오른엄지
#   23=왼고관절, 24=오른고관절, 25=왼무릎, 26=오른무릎
#   27=왼발목, 28=오른발목, 29=왼발꿈치, 30=오른발꿈치
#   31=왼발끝, 32=오른발끝
BONE_EDGES: list[tuple[int, int]] = [
    # 얼굴 (8개)
    (0,  1), (1,  2), (2,  3), (3,  7),   # 코→왼눈내→왼눈→왼눈외→왼귀
    (0,  4), (4,  5), (5,  6), (6,  8),   # 코→오른눈내→오른눈→오른눈외→오른귀
    # 입 (1개)
    (9,  10),
    # 몸통 상부 (1개)
    (11, 12),                              # 양 어깨
    # 왼팔 (6개)
    (11, 13), (13, 15),                    # 왼어깨→팔꿈치→손목
    (15, 17), (17, 19), (19, 15),          # 손목→새끼→검지→손목 (손 루프)
    (15, 21),                              # 손목→엄지
    # 오른팔 (6개)
    (12, 14), (14, 16),                    # 오른어깨→팔꿈치→손목
    (16, 18), (18, 20), (20, 16),          # 손목→새끼→검지→손목 (손 루프)
    (16, 22),                              # 손목→엄지
    # 몸통 하부 (3개)
    (11, 23), (12, 24),                    # 어깨→고관절 (좌/우)
    (23, 24),                              # 양 고관절
    # 왼다리 (5개)
    (23, 25), (25, 27),                    # 고관절→무릎→발목
    (27, 29), (29, 31), (27, 31),          # 발목→발꿈치→발끝→발목 (발 루프)
    # 오른다리 (5개)
    (24, 26), (26, 28),                    # 고관절→무릎→발목
    (28, 30), (30, 32), (28, 32),          # 발목→발꿈치→발끝→발목 (발 루프)
]

# torso-scale 계산에 사용할 관절 인덱스
_LEFT_SHOULDER  = 11
_RIGHT_SHOULDER = 12
_LEFT_HIP       = 23
_RIGHT_HIP      = 24

# 실수 안전값
_EPS = 1e-6


# ──────────────────────────────────────────────────────────────
# 1. 저수준 처리 함수 (순수 NumPy, 벡터화)
# ──────────────────────────────────────────────────────────────

def apply_visibility_mask(
    joints: np.ndarray,
    visibility: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """
    visibility < threshold 인 관절의 x,y,z 를 0 으로 만듦.

    가려진 관절은 0 좌표를 가지므로 bone vector 에서도
    자동으로 해당 세그먼트가 0 이 됩니다.

    Parameters
    ----------
    joints     : (J, 3) 또는 (T, J, 3)   x,y,z
    visibility : (J,)   또는 (T, J)       0~1
    threshold  : 이 값 미만이면 마스킹

    Returns
    -------
    masked joints — joints 와 동일한 shape, float32
    """
    joints = np.asarray(joints, dtype=np.float32)
    vis    = np.asarray(visibility, dtype=np.float32)

    mask = vis < threshold                          # bool, (..., J)
    # joints 의 마지막 두 축이 (J, 3) 이므로 mask 에 축 추가
    out = joints.copy()
    out[mask] = 0.0
    return out


def normalize_joints(joints: np.ndarray) -> np.ndarray:
    """
    Hip-center 정규화 + torso-length 스케일링.

    Step 1 — hip-center 를 원점으로:
        hip_center = (joint[23] + joint[24]) / 2
        joints     = joints - hip_center

    Step 2 — torso length 로 나누기:
        torso = mean(||shoulder - hip||)  (좌우 평균)
        joints = joints / (torso + eps)

    카메라까지의 거리 변화, 사람 키 차이를 제거합니다.

    Parameters
    ----------
    joints : (J, 3) 또는 (T, J, 3)

    Returns
    -------
    정규화된 joints — 동일 shape, float32
    """
    joints = np.asarray(joints, dtype=np.float32)
    single = joints.ndim == 2         # (J, 3) vs (T, J, 3)
    if single:
        joints = joints[np.newaxis]   # → (1, J, 3)

    # Step 1: hip-center
    hip_center = (
        joints[:, _LEFT_HIP,  :] + joints[:, _RIGHT_HIP, :]
    ) / 2.0                           # (T, 3)
    joints = joints - hip_center[:, np.newaxis, :]  # broadcast (T, J, 3)

    # Step 2: torso-length
    # 왼쪽: 어깨(11) ~ 고관절(23), 오른쪽: 어깨(12) ~ 고관절(24)
    torso_l = np.linalg.norm(
        joints[:, _LEFT_SHOULDER,  :] - joints[:, _LEFT_HIP,  :], axis=-1
    )  # (T,)
    torso_r = np.linalg.norm(
        joints[:, _RIGHT_SHOULDER, :] - joints[:, _RIGHT_HIP, :], axis=-1
    )  # (T,)
    torso = (torso_l + torso_r) / 2.0 + _EPS   # (T,)

    joints = joints / torso[:, np.newaxis, np.newaxis]

    if single:
        joints = joints[0]
    return joints


def compute_bones(joints: np.ndarray) -> np.ndarray:
    """
    BONE_EDGES 에 따라 bone vector 를 계산.

    bone[i] = joint[dst_i] − joint[src_i]

    Parameters
    ----------
    joints : (J, 3) 또는 (T, J, 3)

    Returns
    -------
    bones : (32, 3) 또는 (T, 32, 3)  float32
    """
    joints = np.asarray(joints, dtype=np.float32)
    single = joints.ndim == 2
    if single:
        joints = joints[np.newaxis]   # → (1, J, 3)

    src_idx = [e[0] for e in BONE_EDGES]
    dst_idx = [e[1] for e in BONE_EDGES]

    bones = joints[:, dst_idx, :] - joints[:, src_idx, :]  # (T, 32, 3)

    if single:
        bones = bones[0]
    return bones


def to_model_tensor(seq: np.ndarray) -> np.ndarray:
    """
    (T, V, 3) → (3, T, V, 1)  float32

    모델이 기대하는 (C, T, V, M) 형식으로 전치.
    M=1 (단일 인물)은 마지막 축으로 추가합니다.
    DataLoader 의 collate 가 N 배치 차원을 앞에 추가해줍니다.

    Parameters
    ----------
    seq : (T, V, 3)

    Returns
    -------
    tensor : (3, T, V, 1)  float32
    """
    seq = np.asarray(seq, dtype=np.float32)        # (T, V, 3)
    tensor = seq.transpose(2, 0, 1)                # (3, T, V)
    tensor = tensor[:, :, :, np.newaxis]           # (3, T, V, 1)
    return tensor


# ──────────────────────────────────────────────────────────────
# 2. EMA 평활화 (프레임 간 jitter 감소)
# ──────────────────────────────────────────────────────────────

class EMAFilter:
    """
    지수 이동 평균(EMA) 평활화 필터.

    일반 EMA:
        smoothed = α * current + (1-α) * prev

    적응형 EMA (adaptive=True, 기본):
        α_eff = α * visibility
        smoothed = α_eff * current + (1-α_eff) * prev

        visibility 가 낮은(가려진) 관절은 α_eff 가 작아져
        이전 히스토리에 더 의존합니다. 자막 등으로 간헐적으로 가려진
        관절이 큰 폭으로 튀는 것을 막아줍니다.

    학습/추론 일관성:
        PosePreprocessor.update() 와 preprocess_video_sequence() 에서
        동일한 alpha, adaptive 설정을 사용해야 합니다.
        (학습 시 EMA 없이, 추론 시에만 EMA 적용하면 도메인 미스매치 발생)

    Parameters
    ----------
    alpha    : EMA 계수 (0~1). 높을수록 현재 프레임에 가중, 낮을수록 부드러움.
               0.5 = 균형, 0.3 = 부드러움, 0.7 = 반응성
    num_joints : 관절 수 (기본 33)
    adaptive : True 이면 visibility 적응형 EMA 사용
    """

    def __init__(
        self,
        alpha: float = 0.5,
        num_joints: int = NUM_JOINTS,
        adaptive: bool = True,
    ):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"EMA alpha 는 [0, 1] 이어야 합니다: {alpha}")
        self.alpha     = float(alpha)
        self.adaptive  = adaptive
        self.num_joints = num_joints

        # 이전 smoothed 값. None 이면 아직 초기화 전.
        self._state: np.ndarray | None = None   # (J, 3)

    # ── 단일 프레임 처리 ────────────────────────────────────────

    def step(
        self,
        joints: np.ndarray,
        visibility: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        단일 프레임 joints 를 EMA 평활화.

        첫 번째 호출은 현재 프레임으로 상태를 초기화 (cold-start).

        Parameters
        ----------
        joints     : (J, 3) float32
        visibility : (J,)   float32, 0~1.  adaptive=True 이면 필수.

        Returns
        -------
        smoothed joints : (J, 3) float32
        """
        joints = np.asarray(joints, dtype=np.float32)

        if self._state is None:
            self._state = joints.copy()
            return joints.copy()

        if self.adaptive and visibility is not None:
            vis = np.asarray(visibility, dtype=np.float32).clip(0.0, 1.0)
            alpha_eff = (self.alpha * vis)[:, np.newaxis]   # (J, 1) broadcast
        else:
            alpha_eff = self.alpha

        self._state = alpha_eff * joints + (1.0 - alpha_eff) * self._state
        return self._state.copy()

    # ── 시퀀스 일괄 처리 (오프라인 전처리용) ────────────────────

    def apply_sequence(
        self,
        joints_seq: np.ndarray,
        visibility_seq: np.ndarray | None = None,
    ) -> np.ndarray:
        """
        (T, J, 3) 전체 시퀀스에 EMA 를 프레임 순서대로 적용.

        각 영상의 첫 번째 프레임에서 상태를 초기화합니다.

        Parameters
        ----------
        joints_seq     : (T, J, 3)
        visibility_seq : (T, J)  또는 None

        Returns
        -------
        smoothed_seq : (T, J, 3)
        """
        self.reset()
        T = joints_seq.shape[0]
        out = np.empty_like(joints_seq)
        for t in range(T):
            vis = visibility_seq[t] if visibility_seq is not None else None
            out[t] = self.step(joints_seq[t], vis)
        return out

    def reset(self) -> None:
        """EMA 상태 초기화 (새 영상 또는 새 인물 처리 시 호출)."""
        self._state = None


# ──────────────────────────────────────────────────────────────
# 3. PosePreprocessor — 실시간 슬라이딩 윈도우 버퍼
# ──────────────────────────────────────────────────────────────

class PosePreprocessor:
    """
    실시간 카메라 루프에서 프레임을 한 장씩 받아 윈도우 텐서를 생성.

    사용 흐름 (inference/realtime.py):
    ----------------------------------
    >>> prep = PosePreprocessor(window_size=60)
    >>> while True:
    ...     frame = camera.read()
    ...     landmarks = mediapipe.process(frame)
    ...     result = prep.update(landmarks_array)   # (33, 4) 배열
    ...     if result is not None:
    ...         joint_t, bone_t = result            # (3,60,33,1), (3,60,32,1)
    ...         output = model(joint_t[None], bone_t[None])  # N=1 배치

    처리 순서 (학습과 동일):
        raw (33, 4)
          → 마스킹 → 정규화 → EMA → bone
          → deque push
          → 윈도우가 꽉 차면 텐서 반환

    Parameters
    ----------
    window_size     : 슬라이딩 윈도우 프레임 수 (기본 60)
    vis_threshold   : visibility 마스킹 임계값 (기본 0.5)
    ema_alpha       : EMA 계수 (기본 0.5)
    adaptive_ema    : 적응형 EMA 사용 여부 (기본 True)
    """

    def __init__(
        self,
        window_size: int = 60,
        vis_threshold: float = 0.5,
        ema_alpha: float = 0.5,
        adaptive_ema: bool = True,
    ):
        self.window_size   = window_size
        self.vis_threshold = vis_threshold

        self._ema    = EMAFilter(alpha=ema_alpha, adaptive=adaptive_ema)
        # deque 에는 전처리 완료된 (joint (33,3), bone (32,3)) 튜플 저장
        self._buffer: deque[tuple[np.ndarray, np.ndarray]] = deque(
            maxlen=window_size
        )

    # ── 단일 프레임 처리 ────────────────────────────────────────

    def update(
        self,
        landmark_frame: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        landmark 1 프레임을 처리하고 윈도우 텐서 반환.

        Parameters
        ----------
        landmark_frame : (33, 4) float32  — extractor 의 단일 프레임 슬라이스
                         axis 1: (x, y, z, visibility)

        Returns
        -------
        (joint_tensor, bone_tensor) 또는 None
            joint_tensor : (3, T, 33, 1) float32
            bone_tensor  : (3, T, NUM_BONES, 1) float32
            윈도우가 아직 꽉 차지 않았으면 None.
        """
        frame = np.asarray(landmark_frame, dtype=np.float32)
        if frame.shape != (NUM_JOINTS, 4):
            raise ValueError(
                f"landmark_frame shape 이 ({NUM_JOINTS}, 4) 여야 합니다. "
                f"받은 값: {frame.shape}"
            )

        joints = frame[:, :3]          # (33, 3)
        vis    = frame[:, 3]           # (33,)

        # 처리 파이프라인 (학습과 동일한 순서)
        joints = apply_visibility_mask(joints, vis, self.vis_threshold)
        joints = normalize_joints(joints)
        joints = self._ema.step(joints, visibility=vis)
        bones  = compute_bones(joints)

        self._buffer.append((joints, bones))

        if len(self._buffer) < self.window_size:
            return None

        # 윈도우 완성 → 텐서 변환
        joint_seq = np.stack([f[0] for f in self._buffer], axis=0)  # (T, 33, 3)
        bone_seq  = np.stack([f[1] for f in self._buffer], axis=0)  # (T, 32, 3)

        return to_model_tensor(joint_seq), to_model_tensor(bone_seq)

    # ── 상태 초기화 ────────────────────────────────────────────

    def reset(self) -> None:
        """
        윈도우 버퍼와 EMA 상태를 모두 초기화.

        촬영 대상이 바뀌거나, 추론을 처음부터 다시 시작할 때 호출.
        EMA 를 초기화하지 않으면 이전 인물의 자세가 현재 자세에 섞임.
        """
        self._buffer.clear()
        self._ema.reset()

    @property
    def buffer_size(self) -> int:
        """현재 버퍼에 쌓인 프레임 수."""
        return len(self._buffer)

    @property
    def ready(self) -> bool:
        """윈도우가 꽉 찬(= 추론 준비 완료) 상태인지."""
        return len(self._buffer) == self.window_size


# ──────────────────────────────────────────────────────────────
# 4. preprocess_video_sequence — 오프라인 배치 처리
# ──────────────────────────────────────────────────────────────

def preprocess_video_sequence(
    landmark_array: np.ndarray,
    window_size: int = 60,
    stride: int = 30,
    vis_threshold: float = 0.5,
    ema_alpha: float = 0.5,
    adaptive_ema: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """
    (T_total, 33, 4) landmark 배열 → 슬라이딩 윈도우 텐서 배열.

    학습 데이터셋 구축 시 사용. 한 구간(Segment)에 대해 여러 윈도우를 생성.

    처리 순서는 PosePreprocessor.update() 와 완전히 동일합니다.
    학습/추론 도메인 갭을 방지하려면 ema_alpha, adaptive_ema 를
    inference/realtime.py 의 PosePreprocessor 설정과 맞춰야 합니다.

    Parameters
    ----------
    landmark_array : (T_total, 33, 4) float32
        extractor / filter 를 통과한 구간의 랜드마크 배열
    window_size    : 윈도우 하나의 프레임 수 (기본 60)
    stride         : 윈도우 이동 간격 (기본 30, 50% 오버랩)
    vis_threshold  : visibility 마스킹 임계값
    ema_alpha      : EMA 계수 (realtime.py 의 PosePreprocessor 와 일치시킬 것)
    adaptive_ema   : 적응형 EMA 사용 여부 (realtime.py 와 일치시킬 것)

    Returns
    -------
    joint_windows : (W, 3, T, 33, 1) float32   W = 윈도우 수
    bone_windows  : (W, 3, T, NUM_BONES, 1) float32

    W = max(0, (T_total - window_size) // stride + 1)
    """
    arr = np.asarray(landmark_array, dtype=np.float32)
    T_total = arr.shape[0]

    if T_total < window_size:
        logger.warning(
            "전체 프레임 수(%d) < window_size(%d) — 빈 배열 반환",
            T_total, window_size,
        )
        return (
            np.zeros((0, 3, window_size, NUM_JOINTS, 1), dtype=np.float32),
            np.zeros((0, 3, window_size, NUM_BONES,  1), dtype=np.float32),
        )

    # ── 전체 프레임에 파이프라인 적용 (EMA는 프레임 순서대로) ──
    joints_all = arr[:, :, :3]   # (T_total, 33, 3)
    vis_all    = arr[:, :, 3]    # (T_total, 33)

    # visibility 마스킹 + 정규화 (배치 처리)
    masked  = apply_visibility_mask(joints_all, vis_all, vis_threshold)  # (T, 33, 3)
    normed  = normalize_joints(masked)                                    # (T, 33, 3)

    # EMA: 프레임 순서가 중요하므로 순차 처리
    ema = EMAFilter(alpha=ema_alpha, adaptive=adaptive_ema)
    smoothed = ema.apply_sequence(normed, vis_all)                        # (T, 33, 3)

    # bone 계산 (배치 처리)
    bones_all = compute_bones(smoothed)                                   # (T, 32, 3)

    # ── 슬라이딩 윈도우 슬라이싱 ───────────────────────────────
    starts = range(0, T_total - window_size + 1, stride)
    joint_windows = []
    bone_windows  = []

    for s in starts:
        e = s + window_size
        jw = to_model_tensor(smoothed [s:e])   # (3, T, 33, 1)
        bw = to_model_tensor(bones_all[s:e])   # (3, T, NUM_BONES, 1)
        joint_windows.append(jw)
        bone_windows.append(bw)

    if not joint_windows:
        return (
            np.zeros((0, 3, window_size, NUM_JOINTS, 1), dtype=np.float32),
            np.zeros((0, 3, window_size, NUM_BONES,  1), dtype=np.float32),
        )

    j_arr = np.stack(joint_windows, axis=0)   # (W, 3, T, 33, 1)
    b_arr = np.stack(bone_windows,  axis=0)   # (W, 3, T, NUM_BONES, 1)

    logger.debug(
        "preprocess_video_sequence: T=%d → W=%d windows (stride=%d)",
        T_total, len(joint_windows), stride,
    )
    return j_arr, b_arr


# ──────────────────────────────────────────────────────────────
# 5. 구간 일괄 처리 유틸리티 (filter → preprocessor 체이닝)
# ──────────────────────────────────────────────────────────────

def preprocess_segments(
    filtered_stream,
    window_size: int = 60,
    stride: int = 30,
    vis_threshold: float = 0.5,
    ema_alpha: float = 0.5,
    adaptive_ema: bool = True,
) -> Iterator[tuple[object, np.ndarray, np.ndarray]]:
    """
    filter.py 의 filter_stream 출력을 그대로 받아 슬라이딩 윈도우 텐서를 yield.

    Yields
    ------
    (segment, joint_windows, bone_windows)
        segment       : Segment 객체 (라벨 정보 포함)
        joint_windows : (W, 3, T, 33, 1) float32
        bone_windows  : (W, 3, T, NUM_BONES, 1) float32

    빈 윈도우(W=0)인 구간은 건너뜁니다.

    사용 예시:
    ----------
    >>> for seg, jw, bw in preprocess_segments(
    ...         qf.filter_stream(extractor.extract_from_annotations(sbv, resolver)),
    ...         window_size=60, stride=30):
    ...     # jw: (W, 3, 60, 33, 1), bw: (W, 3, 60, 32, 1)
    ...     label_index = seg.label_index
    ...     ...  # dataset 에 저장
    """
    for seg, arr, _meta in filtered_stream:
        jw, bw = preprocess_video_sequence(
            arr,
            window_size=window_size,
            stride=stride,
            vis_threshold=vis_threshold,
            ema_alpha=ema_alpha,
            adaptive_ema=adaptive_ema,
        )
        if jw.shape[0] == 0:
            logger.info("윈도우 없음, 건너뜀: %s [%s]", seg.video_id, seg.label)
            continue
        yield seg, jw, bw


# ──────────────────────────────────────────────────────────────
# 6. 데이터 증강 (오프라인 학습용)
# ──────────────────────────────────────────────────────────────

def augment_joints(
    joints: np.ndarray,
    *,
    flip: bool = False,
    noise_std: float = 0.0,
    time_scale: float = 1.0,
) -> np.ndarray:
    """
    학습용 데이터 증강.  preprocessor.py 외부(dataset.py 등)에서 호출.

    Parameters
    ----------
    joints      : (T, J, 3) — normalize_joints() 출력
    flip        : True 이면 좌우 반전 (관절 인덱스 스왑 포함)
    noise_std   : 가우시안 노이즈 표준편차 (권장 0.01~0.02)
    time_scale  : 시간축 리샘플링 비율 (0.8~1.2). 1.0 이면 변환 없음.

    Returns
    -------
    augmented joints : (T', J, 3)  T' 는 time_scale 에 따라 달라질 수 있음
    """
    joints = np.asarray(joints, dtype=np.float32).copy()

    # ── 좌우 반전 ──────────────────────────────────────────────
    if flip:
        # x 좌표 반전
        joints[:, :, 0] = -joints[:, :, 0]

        # 좌우 관절 인덱스 스왑 (MediaPipe 33-joint 기준)
        FLIP_PAIRS = [
            (1, 4),   # 왼눈내 ↔ 오른눈내
            (2, 5),   # 왼눈   ↔ 오른눈
            (3, 6),   # 왼눈외 ↔ 오른눈외
            (7, 8),   # 왼귀   ↔ 오른귀
            (9, 10),  # 입왼쪽 ↔ 입오른쪽
            (11, 12), # 왼어깨 ↔ 오른어깨
            (13, 14), # 왼팔꿈치 ↔ 오른팔꿈치
            (15, 16), # 왼손목 ↔ 오른손목
            (17, 18), # 왼새끼 ↔ 오른새끼
            (19, 20), # 왼검지 ↔ 오른검지
            (21, 22), # 왼엄지 ↔ 오른엄지
            (23, 24), # 왼고관절 ↔ 오른고관절
            (25, 26), # 왼무릎 ↔ 오른무릎
            (27, 28), # 왼발목 ↔ 오른발목
            (29, 30), # 왼발꿈치 ↔ 오른발꿈치
            (31, 32), # 왼발끝 ↔ 오른발끝
        ]
        for l, r in FLIP_PAIRS:
            joints[:, [l, r], :] = joints[:, [r, l], :]

    # ── 가우시안 노이즈 ────────────────────────────────────────
    if noise_std > 0.0:
        joints += np.random.normal(0.0, noise_std, joints.shape).astype(np.float32)

    # ── 시간축 리샘플링 ────────────────────────────────────────
    if abs(time_scale - 1.0) > 1e-4:
        T = joints.shape[0]
        T_new = max(1, int(round(T * time_scale)))
        old_idx = np.linspace(0, T - 1, T_new)
        new_joints = np.zeros((T_new, joints.shape[1], joints.shape[2]),
                               dtype=np.float32)
        for j in range(joints.shape[1]):
            for c in range(3):
                new_joints[:, j, c] = np.interp(
                    old_idx,
                    np.arange(T),
                    joints[:, j, c],
                )
        joints = new_joints

    return joints


# ──────────────────────────────────────────────────────────────
# smoke test
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    rng = np.random.default_rng(42)

    def _make_landmarks(T: int, vis: float = 0.9) -> np.ndarray:
        """(T, 33, 4) 더미 landmark 배열 생성."""
        arr = rng.uniform(0.2, 0.8, (T, NUM_JOINTS, 4)).astype(np.float32)
        arr[:, :, 3] = vis
        return arr

    # ── [1] 저수준 함수 ─────────────────────────────────────────
    print("\n[1] 저수준 함수 검증")
    raw = _make_landmarks(1)           # (1, 33, 4)
    j   = raw[0, :, :3]               # (33, 3)
    v   = raw[0, :,  3]               # (33,)

    # visibility mask
    v_low = v.copy(); v_low[:5] = 0.1
    masked = apply_visibility_mask(j, v_low, threshold=0.5)
    assert np.all(masked[:5] == 0), "저visibility 관절이 마스킹 안 됨"
    assert not np.all(masked[5:] == 0), "정상 관절이 마스킹됨"
    print("  apply_visibility_mask OK")

    # normalize
    normed = normalize_joints(j)
    hip_center = (normed[_LEFT_HIP] + normed[_RIGHT_HIP]) / 2
    assert np.allclose(hip_center, 0.0, atol=1e-5), f"hip_center 가 0 이 아님: {hip_center}"
    print(f"  normalize_joints OK  (hip_center≈{hip_center})")

    # compute_bones
    bones = compute_bones(j)
    assert bones.shape == (NUM_BONES, 3), f"bone shape 오류: {bones.shape}"
    b0 = j[BONE_EDGES[0][1]] - j[BONE_EDGES[0][0]]
    assert np.allclose(bones[0], b0), "bone[0] 계산 오류"
    print(f"  compute_bones OK  shape={bones.shape}")

    # to_model_tensor
    seq = rng.random((60, 33, 3)).astype(np.float32)
    t   = to_model_tensor(seq)
    assert t.shape == (3, 60, 33, 1)
    assert np.allclose(t[:, 5, 10, 0], seq[5, 10, :])
    print(f"  to_model_tensor OK  shape={t.shape}")

    # ── [2] 배치 처리 (T 차원) ──────────────────────────────────
    print("\n[2] 배치 처리 (T=10)")
    T = 10
    joints_T = rng.uniform(0.2, 0.8, (T, NUM_JOINTS, 3)).astype(np.float32)
    vis_T    = np.full((T, NUM_JOINTS), 0.9, dtype=np.float32)

    normed_T = normalize_joints(joints_T)
    hip_c_T  = (normed_T[:, _LEFT_HIP] + normed_T[:, _RIGHT_HIP]) / 2
    assert np.allclose(hip_c_T, 0.0, atol=1e-5), "배치 hip_center 오류"

    bones_T = compute_bones(normed_T)
    assert bones_T.shape == (T, NUM_BONES, 3)
    print(f"  normalize(T) OK, compute_bones(T) OK  bones shape={bones_T.shape}")

    # ── [3] EMAFilter ───────────────────────────────────────────
    print("\n[3] EMAFilter")
    ema = EMAFilter(alpha=0.5, adaptive=True)

    # cold-start: 첫 호출은 입력 그대로
    j0 = rng.random((NUM_JOINTS, 3)).astype(np.float32)
    s0 = ema.step(j0)
    assert np.allclose(s0, j0), "cold-start 이 입력과 달라야 함"
    print("  cold-start OK")

    # 적응형: vis=0 인 관절은 이전 상태 유지
    j1   = rng.random((NUM_JOINTS, 3)).astype(np.float32)
    vis1 = np.ones(NUM_JOINTS, dtype=np.float32)
    vis1[0] = 0.0    # 0번 관절 완전 가림
    s1   = ema.step(j1, vis1)
    # 0번 관절 α_eff = 0.5*0 = 0 → smoothed ≈ prev (s0[0])
    assert np.allclose(s1[0], s0[0], atol=1e-5), "vis=0 관절이 이전 상태를 유지해야 함"
    print(f"  adaptive EMA OK  (vis=0 관절 불변)")

    # 시퀀스 처리
    ema2    = EMAFilter(alpha=0.5, adaptive=False)
    seq_in  = rng.random((20, NUM_JOINTS, 3)).astype(np.float32)
    seq_out = ema2.apply_sequence(seq_in)
    assert seq_out.shape == seq_in.shape
    assert np.allclose(seq_out[0], seq_in[0]), "첫 프레임 cold-start 오류"
    print(f"  apply_sequence OK  shape={seq_out.shape}")

    # reset
    ema.reset()
    s_after_reset = ema.step(j0)
    assert np.allclose(s_after_reset, j0), "reset 후 cold-start 실패"
    print("  reset OK")

    # ── [4] PosePreprocessor (실시간 시뮬레이션) ────────────────
    print("\n[4] PosePreprocessor 실시간 시뮬레이션 (window=60)")
    prep     = PosePreprocessor(window_size=60, vis_threshold=0.5)
    arr_full = _make_landmarks(90)   # 90 프레임

    first_result_at = None
    for i in range(90):
        result = prep.update(arr_full[i])
        if result is not None and first_result_at is None:
            first_result_at = i
            jt, bt = result

    print(f"  첫 윈도우 완성 프레임: {first_result_at} (기대: 59)")
    assert first_result_at == 59, f"첫 결과가 59번 프레임이어야 함: {first_result_at}"
    assert jt.shape == (3, 60, 33, 1), f"joint_tensor shape 오류: {jt.shape}"
    assert bt.shape == (3, 60, NUM_BONES, 1), f"bone_tensor shape 오류: {bt.shape}"
    assert jt.dtype == np.float32
    print(f"  joint_tensor {jt.shape}  bone_tensor {bt.shape}  OK")

    # ready / buffer_size property
    assert prep.ready
    assert prep.buffer_size == 60
    print(f"  ready={prep.ready}, buffer_size={prep.buffer_size}  OK")

    # reset 후 첫 결과 없음
    prep.reset()
    result_after_reset = prep.update(arr_full[0])
    assert result_after_reset is None, "reset 후 첫 프레임에서 결과가 나오면 안 됨"
    assert prep.buffer_size == 1
    print("  reset OK")

    # ── [5] preprocess_video_sequence (오프라인) ────────────────
    print("\n[5] preprocess_video_sequence (오프라인 배치)")

    # window=60, stride=30, T=150 → W = (150-60)//30 + 1 = 4
    arr_long = _make_landmarks(150)
    jw, bw   = preprocess_video_sequence(arr_long, window_size=60, stride=30)
    expected_W = (150 - 60) // 30 + 1
    print(f"  T=150 → W={jw.shape[0]} (기대 {expected_W})")
    assert jw.shape == (expected_W, 3, 60, NUM_JOINTS, 1), f"shape 오류: {jw.shape}"
    assert bw.shape == (expected_W, 3, 60, NUM_BONES,  1), f"shape 오류: {bw.shape}"
    assert jw.dtype == np.float32

    # stride=1 → T-window_size+1 windows
    jw2, _ = preprocess_video_sequence(arr_long, window_size=60, stride=1)
    assert jw2.shape[0] == 150 - 60 + 1
    print(f"  stride=1 → W={jw2.shape[0]} (기대 {150-60+1})  OK")

    # T < window_size → 빈 배열
    arr_short = _make_landmarks(30)
    jw3, bw3  = preprocess_video_sequence(arr_short, window_size=60, stride=30)
    assert jw3.shape == (0, 3, 60, NUM_JOINTS, 1)
    print(f"  T<window_size → 빈 배열 {jw3.shape}  OK")

    # ── [6] augment_joints ──────────────────────────────────────
    print("\n[6] augment_joints")
    joints60 = rng.random((60, NUM_JOINTS, 3)).astype(np.float32)

    # 좌우 반전
    flipped = augment_joints(joints60, flip=True)
    assert flipped.shape == joints60.shape
    assert not np.allclose(flipped, joints60), "반전이 원본과 같아선 안 됨"

    # 노이즈
    noisy = augment_joints(joints60, noise_std=0.01)
    assert not np.allclose(noisy, joints60)
    assert np.abs(noisy - joints60).mean() < 0.05, "노이즈가 너무 큼"

    # 시간 스케일
    scaled = augment_joints(joints60, time_scale=0.8)
    assert scaled.shape[0] == int(round(60 * 0.8))

    print(f"  flip OK, noise OK, time_scale(0.8) → T={scaled.shape[0]}  OK")

    # ── [7] preprocess_segments (풀체인) ────────────────────────
    print("\n[7] preprocess_segments 풀체인 (filter_stream 체이닝)")
    from data.annotator import Segment

    def _mock_filtered_stream():
        for label, vis_val, T in [
            ("squat_correct",  0.9, 150),   # W=4
            ("squat_knee_cave", 0.9, 150),  # W=4
            ("deadlift_correct", 0.1, 150), # 마스킹 → 정규화 후에도 처리됨
        ]:
            seg = Segment("vid", 0, T / 30, label)
            seg.label_index = 0
            arr = _make_landmarks(T, vis=vis_val)
            yield seg, arr, {"fps": 30.0}

    results = list(preprocess_segments(
        _mock_filtered_stream(), window_size=60, stride=30
    ))
    print(f"  총 {len(results)} 구간 처리 완료")
    for seg, jw, bw in results:
        print(f"    {seg.label:25s}: W={jw.shape[0]}  jw={jw.shape}  bw={bw.shape}")
        assert jw.shape[1:] == (3, 60, NUM_JOINTS, 1)
        assert bw.shape[1:] == (3, 60, NUM_BONES, 1)

    print("\n✓ 모든 smoke test 통과")
