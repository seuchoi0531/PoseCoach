"""
utils/visualize.py
==================
시각화 유틸리티 전체 — Dual-Stream-Ghost-ST-GCN 프로젝트 전반에서 재사용.

────────────────────────────────────────────────────────────────
파일 역할 (프로젝트 구조에서의 위치)
────────────────────────────────────────────────────────────────
    utils/
    ├── adjacency.py
    ├── checkpoint.py
    └── visualize.py   ◀── 이 파일

    호출 관계:
      inference/realtime.py
        └─ draw_prediction()        실시간 HUD 오버레이
        └─ draw_top_classes()       Top-K 확률 디버그 패널
        └─ draw_skeleton_custom()   자세 오류 관절 강조
        └─ VideoWriter              추론 영상 저장

      training/train.py
        └─ plot_training_curves()   학습 곡선 (loss / acc)
        └─ plot_confusion_matrix()  클래스별 오분류 히트맵
        └─ plot_stream_comparison() Joint vs Bone vs Fused 비교 바

────────────────────────────────────────────────────────────────
섹션 구성
────────────────────────────────────────────────────────────────
  § 1  색상 팔레트 / 폰트 상수
  § 2  실시간 HUD 오버레이 (OpenCV)
        draw_prediction()           상단 반투명 HUD 바
        draw_top_classes()          하단 Top-K 확률 패널
        draw_skeleton_custom()      커스텀 스켈레톤 (오류 관절 강조)
        draw_no_pose_warning()      포즈 미검출 경고
        put_text_multiline()        멀티라인 텍스트 헬퍼
  § 3  학습 분석 플롯 (Matplotlib)
        plot_training_curves()      Loss & Accuracy 곡선
        plot_confusion_matrix()     정규화 혼동 행렬
        plot_stream_comparison()    스트림별 정확도 비교 바
        plot_class_accuracy()       클래스별 Top-1 정확도 가로 바
  § 4  영상 저장 유틸
        VideoWriter                 cv2.VideoWriter 컨텍스트 매니저

────────────────────────────────────────────────────────────────
설계 원칙
────────────────────────────────────────────────────────────────
  1. OpenCV 함수들 (§2) 은 numpy ndarray를 *원본 수정 없이* 복사 후 처리.
     단, draw_prediction / draw_skeleton_custom 은 성능상 frame 을 in-place
     수정한 뒤 반환하므로, 원본 보존이 필요한 경우 호출자가 .copy() 로 전달.
  2. Matplotlib 함수들 (§3) 은 figure 를 파일로 저장 + 선택적으로 plt.show().
     show=False 가 기본 — headless 서버(학습 컨테이너)에서도 안전.
  3. BGR vs RGB: OpenCV 내부는 BGR. Matplotlib 출력은 RGB(PNG 파일).
     변환이 필요한 곳에 명시적 cvtColor 주석을 달았음.
  4. 의존 옵션화: Matplotlib 는 선택 의존성 — import 실패 시 §3 함수들만
     ImportError 를 발생시키고, 나머지 §2 함수는 정상 동작.

────────────────────────────────────────────────────────────────
MediaPipe joint 인덱스 규약 (이 파일 전체에서 공유)
────────────────────────────────────────────────────────────────
  0  nose          11 left_shoulder   23 left_hip
  1  left_eye_i    12 right_shoulder  24 right_hip
  2  left_eye      13 left_elbow      25 left_knee
  3  left_eye_o    14 right_elbow     26 right_knee
  4  right_eye_i   15 left_wrist      27 left_ankle
  5  right_eye     16 right_wrist     28 right_ankle
  6  right_eye_o   17 left_pinky      29 left_heel
  7  left_ear      18 right_pinky     30 right_heel
  8  right_ear     19 left_index      31 left_foot_i
  9  left_mouth    20 right_index     32 right_foot_i
  10 right_mouth   21 left_thumb
                   22 right_thumb
"""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

# Matplotlib 은 선택 의존성 — 없어도 §2 는 동작
_MPL_AVAILABLE = False
try:
    import matplotlib
    matplotlib.use("Agg")          # headless 서버: GUI 없이 PNG 저장
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.colors import LinearSegmentedColormap
    _MPL_AVAILABLE = True
except ImportError:
    pass


# ─────────────────────────────────────────────────────────────────────────────
# § 1  색상 팔레트 / 상수
# ─────────────────────────────────────────────────────────────────────────────

# BGR 색상 팔레트 (OpenCV 좌표계)
class Color:
    """프로젝트 전용 BGR 색상 상수."""
    GREEN       = (0,   220,  80)   # 높은 confidence
    CYAN        = (200, 200,   0)   # 중간 confidence
    RED         = (0,    80, 220)   # 낮은 confidence
    WHITE       = (255, 255, 255)
    GRAY_LIGHT  = (180, 180, 180)
    GRAY_MID    = (120, 120, 120)
    GRAY_DARK   = ( 60,  60,  60)
    BLACK       = (  0,   0,   0)
    YELLOW      = (  0, 200, 200)
    ORANGE      = (  0, 140, 200)   # 버퍼링 진행 바
    PURPLE      = (200, 100, 200)   # 오류 관절 강조
    BLUE_SOFT   = (200, 100,   0)
    BAR_BG      = ( 20,  20,  20)   # HUD 반투명 바 배경

# Matplotlib RGB (0-1 float)
_MPL_PALETTE = {
    "train":   "#4C9BE8",   # 파란 계열
    "val":     "#F26C6C",   # 빨간 계열
    "joint":   "#5FBF85",   # 초록
    "bone":    "#F5A623",   # 주황
    "fused":   "#9B59B6",   # 보라
    "correct": "#2ECC71",
    "error":   "#E74C3C",
    "neutral": "#95A5A6",
}

# MediaPipe 35개 엣지 (realtime.py 의 MEDIAPIPE_EDGES 와 동일 규약)
_MEDIAPIPE_EDGES: List[Tuple[int, int]] = [
    # 얼굴
    (0,1),(1,2),(2,3),(3,7),
    (0,4),(4,5),(5,6),(6,8),
    (9,10),
    # 상체 왼쪽
    (11,13),(13,15),(15,17),(15,19),(15,21),(17,19),
    # 상체 오른쪽
    (12,14),(14,16),(16,18),(16,20),(16,22),(18,20),
    # 어깨 / 몸통
    (11,12),(11,23),(12,24),(23,24),
    # 하체 왼쪽
    (23,25),(25,27),(27,29),(27,31),(29,31),
    # 하체 오른쪽
    (24,26),(26,28),(28,30),(28,32),(30,32),
]

# 관절 그룹 → 색상 (스켈레톤 시각화용)
_JOINT_GROUPS: Dict[str, Tuple[List[int], Tuple[int,int,int]]] = {
    "face"      : ([0,1,2,3,4,5,6,7,8,9,10], (200, 200, 200)),   # 연회색
    "left_arm"  : ([11,13,15,17,19,21],       (100, 220,  80)),   # 녹색
    "right_arm" : ([12,14,16,18,20,22],       ( 80, 180, 220)),   # 청록
    "torso"     : ([11,12,23,24],             (220, 200,  60)),   # 황색
    "left_leg"  : ([23,25,27,29,31],          ( 60, 140, 240)),   # 파랑
    "right_leg" : ([24,26,28,30,32],          (220, 100,  60)),   # 주황
}


def _conf_color(conf: float) -> Tuple[int, int, int]:
    """
    Confidence 수치 → BGR 색상 (HUD 텍스트 색 결정용).

    >= 0.70 : Green  (신뢰도 높음)
    >= 0.45 : Cyan   (보통)
    <  0.45 : Red    (낮음, 주의)
    """
    if conf >= 0.70:
        return Color.GREEN
    elif conf >= 0.45:
        return Color.CYAN
    else:
        return Color.RED


def _joint_color(joint_idx: int) -> Tuple[int, int, int]:
    """관절 인덱스 → 그룹 색상 반환."""
    for group_joints, color in _JOINT_GROUPS.values():
        if joint_idx in group_joints:
            return color
    return Color.GRAY_LIGHT


# ─────────────────────────────────────────────────────────────────────────────
# § 2  실시간 HUD 오버레이 (OpenCV)
# ─────────────────────────────────────────────────────────────────────────────

def put_text_multiline(
    frame: np.ndarray,
    lines: Sequence[str],
    origin: Tuple[int, int],
    font_scale: float = 0.55,
    color: Tuple[int, int, int] = Color.WHITE,
    thickness: int = 1,
    line_gap: int = 22,
    font: int = cv2.FONT_HERSHEY_SIMPLEX,
) -> np.ndarray:
    """
    멀티라인 텍스트를 frame 에 렌더링.

    Parameters
    ----------
    frame   : HWC BGR ndarray. in-place 수정됨.
    lines   : 줄 별 문자열 리스트.
    origin  : 첫 번째 줄의 (x, y) 좌하단 위치.
    font_scale, color, thickness, line_gap, font : cv2.putText 파라미터.

    Returns
    -------
    frame   : 동일 ndarray (체이닝 편의).
    """
    x, y = origin
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x, y + i * line_gap),
                    font, font_scale, color, thickness, cv2.LINE_AA)
    return frame


def draw_prediction(
    frame: np.ndarray,
    class_name: str,
    confidence: float,
    fps: float,
    buffer_pct: float,          # 0.0 – 1.0
    *,
    bar_height: int = 80,
    feedback_text: Optional[str] = None,
) -> np.ndarray:
    """
    상단에 반투명 HUD 바를 오버레이한다.

    Layout:
        ┌──────────────────────────────────────────────────────────┐
        │  <class_name>  (XX.X%)                                   │
        │  FPS: XX.X   Buffer: XXX%  [████████░░░]  READY          │
        │  [optional feedback_text]                                 │
        └──────────────────────────────────────────────────────────┘

    Parameters
    ----------
    frame         : HWC BGR ndarray. in-place 수정됨.
    class_name    : 예측 클래스 표시 문자열.
    confidence    : 0.0 ~ 1.0 소프트맥스 최고 확률.
    fps           : 현재 프레임 처리율 (rolling average).
    buffer_pct    : 슬라이딩 윈도우 채움 비율 (0.0 ~ 1.0).
    bar_height    : HUD 바 높이 (픽셀). feedback_text 있으면 자동 확장.
    feedback_text : 자세 교정 피드백 1줄 문자열 (optional).

    Returns
    -------
    frame  (동일 ndarray)
    """
    h, w = frame.shape[:2]

    # feedback_text 있으면 바 높이 자동 확장
    effective_bar_h = bar_height + (24 if feedback_text else 0)

    # 반투명 어두운 바
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, effective_bar_h), Color.BAR_BG, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

    # ── Line 1: 자세 라벨 + confidence ──────────────────────────────
    color = _conf_color(confidence)
    label = f"{class_name}  ({confidence * 100:.1f}%)"
    cv2.putText(frame, label, (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv2.LINE_AA)

    # ── Line 2: FPS + 버퍼 ──────────────────────────────────────────
    status = f"FPS: {fps:.1f}   Buffer: {int(buffer_pct * 100):3d}%"
    cv2.putText(frame, status, (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, Color.GRAY_LIGHT, 1, cv2.LINE_AA)

    # 버퍼 프로그레스 바
    bx, by = 232, 53
    bw, bh = 160, 10
    cv2.rectangle(frame, (bx, by - bh), (bx + bw, by), Color.GRAY_DARK, -1)
    filled = int(bw * min(buffer_pct, 1.0))
    if filled > 0:
        bar_color = Color.GREEN if buffer_pct >= 1.0 else Color.ORANGE
        cv2.rectangle(frame, (bx, by - bh), (bx + filled, by), bar_color, -1)
    cv2.rectangle(frame, (bx, by - bh), (bx + bw, by), Color.GRAY_MID, 1)

    # READY / BUFFERING 태그
    tag_x = bx + bw + 6
    if buffer_pct >= 1.0:
        cv2.putText(frame, "READY", (tag_x, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, Color.GREEN, 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "BUFFERING", (tag_x, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 100, 200), 1, cv2.LINE_AA)

    # ── Line 3: 피드백 텍스트 (optional) ────────────────────────────
    if feedback_text:
        fb_color = Color.YELLOW if confidence >= 0.45 else Color.GRAY_LIGHT
        cv2.putText(frame, f"  {feedback_text}", (14, 86),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, fb_color, 1, cv2.LINE_AA)

    return frame


def draw_top_classes(
    frame: np.ndarray,
    all_scores: np.ndarray,
    class_names: List[str],
    top_k: int = 3,
    *,
    panel_alpha: float = 0.55,
) -> np.ndarray:
    """
    하단 좌측에 Top-K 클래스 확률 패널을 표시.

    디버깅 / 데모 용도 — realtime.py 의 show_top_k=True 플래그로 활성화.

    Parameters
    ----------
    frame      : HWC BGR ndarray. in-place 수정됨.
    all_scores : (K,) float ndarray — 모든 클래스 score 합산 결과.
                 softmax 전 logit 합이어도 되고, softmax 확률이어도 됨.
    class_names: 클래스 이름 리스트.
    top_k      : 표시할 상위 클래스 수.
    panel_alpha: 배경 패널 불투명도.

    Returns
    -------
    frame  (동일 ndarray)
    """
    h, w = frame.shape[:2]
    top_k = min(top_k, len(all_scores))
    if top_k == 0:
        return frame

    # score 정규화 → 확률
    scores = all_scores.astype(np.float32)
    s_sum = scores.sum()
    probs = scores / max(s_sum, 1e-6)

    indices = np.argsort(probs)[::-1][:top_k]

    # 패널 배경
    row_h = 22
    panel_h = top_k * row_h + 14
    panel_w = 260
    px, py = 8, h - panel_h - 8
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h),
                  Color.BAR_BG, -1)
    cv2.addWeighted(overlay, panel_alpha, frame, 1 - panel_alpha, 0, frame)

    # 제목 선
    cv2.putText(frame, "Top Predictions", (px + 6, py + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, Color.GRAY_LIGHT, 1, cv2.LINE_AA)

    for rank, idx in enumerate(indices):
        prob  = float(probs[idx])
        name  = (class_names[idx] if idx < len(class_names) else f"cls_{idx}")
        # 이름이 너무 길면 자름
        name  = name[:18] + ".." if len(name) > 20 else name
        text  = f"#{rank + 1}  {name:<20s}  {prob * 100:5.1f}%"
        color = Color.YELLOW if rank == 0 else Color.GRAY_LIGHT
        ty    = py + 14 + (rank + 1) * row_h
        cv2.putText(frame, text, (px + 6, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, color, 1, cv2.LINE_AA)

        # 미니 확률 바
        bar_len = int(60 * prob)
        bx = px + panel_w - 68
        by_top, by_bot = ty - 10, ty - 2
        cv2.rectangle(frame, (bx, by_top), (bx + 60, by_bot),
                      Color.GRAY_DARK, -1)
        if bar_len > 0:
            b_color = Color.GREEN if rank == 0 else (80, 140, 80)
            cv2.rectangle(frame, (bx, by_top), (bx + bar_len, by_bot),
                          b_color, -1)

    return frame


def draw_skeleton_custom(
    frame: np.ndarray,
    landmarks: List,                         # mediapipe NormalizedLandmark 리스트
    *,
    error_joints: Optional[Iterable[int]] = None,
    vis_threshold: float = 0.5,
    point_radius: int = 4,
    line_thickness: int = 2,
) -> np.ndarray:
    """
    MediaPipe 랜드마크를 커스텀 색상으로 그린다.

    MediaPipe 기본 draw_landmarks() 대신 이 함수를 쓰면:
      - 관절 그룹별 색상 (팔 / 다리 / 몸통 등)
      - `error_joints` 에 포함된 관절은 빨간색 원 강조
      - visibility < vis_threshold 인 관절은 흐리게 표시

    Parameters
    ----------
    frame         : HWC BGR ndarray. in-place 수정됨.
    landmarks     : results.pose_landmarks.landmark 리스트 (33개).
    error_joints  : 오류가 있는 관절 인덱스 iterable (optional).
                    예) squat_knee_cave → {25, 26} (무릎)
    vis_threshold : 가시성 기준. 미만이면 점·선을 흐리게 처리.
    point_radius  : 관절 원 반지름 (픽셀).
    line_thickness: 연결선 두께.

    Returns
    -------
    frame  (동일 ndarray)
    """
    if not landmarks:
        return frame

    h, w = frame.shape[:2]
    n_joints = len(landmarks)
    error_set = set(error_joints) if error_joints else set()

    def _px(lm) -> Tuple[int, int]:
        return int(lm.x * w), int(lm.y * h)

    # ── 연결선 ────────────────────────────────────────────────────────────
    for src, tgt in _MEDIAPIPE_EDGES:
        if src >= n_joints or tgt >= n_joints:
            continue
        lm_s, lm_t = landmarks[src], landmarks[tgt]
        vis = min(lm_s.visibility, lm_t.visibility)
        if vis < vis_threshold * 0.5:   # 매우 낮으면 생략
            continue

        alpha = max(0.3, vis)           # 가시성 낮으면 흐리게 (단순 근사)
        # 오류 관절이 포함된 엣지는 주황-빨간 계열
        if src in error_set or tgt in error_set:
            line_color = Color.RED
        else:
            # 두 관절의 그룹 색 평균
            c1 = np.array(_joint_color(src), dtype=np.float32)
            c2 = np.array(_joint_color(tgt), dtype=np.float32)
            line_color = tuple(((c1 + c2) / 2 * alpha).astype(int).tolist())

        cv2.line(frame, _px(lm_s), _px(lm_t),
                 line_color, line_thickness, cv2.LINE_AA)

    # ── 관절 원 ───────────────────────────────────────────────────────────
    for i, lm in enumerate(landmarks):
        if i >= n_joints:
            break
        vis = float(lm.visibility)
        if vis < vis_threshold * 0.5:
            continue

        pt = _px(lm)
        radius = point_radius

        if i in error_set:
            # 오류 관절: 빨간 채운 원 + 흰 외곽선
            cv2.circle(frame, pt, radius + 2, Color.WHITE, -1)
            cv2.circle(frame, pt, radius + 2, Color.RED, 2)
            cv2.circle(frame, pt, radius, Color.RED, -1)
        else:
            color = _joint_color(i)
            # 가시성 낮으면 작게
            r = max(2, int(radius * vis))
            cv2.circle(frame, pt, r, color, -1)
            cv2.circle(frame, pt, r, Color.WHITE, 1)

    return frame


def draw_no_pose_warning(
    frame: np.ndarray,
    message: str = "No pose detected",
) -> np.ndarray:
    """
    포즈가 검출되지 않을 때 중앙 상단에 경고 메시지를 표시.

    Parameters
    ----------
    frame   : HWC BGR ndarray. in-place 수정됨.
    message : 표시할 경고 문자열.

    Returns
    -------
    frame  (동일 ndarray)
    """
    h, w = frame.shape[:2]
    text_size, _ = cv2.getTextSize(
        message, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
    )
    tx = (w - text_size[0]) // 2
    ty = 110
    # 배경 사각형
    cv2.rectangle(frame,
                  (tx - 8, ty - text_size[1] - 6),
                  (tx + text_size[0] + 8, ty + 6),
                  (0, 0, 150), -1)
    cv2.putText(frame, message, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, Color.WHITE, 2, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# § 3  학습 분석 플롯 (Matplotlib)
# ─────────────────────────────────────────────────────────────────────────────

def _require_mpl() -> None:
    if not _MPL_AVAILABLE:
        raise ImportError(
            "matplotlib 가 설치되지 않았습니다. "
            "`pip install matplotlib` 로 설치 후 재시도하세요."
        )


def plot_training_curves(
    train_losses: Sequence[float],
    val_losses: Sequence[float],
    train_accs: Sequence[float],
    val_accs: Sequence[float],
    *,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Dual-Stream-Ghost-ST-GCN  학습 곡선",
    show: bool = False,
    figsize: Tuple[float, float] = (12, 5),
    smooth_window: int = 1,
) -> None:
    """
    Loss / Accuracy 학습 곡선을 한 Figure 에 2-panel 로 그린다.

    Parameters
    ----------
    train_losses  : epoch 별 학습 Loss 리스트.
    val_losses    : epoch 별 검증 Loss 리스트.
    train_accs    : epoch 별 학습 Accuracy (0~1) 리스트.
    val_accs      : epoch 별 검증 Accuracy (0~1) 리스트.
    save_path     : 저장 경로 (.png/.pdf). None 이면 저장 안 함.
    title         : Figure suptitle.
    show          : True 이면 plt.show() 호출 (headless 환경에서는 False).
    figsize       : (width, height) 인치.
    smooth_window : 이동 평균 윈도우. 1 이면 원본 그대로.

    Notes
    -----
    - X축: 에폭 번호 (1-based)
    - 왼쪽 패널: Loss, 오른쪽 패널: Accuracy
    - 최저 Val Loss / 최고 Val Acc 에 수직선 표시
    """
    _require_mpl()

    def _smooth(arr: Sequence[float], w: int) -> np.ndarray:
        a = np.array(arr, dtype=np.float32)
        if w <= 1 or len(a) < w:
            return a
        kernel = np.ones(w) / w
        return np.convolve(a, kernel, mode="valid")

    epochs = np.arange(1, len(train_losses) + 1)
    epochs_s = epochs[smooth_window - 1:]   # smoothed epochs

    tl = _smooth(train_losses, smooth_window)
    vl = _smooth(val_losses,   smooth_window)
    ta = _smooth(train_accs,   smooth_window)
    va = _smooth(val_accs,     smooth_window)

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    # ── 왼쪽: Loss ─────────────────────────────────────────────────────
    ax = axes[0]
    ax.plot(epochs_s, tl, color=_MPL_PALETTE["train"], label="Train Loss",
            linewidth=1.8)
    ax.plot(epochs_s, vl, color=_MPL_PALETTE["val"],   label="Val Loss",
            linewidth=1.8)
    if len(vl) > 0:
        best_ep_l = int(np.argmin(vl)) + smooth_window
        ax.axvline(best_ep_l, color=_MPL_PALETTE["val"],
                   linestyle="--", linewidth=1, alpha=0.6,
                   label=f"Best Val (ep {best_ep_l})")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.set_title("Loss", fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=1)

    # ── 오른쪽: Accuracy ────────────────────────────────────────────────
    ax = axes[1]
    ax.plot(epochs_s, ta * 100, color=_MPL_PALETTE["train"],
            label="Train Acc", linewidth=1.8)
    ax.plot(epochs_s, va * 100, color=_MPL_PALETTE["val"],
            label="Val Acc", linewidth=1.8)
    if len(va) > 0:
        best_ep_a = int(np.argmax(va)) + smooth_window
        best_acc  = float(va[best_ep_a - smooth_window] * 100)
        ax.axvline(best_ep_a, color=_MPL_PALETTE["val"],
                   linestyle="--", linewidth=1, alpha=0.6,
                   label=f"Best Val {best_acc:.1f}% (ep {best_ep_a})")
    ax.set_xlabel("Epoch", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=11)
    ax.set_title("Accuracy", fontsize=11)
    ax.set_ylim(0, 102)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(left=1)

    fig.tight_layout()

    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: List[str],
    *,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Confusion Matrix",
    normalize: bool = True,
    figsize: Optional[Tuple[float, float]] = None,
    cmap: str = "Blues",
    show: bool = False,
    font_size_cell: int = 8,
) -> None:
    """
    혼동 행렬을 시각화한다.

    Parameters
    ----------
    cm          : (N, N) int 또는 float ndarray.
                  행(row) = 실제 클래스, 열(col) = 예측 클래스.
    class_names : N 개 클래스 이름.
    save_path   : 저장 경로. None 이면 저장 안 함.
    normalize   : True 이면 행 정규화 (각 row 를 합=1 로 맞춤).
    figsize     : None 이면 클래스 수에 따라 자동 결정.
    cmap        : Matplotlib colormap 이름.
    show        : plt.show() 호출 여부.
    font_size_cell : 셀 내 숫자 폰트 크기.

    Notes
    -----
    - 대각선(정답) 셀은 굵은 텍스트.
    - 정규화 시 수치는 % (소수점 1자리).
    - 가로·세로 라벨이 길면 rotation=45 자동 적용.
    """
    _require_mpl()
    n = cm.shape[0]

    if figsize is None:
        side = max(5, n * 0.55 + 1.5)
        figsize = (side, side * 0.85)

    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True).clip(min=1)
        cm_plot = cm.astype(np.float32) / row_sum
        fmt_str = "{:.1f}%"
        vmax = 1.0
    else:
        cm_plot = cm.astype(np.float32)
        fmt_str = "{:.0f}"
        vmax = float(cm.max()) if cm.max() > 0 else 1.0

    fig, ax = plt.subplots(figsize=figsize)
    im = ax.imshow(cm_plot, interpolation="nearest", cmap=cmap,
                   vmin=0, vmax=vmax)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # 축 라벨 — 길면 회전
    rotation = 45 if n > 8 or any(len(c) > 8 for c in class_names) else 0
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(class_names, rotation=rotation, ha="right",
                       fontsize=max(6, font_size_cell - 1))
    ax.set_yticklabels(class_names, fontsize=max(6, font_size_cell - 1))

    # 셀 값 텍스트
    thresh = (cm_plot.max() + cm_plot.min()) / 2.0
    for i in range(n):
        for j in range(n):
            val = cm_plot[i, j]
            text = fmt_str.format(val * 100 if normalize else val)
            color = "white" if val > thresh else "black"
            weight = "bold" if i == j else "normal"
            ax.text(j, i, text, ha="center", va="center",
                    color=color, fontsize=font_size_cell,
                    fontweight=weight)

    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)
    ax.set_ylabel("실제 클래스", fontsize=10)
    ax.set_xlabel("예측 클래스", fontsize=10)

    # 격자선 (셀 구분)
    ax.set_xticks(np.arange(n) - 0.5, minor=True)
    ax.set_yticks(np.arange(n) - 0.5, minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_stream_comparison(
    joint_acc: float,
    bone_acc: float,
    fused_acc: float,
    *,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "Stream 정확도 비교  (Joint / Bone / Fused)",
    show: bool = False,
    figsize: Tuple[float, float] = (6, 4),
) -> None:
    """
    Joint 단독 / Bone 단독 / Fused 정확도를 가로 바 차트로 비교.

    training/trainer.py 의 stream_accuracy() 결과를 그대로 전달.

    Parameters
    ----------
    joint_acc : Joint stream 단독 Top-1 정확도 (0~1).
    bone_acc  : Bone stream 단독 Top-1 정확도 (0~1).
    fused_acc : Fused score Top-1 정확도 (0~1).
    """
    _require_mpl()

    labels = ["Joint only", "Bone only", "Fused"]
    values = [joint_acc * 100, bone_acc * 100, fused_acc * 100]
    colors = [_MPL_PALETTE["joint"], _MPL_PALETTE["bone"], _MPL_PALETTE["fused"]]

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(labels, values, color=colors, height=0.45, edgecolor="none")

    # 수치 라벨
    for bar, val in zip(bars, values):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}%", va="center", ha="left", fontsize=11,
                fontweight="bold")

    # fused 가 가장 높음을 강조 — 배경선
    ax.axvline(fused_acc * 100, color=_MPL_PALETTE["fused"],
               linestyle="--", linewidth=1.2, alpha=0.5)

    ax.set_xlim(0, max(values) + 8)
    ax.set_xlabel("Top-1 Accuracy (%)", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def plot_class_accuracy(
    per_class_results: List[Dict],
    *,
    save_path: Optional[Union[str, Path]] = None,
    title: str = "클래스별 Top-1 정확도",
    show: bool = False,
    figsize: Optional[Tuple[float, float]] = None,
    threshold_line: float = 0.80,
) -> None:
    """
    클래스별 정확도를 가로 막대 차트로 시각화.

    training/trainer.py 의 evaluate_per_class() 결과를 직접 전달.

    Parameters
    ----------
    per_class_results : list of dict, 각 dict:
        {"name": str, "correct": int, "total": int, "accuracy": float}
    save_path         : 저장 경로.
    title             : 차트 제목.
    threshold_line    : 목표 정확도 수직선 (기본 80%).
                        None 이면 생략.
    figsize           : None 이면 클래스 수에 따라 자동 결정.

    Notes
    -----
    - 막대 색상: accuracy >= threshold → green, else red.
    - 막대 우측에 "correct/total (acc%)" 텍스트 표시.
    """
    _require_mpl()

    if not per_class_results:
        return

    n = len(per_class_results)
    # 정확도 낮은 순 정렬 (눈에 띄는 문제 클래스 위로)
    sorted_r = sorted(per_class_results, key=lambda x: x["accuracy"])

    names  = [r["name"] for r in sorted_r]
    accs   = [r["accuracy"] * 100 for r in sorted_r]
    labels = [
        f"{r['correct']}/{r['total']}  ({r['accuracy']*100:.1f}%)"
        for r in sorted_r
    ]
    colors = [
        _MPL_PALETTE["correct"] if a >= threshold_line * 100
        else _MPL_PALETTE["error"]
        for a in accs
    ]

    if figsize is None:
        figsize = (9, max(4, n * 0.40 + 1.5))

    fig, ax = plt.subplots(figsize=figsize)
    bars = ax.barh(names, accs, color=colors, height=0.55, edgecolor="none")

    for bar, lbl in zip(bars, labels):
        ax.text(bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                lbl, va="center", ha="left", fontsize=8.5)

    if threshold_line is not None:
        ax.axvline(threshold_line * 100,
                   color="gray", linestyle="--", linewidth=1.2,
                   label=f"목표 {threshold_line*100:.0f}%")
        ax.legend(fontsize=9)

    ax.set_xlim(0, 112)
    ax.set_xlabel("Top-1 Accuracy (%)", fontsize=11)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)

    # legend: 색상 의미
    patches = [
        mpatches.Patch(color=_MPL_PALETTE["correct"],
                       label=f"≥ {threshold_line*100:.0f}%"),
        mpatches.Patch(color=_MPL_PALETTE["error"],
                       label=f"< {threshold_line*100:.0f}%"),
    ] if _MPL_AVAILABLE else []
    if patches:
        ax.legend(handles=patches, fontsize=9, loc="lower right")

    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(str(save_path), dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# § 4  영상 저장 유틸
# ─────────────────────────────────────────────────────────────────────────────

class VideoWriter:
    """
    cv2.VideoWriter 를 감싸는 컨텍스트 매니저.

    with VideoWriter("out.mp4", fps=30, size=(1280, 720)) as vw:
        for frame in frames:
            vw.write(frame)

    Parameters
    ----------
    path    : 저장 경로. 확장자로 코덱 자동 결정.
    fps     : 초당 프레임 수.
    size    : (width, height) 픽셀.
    fourcc  : 직접 지정할 경우 4자 코덱 문자열. None 이면 .mp4 → mp4v.

    Notes
    -----
    - write() 에 전달하는 frame 은 BGR HWC ndarray (cv2 기본 형식).
    - __enter__ / __exit__ 이 release() 를 보장.
    - n_frames : 기록된 프레임 수 카운터.
    """

    def __init__(
        self,
        path: Union[str, Path],
        fps: float = 30.0,
        size: Tuple[int, int] = (1280, 720),
        fourcc: Optional[str] = None,
    ) -> None:
        self.path = Path(path)
        self.fps  = fps
        self.size = size          # (width, height)
        self.n_frames = 0
        self._writer: Optional[cv2.VideoWriter] = None

        if fourcc is None:
            ext = self.path.suffix.lower()
            fourcc = "avc1" if ext in (".mp4", ".m4v") else "XVID"
        self._fourcc = cv2.VideoWriter_fourcc(*fourcc)

    def open(self) -> "VideoWriter":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(self.path), self._fourcc, self.fps, self.size
        )
        if not self._writer.isOpened():
            raise RuntimeError(
                f"VideoWriter를 열 수 없습니다: {self.path}\n"
                f"  fourcc={self._fourcc}, fps={self.fps}, size={self.size}"
            )
        return self

    def write(self, frame: np.ndarray) -> None:
        """
        프레임을 기록.

        frame 의 크기가 self.size 와 다르면 자동 리사이즈.
        """
        if self._writer is None:
            raise RuntimeError("VideoWriter 가 열려 있지 않습니다.")
        w, h = self.size
        fh, fw = frame.shape[:2]
        if (fw, fh) != (w, h):
            frame = cv2.resize(frame, (w, h))
        self._writer.write(frame)
        self.n_frames += 1

    def release(self) -> None:
        if self._writer is not None:
            self._writer.release()
            self._writer = None

    # ── 컨텍스트 매니저 ───────────────────────────────────────────────────
    def __enter__(self) -> "VideoWriter":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()

    def __repr__(self) -> str:
        state = "open" if self._writer else "closed"
        return (f"VideoWriter({self.path.name}, fps={self.fps}, "
                f"size={self.size}, frames={self.n_frames}, {state})")


# ─────────────────────────────────────────────────────────────────────────────
# 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile

    print("=" * 60)
    print("utils/visualize.py  동작 확인")
    print("=" * 60)

    # ── [1] _conf_color ───────────────────────────────────────────────────
    print("\n[1] _conf_color()")
    assert _conf_color(0.90) == Color.GREEN
    assert _conf_color(0.50) == Color.CYAN
    assert _conf_color(0.30) == Color.RED
    print("  ✓ 색상 분기 정상")

    # ── [2] draw_prediction ───────────────────────────────────────────────
    print("\n[2] draw_prediction()")
    dummy = np.zeros((480, 640, 3), dtype=np.uint8)
    result = draw_prediction(
        dummy.copy(), "squat_correct", 0.88, 28.5, 0.7,
        feedback_text="무릎을 발끝 방향으로 맞춰주세요",
    )
    assert result.shape == (480, 640, 3)
    assert result.dtype == np.uint8
    # HUD 바 영역이 수정되었는지 확인 (원본과 달라야 함)
    assert not np.array_equal(result[:80, :, :], dummy[:80, :, :])
    print("  ✓ HUD 바 렌더링 정상 (shape & dtype 유지)")

    # buffer 100% (READY 상태)
    result_ready = draw_prediction(
        dummy.copy(), "squat_correct", 0.88, 28.5, 1.0,
    )
    assert result_ready.shape == (480, 640, 3)
    print("  ✓ READY 상태 렌더링 정상")

    # ── [3] draw_top_classes ──────────────────────────────────────────────
    print("\n[3] draw_top_classes()")
    scores = np.array([0.05, 0.70, 0.15, 0.10], dtype=np.float32)
    class_names = ["pose_a", "pose_b", "pose_c", "pose_d"]
    result = draw_top_classes(dummy.copy(), scores, class_names, top_k=3)
    assert result.shape == (480, 640, 3)
    print("  ✓ Top-K 패널 렌더링 정상")

    # ── [4] draw_no_pose_warning ──────────────────────────────────────────
    print("\n[4] draw_no_pose_warning()")
    result = draw_no_pose_warning(dummy.copy(), "No pose detected")
    assert result.shape == (480, 640, 3)
    print("  ✓ 경고 오버레이 정상")

    # ── [5] put_text_multiline ────────────────────────────────────────────
    print("\n[5] put_text_multiline()")
    f = dummy.copy()
    put_text_multiline(f, ["Line 1", "Line 2", "Line 3"], origin=(10, 50))
    print("  ✓ 멀티라인 텍스트 정상")

    # ── [6] draw_skeleton_custom (landmark mock) ──────────────────────────
    print("\n[6] draw_skeleton_custom()")

    class _MockLM:
        """mediapipe NormalizedLandmark 대역."""
        def __init__(self, x, y, vis=0.9):
            self.x = x
            self.y = y
            self.visibility = vis

    rng = np.random.default_rng(42)
    mock_lms = [
        _MockLM(rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9),
                rng.uniform(0.5, 1.0))
        for _ in range(33)
    ]
    f = dummy.copy()
    draw_skeleton_custom(f, mock_lms, error_joints={25, 26})
    assert f.shape == (480, 640, 3)
    print("  ✓ 스켈레톤 + 오류 관절 강조 렌더링 정상")

    # ── [7] Matplotlib 플롯 (설치된 경우만) ──────────────────────────────
    print(f"\n[7] Matplotlib 플롯  (available={_MPL_AVAILABLE})")
    if _MPL_AVAILABLE:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir = Path(tmpdir)

            # plot_training_curves
            n_ep = 30
            train_l = [1.5 * math.exp(-0.08 * e) + 0.05 for e in range(n_ep)]
            val_l   = [1.6 * math.exp(-0.07 * e) + 0.10 for e in range(n_ep)]
            train_a = [1 - math.exp(-0.10 * e) * 0.9 for e in range(n_ep)]
            val_a   = [1 - math.exp(-0.09 * e) * 0.95 for e in range(n_ep)]
            p = tmpdir / "curves.png"
            plot_training_curves(
                train_l, val_l, train_a, val_a,
                save_path=p, smooth_window=3,
            )
            assert p.exists() and p.stat().st_size > 1000
            print("  ✓ plot_training_curves 저장 완료")

            # plot_confusion_matrix
            cm = np.array([
                [45, 3, 2],
                [4, 40, 6],
                [1, 2, 47],
            ], dtype=np.int32)
            p = tmpdir / "cm.png"
            plot_confusion_matrix(cm, ["squat_ok", "knee_cave", "hip_drop"],
                                  save_path=p, normalize=True)
            assert p.exists() and p.stat().st_size > 1000
            print("  ✓ plot_confusion_matrix 저장 완료")

            # plot_stream_comparison
            p = tmpdir / "stream.png"
            plot_stream_comparison(0.87, 0.85, 0.91, save_path=p)
            assert p.exists() and p.stat().st_size > 1000
            print("  ✓ plot_stream_comparison 저장 완료")

            # plot_class_accuracy
            per_class = [
                {"name": "squat_ok",    "correct": 45, "total": 50, "accuracy": 0.90},
                {"name": "knee_cave",   "correct": 40, "total": 50, "accuracy": 0.80},
                {"name": "hip_drop",    "correct": 33, "total": 50, "accuracy": 0.66},
                {"name": "rounded_back","correct": 47, "total": 50, "accuracy": 0.94},
            ]
            p = tmpdir / "class_acc.png"
            plot_class_accuracy(per_class, save_path=p, threshold_line=0.80)
            assert p.exists() and p.stat().st_size > 1000
            print("  ✓ plot_class_accuracy 저장 완료")
    else:
        print("  ⚠  matplotlib 미설치 — 플롯 테스트 건너뜀")

    # ── [8] VideoWriter ───────────────────────────────────────────────────
    print("\n[8] VideoWriter")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "test_out.avi"
        with VideoWriter(out_path, fps=10.0, size=(320, 240),
                         fourcc="XVID") as vw:
            for _ in range(5):
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                vw.write(frame)
        assert vw.n_frames == 5
        assert out_path.exists() and out_path.stat().st_size > 0
        print(f"  ✓ VideoWriter: {vw.n_frames} 프레임 기록, "
              f"size={out_path.stat().st_size:,}B")

    # ── [9] 리사이즈 자동 보정 ────────────────────────────────────────────
    print("\n[9] VideoWriter 자동 리사이즈")
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / "resize_test.avi"
        with VideoWriter(out_path, fps=5.0, size=(320, 240),
                         fourcc="XVID") as vw:
            wrong_size = np.zeros((480, 640, 3), dtype=np.uint8)
            vw.write(wrong_size)   # (640×480) → (320×240) 자동 리사이즈
        assert vw.n_frames == 1
        print("  ✓ 크기 불일치 프레임 자동 리사이즈 정상")

    print("\n" + "=" * 60)
    print("✓ 모든 검증 통과 — utils/visualize.py 정상 동작")
    print("=" * 60)
