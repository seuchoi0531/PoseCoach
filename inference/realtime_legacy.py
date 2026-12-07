"""
inference/realtime.py
=====================
실시간 자세 분석 — Dual-Stream Ghost-ST-GCN.

파이프라인:
    카메라 프레임
        → MediaPipe Pose  (landmark 추출)
        → PosePreprocessor (정규화 → EMA → bone 계산 → 슬라이딩 윈도우)
        → DualStreamGhostSTGCN (joint stream + bone stream → score 합산)
        → draw_prediction (라벨·confidence·FPS 오버레이)
        → cv2.imshow

──────────────────────────────────────────────────────────────────────────────
프로젝트 구조 상 위치
──────────────────────────────────────────────────────────────────────────────
  dual_stream_ghost_stgcn/
    ├── model/
    │   ├── ghost_module.py
    │   ├── graph.py          ← build_mediapipe_graphs()
    │   ├── ghost_gcn.py
    │   ├── ghost_tcn.py
    │   ├── block.py
    │   ├── stream.py         ← GhostSTGCNStream
    │   └── model.py          ← DualStreamGhostSTGCN   (여기서 import)
    ├── data/
    │   └── preprocessor.py   ← PosePreprocessor       (여기서 import)
    └── inference/
        └── realtime.py       ← 이 파일

──────────────────────────────────────────────────────────────────────────────
주요 설계 상수 (프로젝트 전체 일관성)
──────────────────────────────────────────────────────────────────────────────
  NUM_JOINTS = 33   MediaPipe Pose 관절 수
  NUM_BONES  = 35   MediaPipe POSE_CONNECTIONS 실제 edge 수 (32 아님)
  window_size = 60  슬라이딩 윈도우 프레임 수 (30fps 기준 2초)

──────────────────────────────────────────────────────────────────────────────
체크포인트 포맷 (model.save() / DualStreamGhostSTGCN.load() 규약)
──────────────────────────────────────────────────────────────────────────────
  {
    "state_dict"   : model.state_dict(),   # ← 키 이름 주의: "state_dict"
    "num_classes"  : int,
    "epoch"        : int,
    "val_acc"      : float,
    "use_ms_tcn"   : bool,
    "use_local_att": bool,
    "ghost_ratio"  : int,
    "dropout"      : float,
  }

──────────────────────────────────────────────────────────────────────────────
실행 방법
──────────────────────────────────────────────────────────────────────────────
  python inference/realtime.py \\
      --checkpoint checkpoints/best_model.pt \\
      --classes    classes.txt \\
      --window     60 \\
      --infer_every 5 \\
      --camera     0
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
# 추가부분
from collections import deque, Counter
# ── 프로젝트 모듈 ──────────────────────────────────────────────────────────
from model.model import DualStreamGhostSTGCN
from model.graph import build_mediapipe_graphs
from data.preprocessor import PosePreprocessor


# ─────────────────────────────────────────────────────────────────────────────
# 상수
# ─────────────────────────────────────────────────────────────────────────────

NUM_JOINTS = 33
NUM_BONES  = 35   # MediaPipe POSE_CONNECTIONS = 35개 edge (preprocessor.py 일치)


# ─────────────────────────────────────────────────────────────────────────────
# 1. 모델 로더
# ─────────────────────────────────────────────────────────────────────────────

def load_model(
    checkpoint_path: str,
    device: torch.device,
    num_classes: int | None = None,
) -> DualStreamGhostSTGCN:
    """
    체크포인트에서 DualStreamGhostSTGCN을 복원한다.

    model.save() 가 저장한 포맷:
        {
          "state_dict"   : model.state_dict(),
          "num_classes"  : int,
          "epoch"        : int,       (optional)
          "val_acc"      : float,     (optional)
          "use_ms_tcn"   : bool,      (optional, 기본 False)
          "use_local_att": bool,      (optional, 기본 True)
          "ghost_ratio"  : int,       (optional, 기본 2)
          "dropout"      : float,     (optional, 기본 0.5)
        }

    DualStreamGhostSTGCN.load() classmethod를 사용해 복원하며,
    없는 키는 기본값으로 폴백된다.

    CRITICAL:
        - model.eval() 강제 호출 — BN은 running_mean/var 사용, Dropout 비활성화
        - torch.no_grad() 는 infer() 에서 별도 적용
    """
    A_joint, A_bone = build_mediapipe_graphs()   # (3,33,33), (3,35,35)
    A_joint = A_joint.to(device)
    A_bone  = A_bone.to(device)

    # DualStreamGhostSTGCN.load() classmethod 사용
    extra_kwargs = {}
    if num_classes is not None:
        extra_kwargs["num_classes"] = num_classes

    model = DualStreamGhostSTGCN.load(
        path=checkpoint_path,
        A_joint=A_joint,
        A_bone=A_bone,
        device=device,
        **extra_kwargs,
    )
    model.eval()   # BN → running stats 고정, Dropout → identity

    # 로그 출력용 체크포인트 메타
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    epoch_str = f"epoch={ckpt.get('epoch', '?')}"
    acc_str   = (f"  val_acc={ckpt['val_acc']:.4f}" if "val_acc" in ckpt else "")
    print(f"[load_model] '{checkpoint_path}' 로드 완료  "
          f"({epoch_str}{acc_str})  device={device}")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 2. 단일 윈도우 추론
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def infer(
    model: DualStreamGhostSTGCN,
    joint_tensor: torch.Tensor,   # (1, 3, T, 33, 1)
    bone_tensor: torch.Tensor,    # (1, 3, T, 35, 1)
) -> tuple[int, float, np.ndarray]:
    """
    두 스트림에 대해 순전파를 한 번 실행하고 예측 결과를 반환한다.

    Score fusion (학습 때와 동일):
        score = softmax(joint_logits) + softmax(bone_logits)

    Args:
        model        : eval 모드 DualStreamGhostSTGCN
        joint_tensor : (1, 3, T, 33, 1) — PosePreprocessor 출력
        bone_tensor  : (1, 3, T, 35, 1)

    Returns:
        pred_class  : int          — fused score argmax
        confidence  : float        — score[pred] / sum(score)  ∈ [0, 1]
        all_scores  : np.ndarray   — (num_classes,) 전체 fused score 벡터
    """
    out        = model(joint_tensor, bone_tensor)
    score      = out["score"]                      # (1, num_classes)
    pred_class = out["pred"].item()                # scalar int
    score_np   = score[0].cpu().numpy()            # (num_classes,)
    confidence = float(
        score_np[pred_class] / score_np.sum().clip(min=1e-6)
    )
    return pred_class, confidence, score_np


# ─────────────────────────────────────────────────────────────────────────────
# 3. 시각화 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

def _conf_color(conf: float) -> tuple[int, int, int]:
    """confidence 값에 따라 BGR 색상 반환 (녹색=높음, 노란=중간, 빨간=낮음)."""
    if conf >= 0.70:
        return (0, 220, 80)     # 녹색
    elif conf >= 0.45:
        return (0, 200, 220)    # 노란-시안
    else:
        return (0, 80, 220)     # 빨간


def draw_prediction(
    frame: np.ndarray,
    class_name: str,
    confidence: float,
    fps: float,
    buffer_pct: float,           # 0.0 – 1.0
    bar_height: int = 80,
) -> np.ndarray:
    """
    상단 바에 예측 결과, confidence, FPS, 버퍼 fill 상태를 오버레이한다.

    Layout:
        Line 1: <class_name>  (XX.X%)
        Line 2: FPS: XX.X   Buffer: XXX%  [████░░]  READY/BUFFERING
    """
    h, w = frame.shape[:2]

    # 반투명 어두운 바
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_height), (20, 20, 20), -1)
    frame = cv2.addWeighted(overlay, 0.65, frame, 0.35, 0)

    color = _conf_color(confidence)

    # Line 1: 자세 라벨 + confidence
    label = f"{class_name}  ({confidence * 100:.1f}%)"
    cv2.putText(frame, label, (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.95, color, 2, cv2.LINE_AA)

    # Line 2: FPS + 버퍼 텍스트
    status = f"FPS: {fps:.1f}   Buffer: {int(buffer_pct * 100):3d}%"
    cv2.putText(frame, status, (14, 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 180, 180), 1, cv2.LINE_AA)

    # 버퍼 프로그레스 바
    bx, by = 230, 52
    bw, bh = 160, 10
    cv2.rectangle(frame, (bx, by - bh), (bx + bw, by), (60, 60, 60), -1)
    filled = int(bw * buffer_pct)
    if filled > 0:
        bar_color = (0, 200, 80) if buffer_pct >= 1.0 else (0, 140, 200)
        cv2.rectangle(frame, (bx, by - bh), (bx + filled, by), bar_color, -1)
    cv2.rectangle(frame, (bx, by - bh), (bx + bw, by), (120, 120, 120), 1)

    # READY / BUFFERING 태그
    if buffer_pct >= 1.0:
        cv2.putText(frame, "READY", (bx + bw + 6, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 220, 80), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "BUFFERING", (bx + bw + 6, by),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.40, (100, 100, 200), 1, cv2.LINE_AA)

    return frame


def draw_top_classes(
    frame: np.ndarray,
    all_scores: np.ndarray,
    class_names: list[str],
    top_k: int = 3,
) -> np.ndarray:
    """
    하단 좌측에 Top-K 클래스 확률을 표시한다.
    디버깅 / 데모 용도.
    """
    h = frame.shape[0]
    total   = all_scores.sum().clip(min=1e-6)
    indices = np.argsort(all_scores)[::-1][:top_k]

    y_base = h - 12 - (top_k - 1) * 22
    for rank, idx in enumerate(indices):
        prob  = all_scores[idx] / total
        name  = class_names[idx] if idx < len(class_names) else f"cls_{idx}"
        text  = f"#{rank + 1} {name:20s}  {prob * 100:5.1f}%"
        color = (200, 200, 60) if rank == 0 else (140, 140, 140)
        cv2.putText(frame, text, (10, y_base + rank * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 1, cv2.LINE_AA)
    return frame


# ─────────────────────────────────────────────────────────────────────────────
# 4. 메인 실시간 루프
# ─────────────────────────────────────────────────────────────────────────────

def run_realtime(
    checkpoint_path: str,
    class_names: list[str],
    window_size: int = 60,
    infer_every: int = 5,
    camera_id: int = 0,
    vis_threshold: float = 0.5,
    ema_alpha: float = 0.5,
    adaptive_ema: bool = True,
    show_top_k: bool = False,
    mp_model_complexity: int = 1,
) -> None:
    """
    메인 카메라 루프.

    프레임별 처리 흐름:
        캡처 → BGR→RGB → MediaPipe Pose
            → pose_landmarks 감지 확인
            → PosePreprocessor.update()     (EMA + 슬라이딩 윈도우)
            → infer()  [`infer_every` 프레임마다, 버퍼가 가득 찼을 때]
            → draw_prediction / draw_top_classes
            → cv2.imshow

    Args:
        checkpoint_path     : 저장된 .pt 체크포인트 경로
        class_names         : 클래스 라벨 문자열 리스트 (인덱스 순서대로)
        window_size         : T — 슬라이딩 윈도우 프레임 수. 학습 값과 일치 필요.
        infer_every         : N 프레임마다 모델 실행 (CPU/GPU 부하 경감)
        camera_id           : OpenCV VideoCapture 인덱스
        vis_threshold       : MediaPipe landmark visibility 마스킹 임계값
        ema_alpha           : EMA 스무딩 계수 α — 학습 시 값과 반드시 일치해야 함
        adaptive_ema        : visibility 가중 적응형 EMA — 학습 시 값과 일치 필요
        show_top_k          : True면 하단에 Top-3 클래스 확률 표시
        mp_model_complexity : MediaPipe 모델 복잡도 (0=lite, 1=full, 2=heavy)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[run_realtime] device={device}")

    # ── 모델 로드 ─────────────────────────────────────────────────────────────
    model = load_model(checkpoint_path, device, num_classes=len(class_names))

    # ── MediaPipe Pose ────────────────────────────────────────────────────────
    mp_pose        = mp.solutions.pose
    mp_draw        = mp.solutions.drawing_utils
    mp_draw_styles = mp.solutions.drawing_styles

    pose_est = mp_pose.Pose(
        static_image_mode=False,
        model_complexity=mp_model_complexity,
        smooth_landmarks=True,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    # ── 전처리기 (슬라이딩 윈도우 + EMA) ─────────────────────────────────────
    # CRITICAL: ema_alpha / adaptive_ema 는 학습 때와 동일해야 domain gap 방지
    preprocessor = PosePreprocessor(
        window_size=window_size,
        vis_threshold=vis_threshold,
        ema_alpha=ema_alpha,
        adaptive_ema=adaptive_ema,
    )

    # ── 카메라 ────────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(
            f"카메라 {camera_id}를 열 수 없습니다. "
            f"--camera 인덱스 또는 USB 연결을 확인하세요."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # ── 상태 변수 ─────────────────────────────────────────────────────────────
    frame_count   = 0
    last_pred     = 0
    last_conf     = 0.0
    last_landmarks = None   # 마지막 감지된 landmarks 저장
    grace_counter  = 0      # 감지 실패 프레임 카운터
    GRACE_FRAMES   = 10     # 10프레임(약 0.3초)까지 유지
    last_scores   = np.zeros(len(class_names), dtype=np.float32)
    fps_buf: deque[float] = deque(maxlen=30)
    pred_history: deque[int] = deque(maxlen=10)  # 스무딩용

    WINDOW_TITLE = "Dual-Stream Ghost-ST-GCN  |  자세 분석  [q = 종료]"
    print("[run_realtime] 시작. q 키를 누르면 종료합니다.")

    try:
        while cap.isOpened():
            t_start = time.perf_counter()

            ret, frame = cap.read()
            if not ret:
                print("[run_realtime] 프레임 캡처 실패 — 종료합니다.")
                break

            # 좌우 반전 (웹캠 거울 효과)
            frame = cv2.flip(frame, 1)

            # ── MediaPipe 추론 ────────────────────────────────────────────────
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False
            results = pose_est.process(frame_rgb)
            frame_rgb.flags.writeable = True

            if results.pose_landmarks:
                last_landmarks = results.pose_landmarks
                grace_counter  = 0
            elif grace_counter < GRACE_FRAMES:
                grace_counter += 1
            else:
                last_landmarks = None

            if last_landmarks:
                mp_draw.draw_landmarks(
                    frame,
                    last_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_draw_styles.get_default_pose_landmarks_style(),
                )
                landmark_array = np.array(
                    [[lm.x, lm.y, lm.z, lm.visibility]
                     for lm in last_landmarks.landmark],
                    dtype=np.float32,
                )
                result = preprocessor.update(landmark_array)
                if result is not None and (frame_count % infer_every == 0):
                    joint_t, bone_t = result
                    j = torch.from_numpy(joint_t).unsqueeze(0).squeeze(-1).to(device)
                    b = torch.from_numpy(bone_t).unsqueeze(0).squeeze(-1).to(device)
                    last_pred, last_conf, last_scores = infer(model, j, b)
                    pred_history.append(last_pred)
                    last_pred = Counter(pred_history).most_common(1)[0][0]
                    if last_conf < 0.70:
                        last_pred = -1
                        last_conf = 0.0
            else:
                cv2.putText(
                    frame, "No pose detected", (14, 110),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 80, 220), 2, cv2.LINE_AA,
                )

            # ── FPS 계산 (최근 30프레임 이동 평균) ───────────────────────────
            elapsed = time.perf_counter() - t_start
            fps_buf.append(1.0 / max(elapsed, 1e-6))
            fps = float(np.mean(fps_buf))

            # 버퍼 fill 비율 (PosePreprocessor._buffer 는 deque(maxlen=T))
            buf_pct = min(
                1.0,
                len(preprocessor._buffer) / window_size,
            )

            # ── 오버레이 그리기 ───────────────────────────────────────────────
            class_name = (
                "Unknown"
                if last_pred == -1
                else class_names[last_pred]
                if last_pred < len(class_names)
                else f"class_{last_pred}"
            )
            frame = draw_prediction(frame, class_name, last_conf, fps, buf_pct)

            if show_top_k:
                frame = draw_top_classes(frame, last_scores, class_names, top_k=3)

            cv2.imshow(WINDOW_TITLE, frame)
            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("[run_realtime] q 키 입력 — 종료합니다.")
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        pose_est.close()
        print("[run_realtime] 리소스 해제 완료.")


# ─────────────────────────────────────────────────────────────────────────────
# 5. CLI 진입점
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="실시간 자세 분석 — Dual-Stream Ghost-ST-GCN",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--checkpoint", type=str, required=True,
        help="체크포인트 .pt 파일 경로",
    )
    p.add_argument(
        "--classes", type=str, default=None,
        help="클래스 이름 텍스트 파일 (한 줄에 하나). 없으면 class_0, class_1, ... 사용",
    )
    p.add_argument(
        "--window", type=int, default=60,
        help="슬라이딩 윈도우 길이 (프레임). 학습 시 window_size와 일치해야 함",
    )
    p.add_argument(
        "--infer_every", type=int, default=5,
        help="N 프레임마다 모델 실행",
    )
    p.add_argument(
        "--camera", type=int, default=0,
        help="OpenCV 카메라 디바이스 인덱스",
    )
    p.add_argument(
        "--vis_threshold", type=float, default=0.5,
        help="MediaPipe landmark visibility 마스킹 임계값",
    )
    p.add_argument(
        "--ema_alpha", type=float, default=0.5,
        help="EMA 스무딩 계수 α. 학습 시 값과 반드시 일치해야 함",
    )
    p.add_argument(
        "--no_adaptive_ema", action="store_true",
        help="visibility 가중 적응형 EMA 비활성화",
    )
    p.add_argument(
        "--show_top_k", action="store_true",
        help="하단에 Top-3 클래스 확률 표시 (디버깅용)",
    )
    p.add_argument(
        "--mp_complexity", type=int, default=1, choices=[0, 1, 2],
        help="MediaPipe Pose 모델 복잡도 (0=lite, 1=full, 2=heavy)",
    )
    return p.parse_args()


def _load_class_names(path: str | None, fallback_n: int = 100) -> list[str]:
    if path and Path(path).exists():
        with open(path, encoding="utf-8") as f:
            names = [ln.strip() for ln in f if ln.strip()]
        print(f"[classes] {len(names)}개 클래스 로드: '{path}'")
        return names
    print(f"[classes] 클래스 파일 없음 — class_0 … class_{fallback_n - 1} 사용")
    return [f"class_{i}" for i in range(fallback_n)]


if __name__ == "__main__":
    args = _parse_args()
    class_names = _load_class_names(args.classes)

    run_realtime(
        checkpoint_path=args.checkpoint,
        class_names=class_names,
        window_size=args.window,
        infer_every=args.infer_every,
        camera_id=args.camera,
        vis_threshold=args.vis_threshold,
        ema_alpha=args.ema_alpha,
        adaptive_ema=not args.no_adaptive_ema,
        show_top_k=args.show_top_k,
        mp_model_complexity=args.mp_complexity,
    )
