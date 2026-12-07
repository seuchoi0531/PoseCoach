"""
inference/postprocess.py
========================
모델 예측 결과 → 사용자 피드백 메시지 변환 모듈.

────────────────────────────────────────────────────────────────
파일 역할 (inference/ 패키지 내 위치)
────────────────────────────────────────────────────────────────
  inference/
    ├── realtime.py       카메라 루프 → 모델 추론 → 이 모듈 호출
    └── postprocess.py    ← 이 파일
                             pred_class + confidence
                                 → 안정화(PredictionSmoother)
                                 → 피드백 문자열(FeedbackRegistry)
                                 → 화면 출력

────────────────────────────────────────────────────────────────
모듈 구성 (4개 컴포넌트)
────────────────────────────────────────────────────────────────
  1. FeedbackRegistry  — class_name → (피드백 메시지, 심각도) 매핑 테이블
                         JSON 파일로 외부 커스터마이즈 가능

  2. PredictionSmoother — 예측 temporal 안정화
                          다수결 투표 + confidence 가중 투표 선택 가능
                          리스크 대응: "자세 전환 구간 오분류 →
                          예측 결과에 sliding average 적용" (계획서 §6)

  3. pred_to_feedback() — 단발성 변환 헬퍼
                          class_idx → FeedbackResult 데이터클래스

  4. PostProcessor      — PredictionSmoother + FeedbackRegistry 통합.
                          realtime.py 에서 인스턴스 하나로 사용.

────────────────────────────────────────────────────────────────
자세 클래스 설계 (계획서 §3.2 기준)
────────────────────────────────────────────────────────────────
  운동      | 클래스명                | 피드백 메시지 예시
  ─────────────────────────────────────────────────────────────
  스쿼트    | squat_correct           | "스쿼트 자세가 좋아요!"
            | squat_knee_cave         | "무릎이 안쪽으로 쏠리고 있어요"
            | squat_forward_lean      | "상체가 너무 앞으로 기울었어요"
            | squat_shallow           | "더 깊이 앉아주세요"
  데드리프트| deadlift_correct        | "데드리프트 자세가 좋아요!"
            | deadlift_rounded_back   | "허리가 굽어있어요, 등을 펴주세요"
            | deadlift_bar_far        | "바벨이 몸에서 너무 떨어져 있어요"
  푸시업    | pushup_correct          | "푸시업 자세가 좋아요!"
            | pushup_hip_sag          | "엉덩이가 처지고 있어요, 코어에 힘을 주세요"
            | pushup_elbow_flare      | "팔꿈치가 너무 벌어지고 있어요"

────────────────────────────────────────────────────────────────
realtime.py 연동 방식
────────────────────────────────────────────────────────────────
  from inference.postprocess import PostProcessor

  processor = PostProcessor.from_json("configs/feedback.json")
  # 또는: PostProcessor(class_names=class_names)  ← 기본 피드백 사용

  # 매 추론마다:
  result = processor.update(pred_class, confidence, all_scores)
  # result.message    : 화면에 표시할 피드백 문자열
  # result.severity   : "good" | "warning" | "error"
  # result.smoothed_class : 안정화된 클래스 인덱스
  # result.is_correct : 올바른 자세 여부
"""

from __future__ import annotations

import json
from collections import Counter, deque
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# 1. 심각도 Enum
# ─────────────────────────────────────────────────────────────────────────────

class Severity(str, Enum):
    """피드백 심각도. 화면 색상 및 알림 강도 결정에 사용."""
    GOOD    = "good"      # 올바른 자세 — 녹색
    WARNING = "warning"   # 주의 필요 — 노란색
    ERROR   = "error"     # 즉시 교정 필요 — 빨간색
    UNKNOWN = "unknown"   # confidence 부족 — 회색


# ─────────────────────────────────────────────────────────────────────────────
# 2. 피드백 결과 데이터클래스
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FeedbackResult:
    """
    PostProcessor.update() 가 반환하는 피드백 결과 묶음.

    Attributes:
        raw_class      : 모델이 출력한 원본 class index (안정화 전)
        smoothed_class : PredictionSmoother 가 안정화한 class index
        confidence     : 원본 confidence (0~1)
        message        : 화면에 표시할 피드백 문자열
        severity       : 심각도 — 화면 색상에 매핑
        is_correct     : True이면 올바른 자세 (Severity.GOOD)
        class_name     : smoothed_class 에 해당하는 문자열 이름
    """
    raw_class      : int
    smoothed_class : int
    confidence     : float
    message        : str
    severity       : Severity
    is_correct     : bool
    class_name     : str

    @property
    def color_bgr(self) -> tuple[int, int, int]:
        """OpenCV 오버레이용 BGR 색상."""
        return {
            Severity.GOOD    : (0, 220, 80),
            Severity.WARNING : (0, 200, 220),
            Severity.ERROR   : (0, 80, 220),
            Severity.UNKNOWN : (140, 140, 140),
        }[self.severity]


# ─────────────────────────────────────────────────────────────────────────────
# 3. FeedbackRegistry — 클래스명 → 피드백 메시지 매핑 테이블
# ─────────────────────────────────────────────────────────────────────────────

# 기본 피드백 테이블 (계획서 §3.2 클래스 설계 기반)
# JSON 파일로 외부에서 override 가능.
_DEFAULT_FEEDBACK: dict[str, dict] = {
    # ── 스쿼트 ──────────────────────────────────────────────────
    "squat_correct": {
        "message" : "스쿼트 자세가 좋아요!",
        "severity": Severity.GOOD,
    },
    "squat_knee_cave": {
        "message" : "무릎이 안쪽으로 쏠리고 있어요. 무릎을 발 끝 방향으로 밀어주세요.",
        "severity": Severity.ERROR,
    },
    "squat_forward_lean": {
        "message" : "상체가 너무 앞으로 기울었어요. 가슴을 펴고 시선을 정면으로 향해주세요.",
        "severity": Severity.WARNING,
    },
    "squat_shallow": {
        "message" : "더 깊이 앉아주세요. 허벅지가 지면과 평행이 될 때까지 내려가 보세요.",
        "severity": Severity.WARNING,
    },

    # ── 데드리프트 ───────────────────────────────────────────────
    "deadlift_correct": {
        "message" : "데드리프트 자세가 좋아요!",
        "severity": Severity.GOOD,
    },
    "deadlift_rounded_back": {
        "message" : "허리가 굽어있어요. 등을 곧게 펴고 코어에 힘을 주세요.",
        "severity": Severity.ERROR,
    },
    "deadlift_bar_far": {
        "message" : "바벨이 몸에서 너무 멀리 있어요. 바벨을 몸 가까이 유지해주세요.",
        "severity": Severity.WARNING,
    },

    # ── 푸시업 ──────────────────────────────────────────────────
    "pushup_correct": {
        "message" : "푸시업 자세가 좋아요!",
        "severity": Severity.GOOD,
    },
    "pushup_hip_sag": {
        "message" : "엉덩이가 처지고 있어요. 코어에 힘을 주고 몸을 일직선으로 유지해주세요.",
        "severity": Severity.ERROR,
    },
    "pushup_elbow_flare": {
        "message" : "팔꿈치가 너무 벌어지고 있어요. 팔꿈치를 몸 쪽으로 당겨주세요.",
        "severity": Severity.WARNING,
    },
}

# confidence 미달 시 표시할 메시지 (클래스 무관)
_LOW_CONFIDENCE_MESSAGE = "자세를 분석하고 있어요..."
_BUFFERING_MESSAGE      = "버퍼를 채우는 중이에요..."


class FeedbackRegistry:
    """
    클래스명(str) → 피드백 메시지 / 심각도 매핑 테이블.

    기본 테이블(_DEFAULT_FEEDBACK)을 내장하고 있으며,
    JSON 파일로 외부 커스터마이즈 가능.

    JSON 형식 (configs/feedback.json 예시):
    {
        "squat_correct": {
            "message" : "스쿼트 자세가 좋아요!",
            "severity": "good"
        },
        "squat_knee_cave": {
            "message" : "무릎이 안쪽으로 쏠리고 있어요.",
            "severity": "error"
        }
    }
    """

    def __init__(self, table: dict[str, dict] | None = None):
        """
        Args:
            table : {class_name: {"message": str, "severity": str|Severity}}
                    None 이면 기본 테이블 사용.
        """
        raw = table if table is not None else _DEFAULT_FEEDBACK
        # severity 값을 Severity enum으로 정규화
        self._table: dict[str, dict] = {}
        for cls_name, entry in raw.items():
            sev = entry.get("severity", Severity.WARNING)
            if isinstance(sev, str):
                sev = Severity(sev.lower())
            self._table[cls_name] = {
                "message" : str(entry.get("message", cls_name)),
                "severity": sev,
            }

    @classmethod
    def from_json(cls, path: str | Path) -> "FeedbackRegistry":
        """
        JSON 파일에서 피드백 테이블을 로드한다.
        파일이 없으면 기본 테이블로 폴백하고 경고를 출력한다.
        """
        path = Path(path)
        if not path.exists():
            print(f"[FeedbackRegistry] '{path}' 없음 — 기본 피드백 테이블 사용")
            return cls()
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        print(f"[FeedbackRegistry] '{path}' 로드 — {len(data)}개 클래스")
        return cls(data)

    def get(self, class_name: str) -> tuple[str, Severity]:
        """
        클래스명으로 (피드백 메시지, 심각도) 반환.
        등록되지 않은 클래스명은 class_name 자체를 메시지로 반환.
        """
        if class_name in self._table:
            entry = self._table[class_name]
            return entry["message"], entry["severity"]
        # 미등록 클래스 — 클래스명 그대로 표시
        return class_name, Severity.UNKNOWN

    def is_correct(self, class_name: str) -> bool:
        """해당 클래스가 올바른 자세(GOOD)인지 반환."""
        _, sev = self.get(class_name)
        return sev == Severity.GOOD

    def register(self, class_name: str, message: str, severity: Severity) -> None:
        """런타임에 새 클래스 피드백을 동적으로 등록한다."""
        self._table[class_name] = {"message": message, "severity": severity}

    def save_json(self, path: str | Path) -> None:
        """현재 테이블을 JSON 파일로 저장한다 (configs/feedback.json 생성용)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        export = {
            cls: {"message": v["message"], "severity": v["severity"].value}
            for cls, v in self._table.items()
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(export, f, ensure_ascii=False, indent=2)
        print(f"[FeedbackRegistry] 저장 완료: '{path}'")

    def __len__(self) -> int:
        return len(self._table)

    def __repr__(self) -> str:
        return f"FeedbackRegistry({len(self._table)} classes)"


# ─────────────────────────────────────────────────────────────────────────────
# 4. PredictionSmoother — 예측 temporal 안정화
# ─────────────────────────────────────────────────────────────────────────────

class PredictionSmoother:
    """
    연속된 N번의 예측을 집계해 순간적인 오분류(jitter)를 억제한다.

    리스크 대응 (계획서 §6):
        "자세 전환 구간 오분류 → 예측 결과에 sliding average 적용"

    두 가지 집계 방식 선택 가능:
        "majority"    : 최근 N 예측 중 가장 많이 나온 클래스 반환.
                        단순하고 해석하기 쉬움.
        "score_mean"  : 각 예측의 score 벡터 평균 → argmax.
                        신뢰도 정보를 활용하므로 confidence 분산이 클 때 유리.

    Args:
        window_size  : 집계할 최근 예측 수 (기본 5).
                       infer_every=5 기준으로 약 1초치 예측을 평균하는 셈.
        mode         : "majority" | "score_mean"
        min_count    : 이 수 이상 예측이 쌓이기 전까지는 raw 예측 반환.
    """

    def __init__(
        self,
        window_size: int = 5,
        mode: str = "majority",
        min_count: int = 1,
    ):
        assert mode in ("majority", "score_mean"), \
            f"mode는 'majority' 또는 'score_mean' 이어야 합니다. 받은 값: {mode}"
        self.window_size = window_size
        self.mode        = mode
        self.min_count   = min_count

        self._pred_buf : deque[int]         = deque(maxlen=window_size)
        self._score_buf: deque[np.ndarray]  = deque(maxlen=window_size)

    def update(
        self,
        pred_class: int,
        all_scores: np.ndarray,
    ) -> int:
        """
        새 예측을 버퍼에 추가하고 안정화된 class index를 반환한다.

        Args:
            pred_class : 모델의 원본 argmax 결과
            all_scores : (num_classes,) 전체 fused score 벡터

        Returns:
            smoothed_class : 안정화된 class index
        """
        self._pred_buf.append(pred_class)
        self._score_buf.append(all_scores)

        # 버퍼가 min_count 미만이면 raw 값 반환
        if len(self._pred_buf) < self.min_count:
            return pred_class

        if self.mode == "majority":
            # 다수결 투표
            counter = Counter(self._pred_buf)
            return counter.most_common(1)[0][0]
        else:
            # score 벡터 평균 → argmax
            mean_score = np.mean(list(self._score_buf), axis=0)
            return int(np.argmax(mean_score))

    def reset(self) -> None:
        """버퍼를 초기화한다 (운동 종목 전환 시 사용)."""
        self._pred_buf.clear()
        self._score_buf.clear()

    @property
    def is_ready(self) -> bool:
        """min_count 이상 예측이 누적됐는지 여부."""
        return len(self._pred_buf) >= self.min_count

    def __repr__(self) -> str:
        return (
            f"PredictionSmoother("
            f"window={self.window_size}, mode={self.mode!r}, "
            f"buffer={len(self._pred_buf)}/{self.window_size})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 5. pred_to_feedback() — 단발성 변환 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

def pred_to_feedback(
    pred_class: int,
    confidence: float,
    class_names: list[str],
    registry: FeedbackRegistry,
    confidence_threshold: float = 0.35,
) -> FeedbackResult:
    """
    클래스 인덱스 + confidence → FeedbackResult 변환.

    안정화(PredictionSmoother)를 거치지 않는 단발성 변환 헬퍼.
    realtime.py 처럼 매 추론마다 바로 출력이 필요한 경우에 사용.
    안정화까지 원하면 PostProcessor.update() 를 사용하세요.

    Args:
        pred_class           : 모델 argmax 결과 (int)
        confidence           : score[pred] / sum(score) ∈ [0, 1]
        class_names          : 학습 시 사용한 클래스 이름 리스트 (순서 일치 필수)
        registry             : FeedbackRegistry 인스턴스
        confidence_threshold : 이 값 미만이면 UNKNOWN 메시지 반환

    Returns:
        FeedbackResult
    """
    # 클래스 이름 조회
    if 0 <= pred_class < len(class_names):
        cls_name = class_names[pred_class]
    else:
        cls_name = f"class_{pred_class}"

    # confidence 임계값 미달 → 불확실 피드백
    if confidence < confidence_threshold:
        return FeedbackResult(
            raw_class      = pred_class,
            smoothed_class = pred_class,
            confidence     = confidence,
            message        = _LOW_CONFIDENCE_MESSAGE,
            severity       = Severity.UNKNOWN,
            is_correct     = False,
            class_name     = cls_name,
        )

    message, severity = registry.get(cls_name)
    return FeedbackResult(
        raw_class      = pred_class,
        smoothed_class = pred_class,
        confidence     = confidence,
        message        = message,
        severity       = severity,
        is_correct     = severity == Severity.GOOD,
        class_name     = cls_name,
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. PostProcessor — Smoother + Registry 통합 클래스
# ─────────────────────────────────────────────────────────────────────────────

class PostProcessor:
    """
    PredictionSmoother 와 FeedbackRegistry 를 통합한 메인 후처리 클래스.

    realtime.py 에서 인스턴스 하나를 생성해 매 추론마다 .update() 를 호출한다.

    Usage:
        # 기본 피드백 테이블 사용
        processor = PostProcessor(class_names=class_names)

        # 외부 JSON 피드백 파일 사용
        processor = PostProcessor.from_json(
            class_names=class_names,
            feedback_json="configs/feedback.json",
        )

        # 매 추론마다 호출
        result = processor.update(pred_class, confidence, all_scores)
        print(result.message)   # "무릎이 안쪽으로 쏠리고 있어요. ..."
        print(result.severity)  # Severity.ERROR
    """

    def __init__(
        self,
        class_names: list[str],
        registry: FeedbackRegistry | None = None,
        smoother_window: int = 5,
        smoother_mode: str = "majority",
        confidence_threshold: float = 0.35,
    ):
        """
        Args:
            class_names          : 학습 시 사용한 클래스 이름 리스트 (순서 일치 필수)
            registry             : FeedbackRegistry. None 이면 기본 테이블로 생성.
            smoother_window      : PredictionSmoother 집계 윈도우 크기.
                                   infer_every=5 기준 → 5이면 약 1초치 안정화.
            smoother_mode        : "majority" | "score_mean"
            confidence_threshold : 이 값 미만이면 "분석 중..." 메시지 반환.
        """
        self.class_names          = class_names
        self.registry             = registry if registry is not None else FeedbackRegistry()
        self.confidence_threshold = confidence_threshold
        self._smoother = PredictionSmoother(
            window_size=smoother_window,
            mode=smoother_mode,
            min_count=1,
        )

    @classmethod
    def from_json(
        cls,
        class_names: list[str],
        feedback_json: str | Path,
        **kwargs,
    ) -> "PostProcessor":
        """
        외부 JSON 파일에서 피드백 테이블을 로드해 PostProcessor 생성.

        Args:
            class_names   : 클래스 이름 리스트
            feedback_json : configs/feedback.json 경로
            **kwargs      : PostProcessor.__init__ 의 나머지 인자
        """
        registry = FeedbackRegistry.from_json(feedback_json)
        return cls(class_names=class_names, registry=registry, **kwargs)

    def update(
        self,
        pred_class: int,
        confidence: float,
        all_scores: np.ndarray,
    ) -> FeedbackResult:
        """
        새 추론 결과를 받아 안정화된 피드백을 반환한다.

        Pipeline:
            pred_class, all_scores
                → PredictionSmoother.update()   (temporal 안정화)
                → pred_to_feedback()            (클래스 → 메시지 변환)
                → FeedbackResult

        Args:
            pred_class  : 모델 argmax 결과 (int)
            confidence  : score[pred] / sum(score) ∈ [0, 1]
            all_scores  : (num_classes,) 전체 fused score 벡터

        Returns:
            FeedbackResult — smoothed_class 는 안정화된 클래스 인덱스
        """
        # 1. temporal 안정화
        smoothed = self._smoother.update(pred_class, all_scores)

        # 2. 안정화된 클래스 기준으로 피드백 생성
        result = pred_to_feedback(
            pred_class           = smoothed,
            confidence           = confidence,
            class_names          = self.class_names,
            registry             = self.registry,
            confidence_threshold = self.confidence_threshold,
        )

        # raw_class 는 안정화 전 원본 값으로 보존
        return FeedbackResult(
            raw_class      = pred_class,
            smoothed_class = smoothed,
            confidence     = confidence,
            message        = result.message,
            severity       = result.severity,
            is_correct     = result.is_correct,
            class_name     = result.class_name,
        )

    def reset(self) -> None:
        """Smoother 버퍼 초기화 (운동 종목 전환 시 사용)."""
        self._smoother.reset()

    def __repr__(self) -> str:
        return (
            f"PostProcessor("
            f"classes={len(self.class_names)}, "
            f"registry={self.registry}, "
            f"smoother={self._smoother})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# 7. 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    print("=" * 64)
    print("inference/postprocess.py  동작 확인")
    print("=" * 64)

    # 프로젝트 계획서 §3.2 기준 클래스 목록
    CLASS_NAMES = [
        "squat_correct",
        "squat_knee_cave",
        "squat_forward_lean",
        "squat_shallow",
        "deadlift_correct",
        "deadlift_rounded_back",
        "deadlift_bar_far",
        "pushup_correct",
        "pushup_hip_sag",
        "pushup_elbow_flare",
    ]
    NUM_CLASSES = len(CLASS_NAMES)

    # ── [1] FeedbackRegistry ───────────────────────────────────────────────
    print("\n[1] FeedbackRegistry 기본 테이블")
    registry = FeedbackRegistry()
    print(f"   등록 클래스 수: {len(registry)}")
    for cls in CLASS_NAMES:
        msg, sev = registry.get(cls)
        print(f"   {cls:30s} | {sev.value:8s} | {msg}")
    print("   ✓ OK")

    # ── [2] JSON 저장 / 로드 ──────────────────────────────────────────────
    print("\n[2] JSON 저장 / 로드")
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w") as f:
        tmp_path = f.name
    try:
        registry.save_json(tmp_path)
        loaded_registry = FeedbackRegistry.from_json(tmp_path)
        assert len(loaded_registry) == len(registry)
        msg_orig, sev_orig = registry.get("squat_knee_cave")
        msg_load, sev_load = loaded_registry.get("squat_knee_cave")
        assert msg_orig == msg_load and sev_orig == sev_load
        print(f"   저장 → 로드 일치 ✓  ({len(loaded_registry)}개 클래스)")
    finally:
        os.unlink(tmp_path)

    # ── [3] pred_to_feedback — 단발성 변환 ───────────────────────────────
    print("\n[3] pred_to_feedback()")
    scores_good = np.zeros(NUM_CLASSES, dtype=np.float32)
    scores_good[CLASS_NAMES.index("squat_correct")] = 0.9
    result = pred_to_feedback(
        pred_class=CLASS_NAMES.index("squat_correct"),
        confidence=0.9,
        class_names=CLASS_NAMES,
        registry=registry,
    )
    assert result.severity == Severity.GOOD
    assert result.is_correct is True
    print(f"   squat_correct → severity={result.severity.value}, is_correct={result.is_correct}")
    print(f"   message: {result.message}")

    result_err = pred_to_feedback(
        pred_class=CLASS_NAMES.index("squat_knee_cave"),
        confidence=0.75,
        class_names=CLASS_NAMES,
        registry=registry,
    )
    assert result_err.severity == Severity.ERROR
    assert result_err.is_correct is False
    print(f"   squat_knee_cave → severity={result_err.severity.value}, is_correct={result_err.is_correct}")
    print(f"   message: {result_err.message}")

    # confidence 미달 케이스
    result_low = pred_to_feedback(
        pred_class=0, confidence=0.10,
        class_names=CLASS_NAMES, registry=registry,
    )
    assert result_low.severity == Severity.UNKNOWN
    print(f"   conf=0.10 → severity={result_low.severity.value}, message='{result_low.message}'")
    print("   ✓ OK")

    # ── [4] PredictionSmoother — majority 모드 ───────────────────────────
    print("\n[4] PredictionSmoother (majority)")
    smoother = PredictionSmoother(window_size=5, mode="majority")
    dummy_scores = np.ones(NUM_CLASSES) / NUM_CLASSES
    # 올바른 자세 3번, 오류 자세 2번 → 올바른 자세가 다수결 승
    preds = [0, 0, 1, 0, 1]
    for i, p in enumerate(preds):
        smoothed = smoother.update(p, dummy_scores)
        print(f"   step {i+1}: raw={p}  smoothed={smoothed}")
    assert smoothed == 0, f"다수결 결과가 0이어야 하는데 {smoothed}"
    smoother.reset()
    print(f"   reset 후 버퍼: {len(smoother._pred_buf)}  ✓ OK")

    # ── [5] PredictionSmoother — score_mean 모드 ────────────────────────
    print("\n[5] PredictionSmoother (score_mean)")
    smoother_sm = PredictionSmoother(window_size=3, mode="score_mean")
    # class 0이 항상 높은 score를 가진 경우
    for _ in range(3):
        sc = np.zeros(NUM_CLASSES)
        sc[0] = 0.8
        smoothed_sm = smoother_sm.update(1, sc)  # raw=1이지만 score는 0이 높음
    assert smoothed_sm == 0, f"score_mean 결과가 0이어야 하는데 {smoothed_sm}"
    print(f"   raw=1이지만 score_mean → smoothed={smoothed_sm}  ✓ OK")

    # ── [6] PostProcessor 통합 ─────────────────────────────────────────
    print("\n[6] PostProcessor 통합")
    processor = PostProcessor(
        class_names=CLASS_NAMES,
        smoother_window=3,
        smoother_mode="majority",
        confidence_threshold=0.35,
    )
    print(f"   {processor}")

    # 동일 클래스 3번 → 안정화
    sc_err = np.zeros(NUM_CLASSES)
    sc_err[CLASS_NAMES.index("squat_knee_cave")] = 0.85
    for i in range(3):
        res = processor.update(
            pred_class = CLASS_NAMES.index("squat_knee_cave"),
            confidence = 0.85,
            all_scores = sc_err,
        )
    assert res.smoothed_class == CLASS_NAMES.index("squat_knee_cave")
    assert res.severity == Severity.ERROR
    print(f"   3회 연속 squat_knee_cave → severity={res.severity.value}")
    print(f"   message: {res.message}")
    print(f"   color_bgr: {res.color_bgr}")

    processor.reset()
    print(f"   reset ✓")
    print("   ✓ OK")

    # ── [7] FeedbackResult.color_bgr 검증 ────────────────────────────────
    print("\n[7] FeedbackResult.color_bgr")
    for sev, expected in [
        (Severity.GOOD,    (0, 220, 80)),
        (Severity.WARNING, (0, 200, 220)),
        (Severity.ERROR,   (0, 80, 220)),
        (Severity.UNKNOWN, (140, 140, 140)),
    ]:
        dummy = FeedbackResult(0, 0, 1.0, "", sev, sev == Severity.GOOD, "")
        assert dummy.color_bgr == expected, f"{sev}: {dummy.color_bgr} != {expected}"
        print(f"   {sev.value:8s} → BGR={dummy.color_bgr}  ✓")

    print("\n" + "=" * 64)
    print("모든 테스트 통과 ✓")
    print("=" * 64)
    sys.exit(0)
