"""
data/filter.py
==============
Visibility 기반 자동 품질 필터.

Dual-Stream Ghost-ST-GCN 파이프라인의 세 번째 단계.

  영상 파일
      → extractor.py      (프레임 → 랜드마크)
      → annotator.py      (구간 타임스탬프 적용)
      → filter.py         ◀── (품질 낮은 구간 제외)  ← 여기
      → preprocessor.py   (정규화 + bone + 윈도우)
      → dataset.py        (Dataset / DataLoader)

설계 의도
---------
유튜브 영상 등 외부 데이터는 다음과 같은 품질 문제가 흔합니다.
  - 극단적 카메라 각도 (탑뷰, 후면뷰)  →  MediaPipe 가 추정에 실패
  - 자막이 핵심 관절을 가림            →  해당 관절 visibility 가 지속적으로 0
  - 컷 편집/장면 전환                  →  몇 프레임만 검출 실패
  - 다른 사람 등장                     →  엉뚱한 인물의 자세 추정

"영상을 통째로 빼버릴지" 고민할 필요 없이, **구간 단위로 자동 필터링** 합니다.
유튜브 영상처럼 품질이 불균일한 데이터도 쓸 수 있는 구간만 자동 선별됩니다.

자동 필터 4가지 기준 (계획서 §3.3 참조)
-----------------------------------------
  1. 영상 전체 평균 visibility   < overall_vis_threshold     → 영상 전체 제외
  2. 핵심 관절 평균 visibility   < key_joint_vis_threshold   → 해당 구간 제외
  3. 구간 길이 < min_duration_sec                            → 제외 (annotator 도 동일)
  4. 구간 경계 ±buffer                                       → 제외 (annotator 가 담당)

  → 본 모듈은 (1) (2) 를 담당.  (3) (4) 는 annotator 가 이미 처리.

핵심 관절 (configs/default.yaml 의 key_joints)
----------------------------------------------
운동별로 중요한 관절이 다르므로 인덱스 리스트로 받습니다.  예시:

  스쿼트/데드리프트 (하체):
    [23, 24, 25, 26, 27, 28]
     좌고관절, 우고관절, 좌무릎, 우무릎, 좌발목, 우발목

  푸시업/벤치프레스 (상체):
    [11, 12, 13, 14, 15, 16]
     좌어깨, 우어깨, 좌팔꿈치, 우팔꿈치, 좌손목, 우손목

입력 형식
---------
extractor.py 의 출력 (T, 33, 4) 배열을 그대로 받습니다.
visibility 채널은 arr[:, :, 3] 입니다.
"""

from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Iterator

import numpy as np

from data.annotator import Segment

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────────────────────

NUM_LANDMARKS = 33
VIS_AXIS = 3  # extractor 출력에서 visibility 가 위치한 axis (axis=2 의 인덱스)


# 자주 쓰는 key_joints 프리셋 (운동별).  configs/default.yaml 에서 override 가능.
KEY_JOINT_PRESETS: dict[str, list[int]] = {
    "lower_body": [23, 24, 25, 26, 27, 28],   # 고관절/무릎/발목
    "upper_body": [11, 12, 13, 14, 15, 16],   # 어깨/팔꿈치/손목
    "full_body": [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28],
    "core":      [11, 12, 23, 24],            # 어깨 + 고관절 (몸통)
}


# ──────────────────────────────────────────────────────────────
# 거부 사유 (디버깅 / 통계용)
# ──────────────────────────────────────────────────────────────

class RejectReason(str, Enum):
    """필터가 구간을 제외한 이유."""
    EMPTY_ARRAY        = "empty_array"          # 추출된 프레임이 0
    LOW_OVERALL_VIS    = "low_overall_vis"      # 전체 평균 visibility 부족
    LOW_KEY_JOINT_VIS  = "low_key_joint_vis"    # 핵심 관절 평균 visibility 부족
    HIGH_MISS_RATIO    = "high_miss_ratio"      # 완전 미검출 프레임이 너무 많음
    TOO_SHORT          = "too_short"            # 프레임 수 부족 (min_frames 미달)


@dataclass
class FilterReport:
    """
    한 구간에 대한 필터 평가 결과.

    Attributes
    ----------
    segment            : 평가한 Segment 객체
    passed             : 통과 여부
    reason             : 실패 사유 (passed=True 면 None)
    overall_vis        : 전체 평균 visibility (모든 관절·프레임)
    key_joint_vis      : 핵심 관절 평균 visibility
    miss_ratio         : 완전 미검출(visibility 전부 0) 프레임 비율
    num_frames         : 구간 내 프레임 수
    per_joint_vis      : 관절별 평균 visibility (33,) — 디버깅 용
    """
    segment: Segment
    passed: bool
    reason: RejectReason | None = None
    overall_vis: float = 0.0
    key_joint_vis: float = 0.0
    miss_ratio: float = 0.0
    num_frames: int = 0
    per_joint_vis: np.ndarray | None = field(default=None, repr=False)

    def summary(self) -> str:
        """사람이 읽기 좋은 한 줄 요약."""
        s = self.segment
        status = "PASS" if self.passed else f"DROP[{self.reason.value}]"
        return (
            f"{status}  {s.video_id}  [{s.start_sec:>6.2f}~{s.end_sec:>6.2f}]  "
            f"{s.label}  | overall={self.overall_vis:.3f} "
            f"key={self.key_joint_vis:.3f}  miss={self.miss_ratio:.1%}  "
            f"T={self.num_frames}"
        )


# ──────────────────────────────────────────────────────────────
# QualityFilter
# ──────────────────────────────────────────────────────────────

class QualityFilter:
    """
    Visibility 기반 자동 품질 필터.

    Parameters
    ----------
    overall_vis_threshold : float, default 0.4
        영상/구간 전체 평균 visibility 가 이 값 미만이면 제외.
        극단적 각도, 영상 전반에 걸친 가림 등을 잡아냅니다.

    key_joint_vis_threshold : float, default 0.5
        핵심 관절들의 평균 visibility 가 이 값 미만이면 제외.
        무릎/고관절 등 자세 판별에 결정적인 관절이 자막 등으로
        지속적으로 가려진 경우를 잡아냅니다.

    key_joints : list[int] | str, default "lower_body"
        핵심 관절 인덱스 리스트.  문자열이면 KEY_JOINT_PRESETS 에서 로드.

    min_frames : int, default 60
        구간 내 프레임 수가 이 값 미만이면 제외.  기본 60 = window_size
        (= 슬라이딩 윈도우 한 개도 못 만드는 구간은 의미가 없음).

    max_miss_ratio : float, default 0.3
        모든 관절의 visibility 가 0 인 "완전 미검출" 프레임 비율이
        이 값을 초과하면 제외.  컷 편집·검출 실패가 많은 영상 차단.

    예시
    ----
    >>> f = QualityFilter(
    ...     overall_vis_threshold=0.4,
    ...     key_joint_vis_threshold=0.5,
    ...     key_joints="lower_body",
    ... )
    >>> # extractor 가 yield 한 (segment, array, meta) 를 그대로 평가
    >>> for seg, arr, meta in extractor.extract_from_annotations(...):
    ...     report = f.evaluate(seg, arr)
    ...     if report.passed:
    ...         # preprocessor 로 넘김
    ...         ...
    """

    def __init__(
        self,
        overall_vis_threshold: float = 0.4,
        key_joint_vis_threshold: float = 0.5,
        key_joints: list[int] | str = "lower_body",
        min_frames: int = 60,
        max_miss_ratio: float = 0.3,
    ):
        if not 0.0 <= overall_vis_threshold <= 1.0:
            raise ValueError(
                f"overall_vis_threshold 는 [0, 1] 범위여야 합니다: "
                f"{overall_vis_threshold}"
            )
        if not 0.0 <= key_joint_vis_threshold <= 1.0:
            raise ValueError(
                f"key_joint_vis_threshold 는 [0, 1] 범위여야 합니다: "
                f"{key_joint_vis_threshold}"
            )
        if min_frames < 1:
            raise ValueError(f"min_frames 는 1 이상이어야 합니다: {min_frames}")
        if not 0.0 <= max_miss_ratio <= 1.0:
            raise ValueError(
                f"max_miss_ratio 는 [0, 1] 범위여야 합니다: {max_miss_ratio}"
            )

        self.overall_vis_threshold   = overall_vis_threshold
        self.key_joint_vis_threshold = key_joint_vis_threshold
        self.min_frames              = min_frames
        self.max_miss_ratio          = max_miss_ratio

        # key_joints 정규화
        self.key_joints = self._resolve_key_joints(key_joints)
        self._validate_key_joints(self.key_joints)

        # 누적 통계
        self._reports: list[FilterReport] = []

    # ──────────────────────────────────────────────────────────
    # 헬퍼: key_joints 정규화 / 검증
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_key_joints(key_joints: list[int] | str) -> list[int]:
        if isinstance(key_joints, str):
            if key_joints not in KEY_JOINT_PRESETS:
                raise KeyError(
                    f"알 수 없는 key_joints 프리셋: '{key_joints}'.  "
                    f"사용 가능: {list(KEY_JOINT_PRESETS)}"
                )
            return list(KEY_JOINT_PRESETS[key_joints])
        return [int(i) for i in key_joints]

    @staticmethod
    def _validate_key_joints(idxs: list[int]) -> None:
        if not idxs:
            raise ValueError("key_joints 가 비어 있습니다.")
        bad = [i for i in idxs if not 0 <= i < NUM_LANDMARKS]
        if bad:
            raise ValueError(
                f"key_joints 인덱스가 [0, {NUM_LANDMARKS}) 범위를 벗어남: {bad}"
            )

    # ──────────────────────────────────────────────────────────
    # 핵심: 단일 구간 평가
    # ──────────────────────────────────────────────────────────

    def evaluate(
        self,
        segment: Segment,
        landmark_array: np.ndarray,
        *,
        record: bool = True,
    ) -> FilterReport:
        """
        하나의 (Segment, landmark_array) 페어를 평가.

        Parameters
        ----------
        segment        : annotator.Segment
        landmark_array : (T, 33, 4) float32 — extractor 의 출력
        record         : 평가 결과를 내부 통계에 누적할지 여부

        Returns
        -------
        FilterReport
        """
        # -- 빈 배열 -----------------------------------------------
        if landmark_array.ndim != 3 or landmark_array.shape[0] == 0:
            report = FilterReport(
                segment=segment,
                passed=False,
                reason=RejectReason.EMPTY_ARRAY,
                num_frames=int(landmark_array.shape[0]) if landmark_array.ndim >= 1 else 0,
            )
            if record:
                self._reports.append(report)
            return report

        if landmark_array.shape[1] != NUM_LANDMARKS or landmark_array.shape[2] < 4:
            raise ValueError(
                f"landmark_array 의 모양이 예상과 다릅니다: {landmark_array.shape}.  "
                f"기대: (T, {NUM_LANDMARKS}, 4) — extractor 출력 형식."
            )

        T = landmark_array.shape[0]
        vis = landmark_array[:, :, VIS_AXIS]  # (T, 33)

        # -- 지표 계산 ---------------------------------------------
        per_joint_vis = vis.mean(axis=0)                # (33,)
        overall_vis   = float(vis.mean())
        key_joint_vis = float(per_joint_vis[self.key_joints].mean())

        # "완전 미검출" 프레임 = 모든 관절 visibility 가 0
        miss_per_frame = np.all(vis == 0, axis=1)       # (T,)  bool
        miss_ratio = float(miss_per_frame.mean())

        # -- 판정 (우선순위 순) ------------------------------------
        # 짧은 구간 (윈도우 1개도 못 만듦)
        if T < self.min_frames:
            reason = RejectReason.TOO_SHORT
            passed = False
        # 완전 미검출 프레임 비율 과다 (컷 편집/검출 실패)
        elif miss_ratio > self.max_miss_ratio:
            reason = RejectReason.HIGH_MISS_RATIO
            passed = False
        # 전체 평균 visibility 미달 (극단적 각도, 영상 전반 가림)
        elif overall_vis < self.overall_vis_threshold:
            reason = RejectReason.LOW_OVERALL_VIS
            passed = False
        # 핵심 관절 visibility 미달 (자막 등으로 핵심 관절 지속 가림)
        elif key_joint_vis < self.key_joint_vis_threshold:
            reason = RejectReason.LOW_KEY_JOINT_VIS
            passed = False
        else:
            reason = None
            passed = True

        report = FilterReport(
            segment=segment,
            passed=passed,
            reason=reason,
            overall_vis=overall_vis,
            key_joint_vis=key_joint_vis,
            miss_ratio=miss_ratio,
            num_frames=T,
            per_joint_vis=per_joint_vis,
        )
        if record:
            self._reports.append(report)
        return report

    # ──────────────────────────────────────────────────────────
    # 배치 / 스트림 처리
    # ──────────────────────────────────────────────────────────

    def filter_stream(
        self,
        stream: Iterable[tuple[Segment, np.ndarray, object]],
    ) -> Iterator[tuple[Segment, np.ndarray, object]]:
        """
        extractor 의 yield 결과를 그대로 받아 통과한 항목만 yield.

        extractor.extract_from_annotations() 와 자연스럽게 체이닝됩니다.

        예시:
        >>> for seg, arr, meta in qf.filter_stream(
        ...         extractor.extract_from_annotations(sbv, video_resolver)):
        ...     # 여기까지 온 항목은 모두 품질 검증 통과
        ...     ...
        """
        for seg, arr, meta in stream:
            report = self.evaluate(seg, arr)
            if report.passed:
                yield seg, arr, meta
            else:
                logger.info("DROP  %s", report.summary())

    def filter_list(
        self,
        items: list[tuple[Segment, np.ndarray]],
    ) -> list[tuple[Segment, np.ndarray]]:
        """리스트 입력 / 리스트 출력 버전 (in-memory 일괄 처리)."""
        out: list[tuple[Segment, np.ndarray]] = []
        for seg, arr in items:
            if self.evaluate(seg, arr).passed:
                out.append((seg, arr))
        return out

    # ──────────────────────────────────────────────────────────
    # 영상 전체 (구간 무관) 판정 — 사전 스크리닝용
    # ──────────────────────────────────────────────────────────

    def evaluate_full_video(
        self,
        video_id: str,
        landmark_array: np.ndarray,
    ) -> tuple[bool, dict]:
        """
        영상 전체를 한 번에 평가 — 구간 분할 전에 영상을 통째로 거를 때 사용.

        계획서 §3.3 의 "전체 평균 visibility < 0.4 → 영상 전체 제외" 규칙.

        Returns
        -------
        (passed, info_dict)
        """
        if landmark_array.ndim != 3 or landmark_array.shape[0] == 0:
            return False, {"reason": RejectReason.EMPTY_ARRAY.value}

        vis = landmark_array[:, :, VIS_AXIS]
        overall_vis = float(vis.mean())
        miss_ratio  = float(np.all(vis == 0, axis=1).mean())

        if overall_vis < self.overall_vis_threshold:
            passed = False
            reason = RejectReason.LOW_OVERALL_VIS.value
        elif miss_ratio > self.max_miss_ratio:
            passed = False
            reason = RejectReason.HIGH_MISS_RATIO.value
        else:
            passed = True
            reason = None

        info = {
            "video_id":    video_id,
            "overall_vis": overall_vis,
            "miss_ratio":  miss_ratio,
            "num_frames":  int(landmark_array.shape[0]),
            "reason":      reason,
        }
        if not passed:
            logger.info(
                "영상 전체 제외: %s  (overall=%.3f, miss=%.1f%%, reason=%s)",
                video_id, overall_vis, miss_ratio * 100, reason,
            )
        return passed, info

    # ──────────────────────────────────────────────────────────
    # 통계
    # ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """누적된 평가 결과 요약."""
        if not self._reports:
            return {"num_evaluated": 0, "num_passed": 0, "pass_rate": 0.0}

        total  = len(self._reports)
        passed = sum(1 for r in self._reports if r.passed)
        reasons = Counter(
            r.reason.value for r in self._reports if r.reason is not None
        )

        # 라벨별 pass rate (클래스 불균형 진단)
        by_label_total: Counter[str] = Counter()
        by_label_pass:  Counter[str] = Counter()
        for r in self._reports:
            by_label_total[r.segment.label] += 1
            if r.passed:
                by_label_pass[r.segment.label] += 1
        per_label = {
            label: {
                "total":  by_label_total[label],
                "passed": by_label_pass[label],
                "rate":   by_label_pass[label] / by_label_total[label],
            }
            for label in by_label_total
        }

        return {
            "num_evaluated":     total,
            "num_passed":        passed,
            "num_dropped":       total - passed,
            "pass_rate":         passed / total,
            "drop_reasons":      dict(reasons),
            "per_label":         per_label,
        }

    @property
    def reports(self) -> list[FilterReport]:
        """누적된 모든 FilterReport (검사 순서대로)."""
        return list(self._reports)

    def reset_stats(self) -> None:
        """누적 통계 초기화."""
        self._reports.clear()


# ──────────────────────────────────────────────────────────────
# CLI / smoke test
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 직접 실행 (`python data/filter.py`) 시에도 data.annotator 임포트가
    # 동작하도록 부모 디렉토리를 sys.path 에 추가.
    import sys
    from pathlib import Path
    _ROOT = Path(__file__).resolve().parents[1]
    if str(_ROOT) not in sys.path:
        sys.path.insert(0, str(_ROOT))

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    rng = np.random.default_rng(0)

    def make_arr(T: int, vis_pattern: np.ndarray) -> np.ndarray:
        """(T, 33, 4) 배열 생성.  vis_pattern 모양 (T, 33)."""
        arr = rng.random((T, NUM_LANDMARKS, 4), dtype=np.float32)
        arr[:, :, 3] = vis_pattern.astype(np.float32)
        return arr

    # 시나리오 1 — 좋은 영상 (모든 관절 vis 0.9)
    good = make_arr(120, np.full((120, NUM_LANDMARKS), 0.9))

    # 시나리오 2 — 영상 전체 가림 (vis 평균 0.2 < 0.4)
    low = make_arr(120, np.full((120, NUM_LANDMARKS), 0.2))

    # 시나리오 3 — 핵심 관절(무릎/고관절)만 가림, 나머지는 OK
    mid_vis = np.full((120, NUM_LANDMARKS), 0.8)
    mid_vis[:, [23, 24, 25, 26, 27, 28]] = 0.2   # 하체 가림
    legs_blocked = make_arr(120, mid_vis)

    # 시나리오 4 — 너무 짧음 (30 프레임 < min_frames=60)
    short = make_arr(30, np.full((30, NUM_LANDMARKS), 0.9))

    # 시나리오 5 — 컷 편집: 50% 의 프레임이 완전 미검출
    cut = make_arr(120, np.full((120, NUM_LANDMARKS), 0.9))
    cut[:60, :, 3] = 0.0  # 절반 미검출

    # 시나리오 6 — 빈 배열
    empty = np.zeros((0, NUM_LANDMARKS, 4), dtype=np.float32)

    cases = [
        (Segment("vid1",   0,   4, "squat_correct"),    good,         "GOOD"),
        (Segment("vid2",   0,   4, "squat_correct"),    low,          "LOW OVERALL"),
        (Segment("vid3",   0,   4, "squat_correct"),    legs_blocked, "LEGS BLOCKED"),
        (Segment("vid4",   0,   1, "squat_correct"),    short,        "TOO SHORT"),
        (Segment("vid5",   0,   4, "squat_correct"),    cut,          "HIGH MISS"),
        (Segment("vid6",   0,   4, "squat_correct"),    empty,        "EMPTY"),
        (Segment("vid7",   0,   4, "deadlift_correct"), good,         "GOOD other label"),
    ]

    print("\n[1] 개별 평가")
    qf = QualityFilter(
        overall_vis_threshold=0.4,
        key_joint_vis_threshold=0.5,
        key_joints="lower_body",
        min_frames=60,
        max_miss_ratio=0.3,
    )
    for seg, arr, desc in cases:
        r = qf.evaluate(seg, arr)
        print(f"  [{desc:>17}] {r.summary()}")

    print("\n[2] 통계")
    s = qf.stats()
    print(f"  evaluated={s['num_evaluated']}, passed={s['num_passed']}, "
          f"dropped={s['num_dropped']}, pass_rate={s['pass_rate']:.1%}")
    print(f"  drop_reasons: {s['drop_reasons']}")
    print(f"  per_label:")
    for label, info in s["per_label"].items():
        print(f"    {label}: {info['passed']}/{info['total']} "
              f"({info['rate']:.1%})")

    print("\n[3] filter_stream (extractor 체이닝 시뮬레이션)")
    qf2 = QualityFilter(key_joints="lower_body")
    stream = (
        (seg, arr, {"meta": "dummy"})
        for seg, arr, _ in cases
    )
    kept = list(qf2.filter_stream(stream))
    print(f"  입력 {len(cases)} 개 중 통과 {len(kept)} 개")
    for seg, _, _ in kept:
        print(f"    PASS: {seg.video_id} ({seg.label})")

    print("\n[4] 영상 전체 사전 스크리닝 evaluate_full_video")
    for desc, arr in [("GOOD whole video", good),
                      ("LOW whole video",  low),
                      ("CUT whole video",  cut)]:
        ok, info = qf.evaluate_full_video(desc, arr)
        print(f"  {desc}: passed={ok}  info={info}")

    print("\n[5] 다른 운동에 다른 key_joints 사용")
    upper_qf = QualityFilter(key_joints="upper_body")
    r_upper = upper_qf.evaluate(
        Segment("vid_pushup", 0, 4, "pushup_correct"),
        legs_blocked,   # 다리는 가려졌지만 상체는 잘 보임
    )
    print(f"  PUSHUP + lower blocked → {r_upper.summary()}")
    print("  (다리만 가린 영상도 상체 운동 분석엔 유효 → PASS 기대)")

    print("\n✓ 모든 smoke test 완료")
