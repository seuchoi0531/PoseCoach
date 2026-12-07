"""
data/annotator.py
=================
구간 기반 어노테이션 관리 모듈.

Dual-Stream Ghost-ST-GCN 파이프라인의 두 번째 단계.

  영상 파일
      → extractor.py      (프레임 → 랜드마크)
      → annotator.py      ◀── (구간 타임스탬프 적용)  ← 여기
      → filter.py         (품질 낮은 구간 제외)
      → preprocessor.py   (정규화 + bone + 윈도우)
      → dataset.py        (Dataset / DataLoader)

이 모듈은 다음을 담당합니다.
  1. CSV/JSON 어노테이션 파일 읽기 / 쓰기
  2. 구간 경계 버퍼 적용  (전환 노이즈 차단 — 양쪽 끝 ±buffer_sec 잘라냄)
  3. 너무 짧은 구간 자동 제외  (window_size 보다 짧은 구간은 윈도우 생성 불가)
  4. 구간 검증  (start < end, 음수 timestamp, 같은 video 내 오버랩 등)
  5. 클래스 라벨 ↔ 정수 인덱스 매핑
  6. 추출기/필터에서 사용할 표준 Segment 리스트 제공

CSV 포맷:
  video_id,start_sec,end_sec,label,quality_note
  squat_session_01,0,45,squat_correct,
  squat_session_01,45,70,squat_knee_cave,
  youtube_clip_03,15,90,deadlift_correct,자막 있음
"""

from __future__ import annotations

import csv
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Iterable

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# Segment 데이터 구조
# ──────────────────────────────────────────────────────────────

@dataclass
class Segment:
    """
    하나의 라벨된 영상 구간.

    Attributes
    ----------
    video_id : 영상 식별자 (확장자 제외 권장).  예: "squat_session_01"
    start_sec : 구간 시작 시각 (초)
    end_sec : 구간 종료 시각 (초)
    label : 클래스 이름 (문자열)  예: "squat_correct"
    label_index : 정수 라벨 (LabelMap 적용 후 채워짐).  미적용 시 -1
    quality_note : 라벨러 메모 (필수 아님)
    """
    video_id: str
    start_sec: float
    end_sec: float
    label: str
    label_index: int = -1
    quality_note: str = ""

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec

    def to_frames(self, fps: float) -> tuple[int, int]:
        """초 단위 구간을 프레임 인덱스 [start_frame, end_frame) 로 변환."""
        start_frame = int(round(self.start_sec * fps))
        end_frame   = int(round(self.end_sec   * fps))
        return start_frame, end_frame

    def shrunk(self, buffer_sec: float) -> "Segment | None":
        """
        구간 양쪽 끝에서 buffer_sec 만큼 잘라낸 새 Segment 반환.
        잘라낸 후 길이가 0 이하면 None.

        전환 구간 노이즈를 차단하기 위해 사용 (default 1초).
        """
        new_start = self.start_sec + buffer_sec
        new_end   = self.end_sec   - buffer_sec
        if new_end <= new_start:
            return None
        return Segment(
            video_id=self.video_id,
            start_sec=new_start,
            end_sec=new_end,
            label=self.label,
            label_index=self.label_index,
            quality_note=self.quality_note,
        )


# ──────────────────────────────────────────────────────────────
# 라벨 ↔ 인덱스 매핑
# ──────────────────────────────────────────────────────────────

class LabelMap:
    """
    클래스 문자열 ↔ 정수 인덱스 양방향 매핑.

    classes.txt 한 줄에 한 클래스씩 적힌 파일로 저장/로드 가능.
    학습/추론에서 동일한 매핑을 보장하기 위해 파일로 고정해두는 것을 권장.
    """

    def __init__(self, classes: list[str] | None = None):
        self._name_to_idx: dict[str, int] = {}
        self._idx_to_name: list[str] = []
        if classes:
            for name in classes:
                self.add(name)

    # -- 빌드 ----------------------------------------------------

    def add(self, name: str) -> int:
        """클래스 이름을 추가하고 인덱스를 반환. 이미 있으면 기존 인덱스."""
        if name not in self._name_to_idx:
            self._name_to_idx[name] = len(self._idx_to_name)
            self._idx_to_name.append(name)
        return self._name_to_idx[name]

    @classmethod
    def from_segments(cls, segments: Iterable[Segment]) -> "LabelMap":
        """어노테이션에 등장하는 모든 라벨로 매핑 생성 (알파벳 정렬)."""
        unique = sorted({s.label for s in segments})
        return cls(unique)

    # -- 조회 ----------------------------------------------------

    def to_index(self, name: str) -> int:
        if name not in self._name_to_idx:
            raise KeyError(
                f"라벨 '{name}' 이(가) LabelMap에 없습니다. "
                f"현재 등록된 라벨: {self._idx_to_name}"
            )
        return self._name_to_idx[name]

    def to_name(self, idx: int) -> str:
        if not 0 <= idx < len(self._idx_to_name):
            raise IndexError(f"라벨 인덱스 {idx} 범위 초과")
        return self._idx_to_name[idx]

    @property
    def num_classes(self) -> int:
        return len(self._idx_to_name)

    @property
    def classes(self) -> list[str]:
        return list(self._idx_to_name)

    # -- I/O ----------------------------------------------------

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for name in self._idx_to_name:
                f.write(name + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "LabelMap":
        with open(path, encoding="utf-8") as f:
            classes = [clean for line in f if (clean := line.split('#',1)[0].strip())]
        return cls(classes)

    def __len__(self) -> int:
        return len(self._idx_to_name)

    def __repr__(self) -> str:
        return f"LabelMap(num_classes={len(self)}, classes={self._idx_to_name})"


# ──────────────────────────────────────────────────────────────
# AnnotationManager
# ──────────────────────────────────────────────────────────────

class AnnotationManager:
    """
    영상 구간 어노테이션의 로드 / 검증 / 정제 / 저장을 담당.

    일반적인 사용 흐름
    ------------------
    >>> ann = AnnotationManager.from_csv("annotations.csv")
    >>> ann.validate()                     # 잘못된 구간 검출
    >>> ann.apply_boundary_buffer(1.0)     # 전환 노이즈 차단
    >>> ann.drop_short(min_sec=2.0)        # 너무 짧은 구간 제외
    >>> ann.build_label_map()              # 라벨 → 인덱스 부여
    >>> segments = ann.segments            # extractor / filter 로 전달

    Parameters
    ----------
    segments : 미리 만들어진 Segment 리스트
    label_map : 미리 만들어진 LabelMap (없으면 build_label_map() 호출 필요)
    """

    REQUIRED_COLUMNS = ("video_id", "start_sec", "end_sec", "label")
    OPTIONAL_COLUMNS = ("quality_note",)

    def __init__(
        self,
        segments: list[Segment] | None = None,
        label_map: LabelMap | None = None,
    ):
        self.segments: list[Segment] = list(segments) if segments else []
        self.label_map: LabelMap | None = label_map

    # ──────────────────────────────────────────────────────────
    # 로드
    # ──────────────────────────────────────────────────────────

    @classmethod
    def from_csv(cls, path: str | Path) -> "AnnotationManager":
        """
        CSV 파일에서 어노테이션을 읽어 들임.

        필수 컬럼: video_id, start_sec, end_sec, label
        선택 컬럼: quality_note

        헤더는 첫 줄에 있어야 함. start_sec, end_sec 은 float 로 파싱.
        """
        path = Path(path)
        segments: list[Segment] = []

        with open(path, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                raise ValueError(f"{path}: CSV 헤더가 없습니다.")

            missing = [c for c in cls.REQUIRED_COLUMNS if c not in reader.fieldnames]
            if missing:
                raise ValueError(
                    f"{path}: 필수 컬럼 누락 {missing}. "
                    f"필요한 컬럼: {cls.REQUIRED_COLUMNS}"
                )

            for row_idx, row in enumerate(reader, start=2):  # 2 = 헤더 다음 줄
                try:
                    seg = Segment(
                        video_id=row["video_id"].strip(),
                        start_sec=float(row["start_sec"]),
                        end_sec=float(row["end_sec"]),
                        label=row["label"].strip(),
                        quality_note=(row.get("quality_note") or "").strip(),
                    )
                except (ValueError, KeyError) as e:
                    raise ValueError(
                        f"{path}:{row_idx} 행 파싱 실패 — {e}.  내용: {row}"
                    ) from e
                segments.append(seg)

        logger.info("CSV 로드 완료: %s 에서 %d 개 구간", path, len(segments))
        return cls(segments=segments)

    @classmethod
    def from_json(cls, path: str | Path) -> "AnnotationManager":
        """
        JSON 파일에서 어노테이션을 읽어 들임.

        포맷:
        [
          {"video_id": "...", "start_sec": 0.0, "end_sec": 45.0,
           "label": "squat_correct", "quality_note": ""},
          ...
        ]
        """
        path = Path(path)
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raise ValueError(f"{path}: JSON 최상위는 리스트여야 합니다.")

        segments = [
            Segment(
                video_id=str(item["video_id"]),
                start_sec=float(item["start_sec"]),
                end_sec=float(item["end_sec"]),
                label=str(item["label"]),
                quality_note=str(item.get("quality_note", "")),
            )
            for item in raw
        ]
        logger.info("JSON 로드 완료: %s 에서 %d 개 구간", path, len(segments))
        return cls(segments=segments)

    # ──────────────────────────────────────────────────────────
    # 저장
    # ──────────────────────────────────────────────────────────

    def to_csv(self, path: str | Path) -> None:
        """현재 segments 를 CSV 로 저장."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = list(self.REQUIRED_COLUMNS) + list(self.OPTIONAL_COLUMNS)

        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for seg in self.segments:
                writer.writerow({
                    "video_id":     seg.video_id,
                    "start_sec":    seg.start_sec,
                    "end_sec":      seg.end_sec,
                    "label":        seg.label,
                    "quality_note": seg.quality_note,
                })
        logger.info("CSV 저장 완료: %s (%d 구간)", path, len(self.segments))

    def to_json(self, path: str | Path) -> None:
        """현재 segments 를 JSON 으로 저장 (label_index 포함)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                [asdict(s) for s in self.segments],
                f, ensure_ascii=False, indent=2,
            )
        logger.info("JSON 저장 완료: %s (%d 구간)", path, len(self.segments))

    # ──────────────────────────────────────────────────────────
    # 검증
    # ──────────────────────────────────────────────────────────

    def validate(self, *, strict: bool = False) -> list[str]:
        """
        어노테이션의 정합성을 검사하고 경고 메시지 리스트를 반환.

        검사 항목
          - start_sec, end_sec 음수
          - start_sec >= end_sec  (길이 0 이하 구간)
          - 빈 video_id 또는 빈 label
          - 같은 video_id 내 구간 오버랩

        Parameters
        ----------
        strict : True 이면 첫 경고에서 ValueError 를 발생시킴.
        """
        warnings: list[str] = []

        # 단일 구간 단위 검사 -------------------------------------
        for i, seg in enumerate(self.segments):
            if not seg.video_id:
                warnings.append(f"[{i}] video_id 가 비어 있음")
            if not seg.label:
                warnings.append(f"[{i}] label 이 비어 있음")
            if seg.start_sec < 0 or seg.end_sec < 0:
                warnings.append(
                    f"[{i}] 음수 timestamp: {seg.start_sec}~{seg.end_sec} "
                    f"({seg.video_id})"
                )
            if seg.start_sec >= seg.end_sec:
                warnings.append(
                    f"[{i}] start >= end: {seg.start_sec}~{seg.end_sec} "
                    f"({seg.video_id}, {seg.label})"
                )

        # 같은 video 내 오버랩 검사 -------------------------------
        by_video: dict[str, list[Segment]] = defaultdict(list)
        for seg in self.segments:
            by_video[seg.video_id].append(seg)

        for vid, segs in by_video.items():
            segs_sorted = sorted(segs, key=lambda s: s.start_sec)
            for a, b in zip(segs_sorted, segs_sorted[1:]):
                if b.start_sec < a.end_sec:
                    warnings.append(
                        f"오버랩: {vid}  "
                        f"[{a.start_sec}~{a.end_sec} {a.label}]  vs  "
                        f"[{b.start_sec}~{b.end_sec} {b.label}]"
                    )

        if warnings:
            msg = (
                f"어노테이션 검증 경고 {len(warnings)}건:\n  - "
                + "\n  - ".join(warnings)
            )
            if strict:
                raise ValueError(msg)
            logger.warning(msg)
        else:
            logger.info("어노테이션 검증 통과: 경고 없음")

        return warnings

    # ──────────────────────────────────────────────────────────
    # 정제
    # ──────────────────────────────────────────────────────────

    def apply_boundary_buffer(self, buffer_sec: float) -> None:
        """
        모든 구간의 양쪽 끝에서 buffer_sec 만큼 잘라냄.

        자세 전환 구간(예: 스쿼트 끝 → 데드리프트 시작)에서는 두 동작이
        섞인 프레임이 발생하므로, 양쪽 끝을 잘라 노이즈를 차단함.

        잘라낸 후 길이가 0 이하가 되는 구간은 자동 제외.
        """
        if buffer_sec <= 0:
            return

        before = len(self.segments)
        new_segments: list[Segment] = []
        for seg in self.segments:
            shrunk = seg.shrunk(buffer_sec)
            if shrunk is not None:
                new_segments.append(shrunk)
        self.segments = new_segments

        dropped = before - len(self.segments)
        logger.info(
            "경계 버퍼 %.2fs 적용: %d → %d (%d 구간 제외됨)",
            buffer_sec, before, len(self.segments), dropped,
        )

    def drop_short(self, min_sec: float) -> None:
        """
        길이가 min_sec 미만인 구간 제외.

        보통 window_size/fps (= 슬라이딩 윈도우 한 개를 만들 수 있는 최소 시간)
        으로 설정.  예: T=60, fps=30 → min_sec=2.0
        """
        before = len(self.segments)
        self.segments = [s for s in self.segments if s.duration_sec >= min_sec]
        dropped = before - len(self.segments)
        logger.info(
            "짧은 구간 (< %.2fs) 제외: %d → %d (%d 구간 제외됨)",
            min_sec, before, len(self.segments), dropped,
        )

    def filter_by_label(self, allowed_labels: Iterable[str]) -> None:
        """allowed_labels 에 포함된 라벨만 남김."""
        allowed = set(allowed_labels)
        before = len(self.segments)
        self.segments = [s for s in self.segments if s.label in allowed]
        logger.info(
            "라벨 필터 적용: %d → %d (허용 라벨 %d개)",
            before, len(self.segments), len(allowed),
        )

    def filter_by_video(self, allowed_video_ids: Iterable[str]) -> None:
        """allowed_video_ids 에 포함된 영상의 구간만 남김."""
        allowed = set(allowed_video_ids)
        before = len(self.segments)
        self.segments = [s for s in self.segments if s.video_id in allowed]
        logger.info(
            "영상 필터 적용: %d → %d",
            before, len(self.segments),
        )

    # ──────────────────────────────────────────────────────────
    # 라벨 매핑
    # ──────────────────────────────────────────────────────────

    def build_label_map(self, label_map: LabelMap | None = None) -> LabelMap:
        """
        LabelMap 을 구축하고 각 Segment 의 label_index 를 채움.

        Parameters
        ----------
        label_map : 외부에서 만든 LabelMap 을 사용하고 싶을 때 전달.
                    None 이면 현재 segments 에 등장하는 라벨로 자동 생성.

        Returns
        -------
        구축된 (또는 전달된) LabelMap.
        """
        if label_map is None:
            label_map = LabelMap.from_segments(self.segments)
        for seg in self.segments:
            seg.label_index = label_map.to_index(seg.label)
        self.label_map = label_map
        logger.info("LabelMap 구축: %s", label_map)
        return label_map

    # ──────────────────────────────────────────────────────────
    # 통계
    # ──────────────────────────────────────────────────────────

    def stats(self) -> dict:
        """라벨별 구간 수 / 총 길이 / 영상 수 등의 요약 통계."""
        per_label_count:   dict[str, int]   = defaultdict(int)
        per_label_seconds: dict[str, float] = defaultdict(float)
        videos: set[str] = set()
        total_sec = 0.0

        for seg in self.segments:
            per_label_count[seg.label]   += 1
            per_label_seconds[seg.label] += seg.duration_sec
            videos.add(seg.video_id)
            total_sec += seg.duration_sec

        return {
            "num_segments":      len(self.segments),
            "num_videos":        len(videos),
            "total_seconds":     round(total_sec, 2),
            "per_label_count":   dict(per_label_count),
            "per_label_seconds": {k: round(v, 2) for k, v in per_label_seconds.items()},
        }

    # ──────────────────────────────────────────────────────────
    # 편의
    # ──────────────────────────────────────────────────────────

    def segments_by_video(self) -> dict[str, list[Segment]]:
        """video_id 별로 그룹핑한 dict 반환 (extractor 가 영상 단위로 처리할 때 유용)."""
        grouped: dict[str, list[Segment]] = defaultdict(list)
        for seg in self.segments:
            grouped[seg.video_id].append(seg)
        # 각 그룹 내에서 시간순 정렬
        for vid in grouped:
            grouped[vid].sort(key=lambda s: s.start_sec)
        return dict(grouped)

    def __len__(self) -> int:
        return len(self.segments)

    def __iter__(self):
        return iter(self.segments)

    def __repr__(self) -> str:
        n_videos = len({s.video_id for s in self.segments})
        return (
            f"AnnotationManager(segments={len(self.segments)}, "
            f"videos={n_videos}, "
            f"label_map={'set' if self.label_map else 'unset'})"
        )


# ──────────────────────────────────────────────────────────────
# CLI / smoke test
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    # 더미 어노테이션으로 전체 파이프라인 동작 확인
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    dummy_segments = [
        Segment("squat_session_01",   0.0,  45.0, "squat_correct"),
        Segment("squat_session_01",  45.0,  70.0, "squat_knee_cave"),
        Segment("squat_session_01",  70.0, 120.0, "squat_correct"),
        Segment("youtube_clip_03",   15.0,  90.0, "deadlift_correct", quality_note="자막 있음"),
        Segment("youtube_clip_03",   90.0,  91.5, "deadlift_correct"),  # 너무 짧음
        Segment("bad_video",         10.0,   5.0, "squat_correct"),     # start >= end
    ]

    ann = AnnotationManager(segments=dummy_segments)

    # 1) 검증
    print("\n[1] 검증")
    ann.validate()

    # 2) 잘못된 구간 제거 (start>=end 는 길이 0 이하라 drop_short 로도 제거됨)
    print("\n[2] 짧은 구간 제외 (min 2초)")
    ann.drop_short(min_sec=2.0)

    # 3) 경계 버퍼 적용
    print("\n[3] 경계 버퍼 1초 적용")
    ann.apply_boundary_buffer(buffer_sec=1.0)

    # 4) 라벨 매핑
    print("\n[4] LabelMap 구축")
    label_map = ann.build_label_map()
    print("classes:", label_map.classes)

    # 5) 통계
    print("\n[5] 통계")
    for k, v in ann.stats().items():
        print(f"  {k}: {v}")

    # 6) 영상별 그룹
    print("\n[6] 영상별 그룹")
    for vid, segs in ann.segments_by_video().items():
        print(f"  {vid}:")
        for s in segs:
            print(f"    [{s.start_sec:>6.2f} ~ {s.end_sec:>6.2f}]  "
                  f"{s.label}  (idx={s.label_index})")
