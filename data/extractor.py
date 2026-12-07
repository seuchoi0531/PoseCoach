"""
data/extractor.py
=================
영상 파일 → MediaPipe Pose 33-landmark 시퀀스 추출 모듈.

Dual-Stream Ghost-ST-GCN 파이프라인의 첫 번째 단계.

  영상 파일
      → extractor.py      ◀── (프레임 → 랜드마크)  ← 여기
      → annotator.py      (구간 타임스탬프 적용)
      → filter.py         (품질 낮은 구간 제외)
      → preprocessor.py   (정규화 + bone + 윈도우)
      → dataset.py        (Dataset / DataLoader)

이 모듈은 다음을 담당합니다.
  1. 영상 메타데이터 조회 (fps, frame count, resolution)
  2. MediaPipe Pose 로 프레임별 33개 랜드마크 + visibility 추출
  3. 두 가지 모드:
     - 전체 영상 추출  (extract_video)
     - 구간(Segment) 단위 추출  (extract_segment / extract_segments)
  4. 검출 실패 프레임 처리 (좌표 0, visibility 0 으로 마크)
  5. 디스크 캐싱 (.npz)  — 재실행 시 빠른 로드, 무거운 MediaPipe 호출 회피
  6. 출력 포맷: (N_frames, 33, 4)  float32  ← (x, y, z, visibility)
     이 형식은 preprocessor 의 extract_joints() / extract_joints_array() 가
     그대로 받아 처리할 수 있도록 정렬한 결과입니다.

출력 배열 차원 약속
-------------------
landmark_array  : (T, 33, 4)
   axis 0  T   = 프레임 수
   axis 1  33  = MediaPipe Pose landmark 수
   axis 2  4   = (x, y, z, visibility)   모두 [0, 1] 정규화 좌표

추후 preprocessor 가 이 배열에서 [:, :, :3] 으로 joints, [:, :, 3] 으로
visibility 를 분리하면 됩니다.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import cv2
import numpy as np

# MediaPipe 는 import 가 무겁기 때문에 모듈 전역에서 한 번만 로드.
#
# 버전별 호환성 주의:
#   - mediapipe <= 0.10.21  →  `mp.solutions.pose.Pose`  (legacy Solutions API)
#   - mediapipe >= 0.10.22  →  solutions 가 lazy / 일부 제거됨
#   - mediapipe >= 0.11     →  Tasks API (PoseLandmarker) 권장
#
# 본 모듈은 inference/realtime.py 와 동일하게 legacy Solutions API 를
# 사용하므로, 환경에 `mp.solutions.pose` 가 보이지 않으면 안내 메시지를
# 출력합니다.  requirements 에서 mediapipe==0.10.* 안정 버전을 권장.
try:
    import mediapipe as mp
    # 일부 wheel 에서 solutions 가 lazy 라 명시적으로 끌어옵니다.
    try:
        from mediapipe import solutions as _mp_solutions  # noqa: F401
        _MP_POSE_CLS = _mp_solutions.pose.Pose
    except Exception:
        _MP_POSE_CLS = mp.solutions.pose.Pose  # type: ignore[attr-defined]
    _MP_AVAILABLE = True
    _MP_IMPORT_ERR: str | None = None
except Exception as _e:  # pragma: no cover
    mp = None
    _MP_POSE_CLS = None
    _MP_AVAILABLE = False
    _MP_IMPORT_ERR = (
        f"{type(_e).__name__}: {_e}.  "
        "mediapipe>=0.11 은 Solutions API 를 제거했습니다. "
        "`pip install \"mediapipe<0.11\"` 또는 `mediapipe==0.10.21` 권장."
    )

from data.annotator import Segment

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 상수
# ──────────────────────────────────────────────────────────────

NUM_LANDMARKS = 33       # MediaPipe Pose 표준 landmark 수
FEATURE_DIM   = 4        # x, y, z, visibility


# ──────────────────────────────────────────────────────────────
# 영상 메타데이터
# ──────────────────────────────────────────────────────────────

@dataclass
class VideoMeta:
    """OpenCV 가 읽어들인 영상의 기본 정보."""
    path: Path
    fps: float
    num_frames: int
    width: int
    height: int

    @property
    def duration_sec(self) -> float:
        return self.num_frames / self.fps if self.fps > 0 else 0.0


def probe_video(path: str | Path) -> VideoMeta:
    """
    OpenCV 로 영상을 열어 메타데이터만 조회 (프레임을 디코딩하지 않음).
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"영상 파일을 찾을 수 없음: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"OpenCV 가 영상을 열 수 없음: {path}")

    fps        = float(cap.get(cv2.CAP_PROP_FPS))
    num_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if fps <= 0:
        logger.warning("%s: fps 가 0 이하입니다. (%.2f) — 30 으로 가정", path, fps)
        fps = 30.0
    if num_frames <= 0:
        logger.warning(
            "%s: 프레임 수가 0 이하입니다. (%d) — 컨테이너 메타데이터 손상 가능",
            path, num_frames,
        )

    return VideoMeta(
        path=path, fps=fps, num_frames=num_frames,
        width=width, height=height,
    )


# ──────────────────────────────────────────────────────────────
# LandmarkExtractor
# ──────────────────────────────────────────────────────────────

class LandmarkExtractor:
    """
    영상 파일에서 MediaPipe Pose 33-landmark 시퀀스를 추출.

    MediaPipe Pose 는 GPU 가속이 없는 한 동영상 추출에서 가장 무거운 단계
    입니다. 그래서 추출 결과를 .npz 로 저장해두고 재학습/디버깅 시 재사용
    하는 것을 강하게 권장합니다 (cache_dir 인자).

    Parameters
    ----------
    model_complexity : 0(lite) / 1(full) / 2(heavy)
        기본 1 — 모바일 친화적인 standard 모델.
        프로젝트의 inference/realtime.py 와 동일하게 1 로 맞춰서
        train/inference 도메인 갭을 최소화합니다.
    min_detection_confidence, min_tracking_confidence : MediaPipe 임계값
        실시간 추론 코드와 동일하게 0.5 로 기본 설정.
    static_image_mode : 영상 추출 시 False 권장 (프레임 간 트래킹 활용).
    cache_dir : 추출 결과를 .npz 로 저장할 디렉토리. None 이면 캐시 안 함.

    사용 예시
    --------
    >>> extractor = LandmarkExtractor(cache_dir="cache/landmarks")
    >>> arr, meta = extractor.extract_video("videos/squat_01.mp4")
    >>> arr.shape   # (T, 33, 4)
    (3420, 33, 4)
    >>> # 또는 annotator 의 Segment 와 함께
    >>> seg = Segment("squat_01", 0.0, 5.0, "squat_correct")
    >>> arr, meta = extractor.extract_segment("videos/squat_01.mp4", seg)
    """

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        static_image_mode: bool = False,
        cache_dir: str | Path | None = None,
    ):
        if not _MP_AVAILABLE:
            raise ImportError(
                "mediapipe Solutions API 를 사용할 수 없습니다.\n"
                f"원인: {_MP_IMPORT_ERR}"
            )

        self.model_complexity = model_complexity
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence  = min_tracking_confidence
        self.static_image_mode = static_image_mode

        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir is not None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        # MediaPipe Pose 추정기 — context manager 패턴이 권장되지만
        # 동영상 여러 개를 순차 처리할 때는 인스턴스로 들고 다니는 게 효율적.
        self._pose = _MP_POSE_CLS(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    # ──────────────────────────────────────────────────────────
    # context manager / 명시적 close
    # ──────────────────────────────────────────────────────────

    def close(self) -> None:
        """MediaPipe 리소스 해제."""
        if self._pose is not None:
            self._pose.close()
            self._pose = None

    def __enter__(self) -> "LandmarkExtractor":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def __del__(self):
        # MediaPipe 가 close 되지 않은 채 GC 되면 일부 환경에서 경고가 남음.
        try:
            self.close()
        except Exception:
            pass

    # ──────────────────────────────────────────────────────────
    # 단일 프레임 → 33×4 배열
    # ──────────────────────────────────────────────────────────

    def _process_frame(self, frame_bgr: np.ndarray) -> np.ndarray:
        """
        BGR 프레임 한 장을 MediaPipe 로 처리하여 (33, 4) 배열 반환.
        검출 실패 시 zeros((33, 4)) — visibility 도 0 이므로 후속 visibility
        마스킹에서 자동으로 걸러집니다.
        """
        # MediaPipe 는 RGB 입력을 기대.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        # writeable=False 로 두면 내부 복사가 줄어 약간 빨라짐.
        frame_rgb.flags.writeable = False
        results = self._pose.process(frame_rgb)

        if results.pose_landmarks is None:
            return np.zeros((NUM_LANDMARKS, FEATURE_DIM), dtype=np.float32)

        out = np.empty((NUM_LANDMARKS, FEATURE_DIM), dtype=np.float32)
        for i, lm in enumerate(results.pose_landmarks.landmark):
            out[i, 0] = lm.x
            out[i, 1] = lm.y
            out[i, 2] = lm.z
            out[i, 3] = lm.visibility
        return out

    # ──────────────────────────────────────────────────────────
    # 전체 영상 추출
    # ──────────────────────────────────────────────────────────

    def extract_video(
        self,
        video_path: str | Path,
        *,
        video_id: str | None = None,
        use_cache: bool = True,
        progress_every: int = 0,
    ) -> tuple[np.ndarray, VideoMeta]:
        """
        영상 전체에서 프레임별 33 랜드마크를 추출.

        Parameters
        ----------
        video_path : 영상 파일 경로
        video_id   : 캐시 파일명에 사용할 식별자. None 이면 파일명(stem) 사용.
        use_cache  : True 이고 cache_dir 가 설정되어 있으면 캐시 우선 로드.
        progress_every : N > 0 이면 N 프레임마다 로그 출력. 0 이면 조용.

        Returns
        -------
        landmarks : (T, 33, 4) float32
        meta      : VideoMeta
        """
        video_path = Path(video_path)
        vid = video_id or video_path.stem

        # -- 캐시 히트 ---------------------------------------------
        cache_path = self._cache_path(vid)
        if use_cache and cache_path is not None and cache_path.is_file():
            try:
                cached = np.load(cache_path, allow_pickle=False)
                arr = cached["landmarks"].astype(np.float32, copy=False)
                meta = VideoMeta(
                    path=video_path,
                    fps=float(cached["fps"]),
                    num_frames=int(cached["num_frames"]),
                    width=int(cached["width"]),
                    height=int(cached["height"]),
                )
                logger.info(
                    "캐시 사용: %s  (T=%d, fps=%.2f)",
                    cache_path, arr.shape[0], meta.fps,
                )
                return arr, meta
            except Exception as e:
                logger.warning(
                    "캐시 로드 실패 (%s) — 새로 추출합니다.  err=%s",
                    cache_path, e,
                )

        # -- 실제 추출 ---------------------------------------------
        meta = probe_video(video_path)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise IOError(f"영상 열기 실패: {video_path}")

        try:
            arr = self._extract_loop(
                cap,
                expected_frames=meta.num_frames if meta.num_frames > 0 else None,
                progress_every=progress_every,
                tag=vid,
            )
        finally:
            cap.release()

        # 실제 디코딩된 프레임 수가 컨테이너 메타와 다를 수 있으므로 보정.
        meta.num_frames = int(arr.shape[0])

        # -- 캐시 저장 ---------------------------------------------
        if cache_path is not None:
            self._save_cache(cache_path, arr, meta)

        return arr, meta

    # ──────────────────────────────────────────────────────────
    # 구간(Segment) 단위 추출
    # ──────────────────────────────────────────────────────────

    def extract_segment(
        self,
        video_path: str | Path,
        segment: Segment,
        *,
        use_cache: bool = True,
    ) -> tuple[np.ndarray, VideoMeta]:
        """
        하나의 Segment 에 해당하는 프레임만 추출.

        구현은 단순화를 위해 "전체 영상을 한 번 추출(또는 캐시 로드)한 뒤
        구간 슬라이스" 방식입니다.  같은 영상에 여러 구간이 있을 때는
        extract_segments() 를 쓰면 영상을 한 번만 처리합니다.
        """
        arr, meta = self.extract_video(
            video_path,
            video_id=segment.video_id,
            use_cache=use_cache,
        )
        s, e = segment.to_frames(meta.fps)
        s = max(0, s)
        e = min(arr.shape[0], e)
        if e <= s:
            logger.warning(
                "구간이 비어 있음: %s [%d, %d) (영상 T=%d)",
                segment.video_id, s, e, arr.shape[0],
            )
            return arr[s:s], meta  # 빈 배열
        return arr[s:e].copy(), meta

    def extract_segments(
        self,
        video_path: str | Path,
        segments: Iterable[Segment],
        *,
        use_cache: bool = True,
    ) -> Iterator[tuple[Segment, np.ndarray, VideoMeta]]:
        """
        같은 영상의 여러 구간을 효율적으로 추출.
        영상은 한 번만 처리/로드한 뒤 각 구간을 슬라이스해서 yield.

        Yields
        ------
        (segment, landmark_array, meta) — landmark_array: (T_seg, 33, 4)
        """
        segments = list(segments)
        if not segments:
            return

        # 모든 segment 가 같은 video_id 인지 확인
        vids = {s.video_id for s in segments}
        if len(vids) > 1:
            raise ValueError(
                f"extract_segments 는 단일 영상에 대한 segment 만 받습니다. "
                f"여러 영상이 섞여 있음: {vids}.  "
                f"AnnotationManager.segments_by_video() 로 먼저 그룹핑하세요."
            )
        vid = next(iter(vids))

        arr, meta = self.extract_video(
            video_path, video_id=vid, use_cache=use_cache,
        )
        total_frames = arr.shape[0]

        for seg in segments:
            s, e = seg.to_frames(meta.fps)
            s = max(0, s)
            e = min(total_frames, e)
            if e <= s:
                logger.warning(
                    "구간이 비어 있음: %s [%d, %d) (영상 T=%d) — 건너뜀",
                    seg.video_id, s, e, total_frames,
                )
                continue
            yield seg, arr[s:e].copy(), meta

    # ──────────────────────────────────────────────────────────
    # 다수 영상 / annotation 배치 처리
    # ──────────────────────────────────────────────────────────

    def extract_from_annotations(
        self,
        segments_by_video: dict[str, list[Segment]],
        video_resolver,
        *,
        use_cache: bool = True,
    ) -> Iterator[tuple[Segment, np.ndarray, VideoMeta]]:
        """
        AnnotationManager.segments_by_video() 결과를 받아 영상별로 한 번씩만
        MediaPipe 를 돌리며 모든 구간을 yield 합니다.

        Parameters
        ----------
        segments_by_video : {video_id: [Segment, ...]}  — annotator 의 출력
        video_resolver : video_id (str) → 영상 파일 경로 를 반환하는 callable.
            예: lambda vid: Path("videos") / f"{vid}.mp4"

        Yields
        ------
        (segment, landmark_array, meta)
        """
        for vid, segs in segments_by_video.items():
            try:
                video_path = video_resolver(vid)
            except Exception as e:
                logger.error("video_resolver(%s) 실패 — 건너뜀.  err=%s", vid, e)
                continue

            if not Path(video_path).is_file():
                logger.warning("영상 파일 없음: %s  — 건너뜀", video_path)
                continue

            try:
                yield from self.extract_segments(
                    video_path, segs, use_cache=use_cache,
                )
            except Exception as e:
                logger.error("%s 처리 실패 — 건너뜀.  err=%s", vid, e)
                continue

    # ──────────────────────────────────────────────────────────
    # 내부 헬퍼
    # ──────────────────────────────────────────────────────────

    def _extract_loop(
        self,
        cap: cv2.VideoCapture,
        expected_frames: int | None,
        progress_every: int,
        tag: str,
    ) -> np.ndarray:
        """OpenCV capture 객체를 끝까지 읽어 (T, 33, 4) 배열을 만듦."""
        frames: list[np.ndarray] = []
        missed = 0
        t0 = time.perf_counter()

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            lm = self._process_frame(frame)
            # visibility 가 전부 0 이면 검출 실패로 카운트.
            if not np.any(lm[:, 3] > 0):
                missed += 1
            frames.append(lm)

            if progress_every > 0 and (len(frames) % progress_every == 0):
                elapsed = time.perf_counter() - t0
                fps_proc = len(frames) / max(elapsed, 1e-6)
                eta = ""
                if expected_frames:
                    remaining = expected_frames - len(frames)
                    if remaining > 0 and fps_proc > 0:
                        eta = f"  ETA {remaining / fps_proc:5.1f}s"
                logger.info(
                    "  [%s] 처리 %d 프레임  (%.1f fps)%s",
                    tag, len(frames), fps_proc, eta,
                )

        if not frames:
            logger.warning("[%s] 디코딩된 프레임이 없습니다.", tag)
            return np.zeros((0, NUM_LANDMARKS, FEATURE_DIM), dtype=np.float32)

        arr = np.stack(frames, axis=0)  # (T, 33, 4)
        total = arr.shape[0]
        miss_pct = 100.0 * missed / total
        elapsed = time.perf_counter() - t0
        logger.info(
            "[%s] 추출 완료: T=%d, 검출 실패 %d (%.1f%%), 소요 %.1fs (%.1f fps)",
            tag, total, missed, miss_pct, elapsed, total / max(elapsed, 1e-6),
        )
        if miss_pct > 20.0:
            logger.warning(
                "[%s] 검출 실패율이 20%% 를 넘습니다 (%.1f%%) — "
                "filter.py 에서 추가 검증을 권장합니다.", tag, miss_pct,
            )
        return arr

    def _cache_path(self, video_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        # 파일명 안전화: 슬래시 등 제거
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in video_id)
        return self.cache_dir / f"{safe}.npz"

    def _save_cache(
        self,
        cache_path: Path,
        landmarks: np.ndarray,
        meta: VideoMeta,
    ) -> None:
        try:
            np.savez_compressed(
                cache_path,
                landmarks=landmarks.astype(np.float32, copy=False),
                fps=np.float32(meta.fps),
                num_frames=np.int32(meta.num_frames),
                width=np.int32(meta.width),
                height=np.int32(meta.height),
            )
            logger.info(
                "캐시 저장: %s  (%.1f MB)",
                cache_path, cache_path.stat().st_size / 1024 / 1024,
            )
        except Exception as e:
            logger.warning("캐시 저장 실패 (%s): %s", cache_path, e)


# ──────────────────────────────────────────────────────────────
# 캐시 로드 유틸리티 (extractor 없이도 사용 가능)
# ──────────────────────────────────────────────────────────────

def load_cached_landmarks(
    cache_path: str | Path,
) -> tuple[np.ndarray, VideoMeta]:
    """저장된 .npz 캐시를 직접 로드 (MediaPipe 불필요)."""
    cache_path = Path(cache_path)
    data = np.load(cache_path, allow_pickle=False)
    arr = data["landmarks"].astype(np.float32, copy=False)
    meta = VideoMeta(
        path=cache_path,
        fps=float(data["fps"]),
        num_frames=int(data["num_frames"]),
        width=int(data["width"]),
        height=int(data["height"]),
    )
    return arr, meta


# ──────────────────────────────────────────────────────────────
# CLI / smoke test
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="단일 영상에서 MediaPipe 33 랜드마크를 추출하여 .npz 로 저장",
    )
    parser.add_argument("video", type=str, help="영상 파일 경로")
    parser.add_argument(
        "--cache_dir", type=str, default="cache/landmarks",
        help="캐시 디렉토리 (default: cache/landmarks)",
    )
    parser.add_argument(
        "--model_complexity", type=int, default=1, choices=[0, 1, 2],
        help="0=lite, 1=full, 2=heavy",
    )
    parser.add_argument(
        "--no_cache", action="store_true",
        help="캐시를 사용하지 않고 강제로 재추출",
    )
    parser.add_argument(
        "--progress_every", type=int, default=100,
        help="N 프레임마다 진행 로그 출력 (0=조용)",
    )
    args = parser.parse_args()

    with LandmarkExtractor(
        model_complexity=args.model_complexity,
        cache_dir=args.cache_dir,
    ) as ex:
        arr, meta = ex.extract_video(
            args.video,
            use_cache=not args.no_cache,
            progress_every=args.progress_every,
        )
        print(f"\n결과: landmarks shape = {arr.shape}")
        print(f"      fps={meta.fps:.2f}, duration={meta.duration_sec:.1f}s, "
              f"resolution={meta.width}x{meta.height}")

        # 첫 프레임 sanity check
        if arr.shape[0] > 0:
            first = arr[0]
            print(f"      첫 프레임 visibility 평균: {first[:, 3].mean():.3f}")
            print(f"      첫 프레임 좌표 범위 x: [{first[:, 0].min():.3f}, {first[:, 0].max():.3f}]")
            print(f"                       y: [{first[:, 1].min():.3f}, {first[:, 1].max():.3f}]")
