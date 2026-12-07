"""
data/dataset.py
===============
전처리 완료된 윈도우 배열 → PyTorch Dataset / DataLoader 변환 모듈.

Dual-Stream Ghost-ST-GCN 파이프라인의 다섯 번째(마지막) 단계.

  영상 파일
      → extractor.py      (프레임 → 랜드마크)
      → annotator.py      (구간 타임스탬프 적용)
      → filter.py         (품질 낮은 구간 제외)
      → preprocessor.py   (정규화 + bone + 윈도우)
      → dataset.py        ◀── (Dataset / DataLoader)  ← 여기

이 모듈은 다음을 담당합니다.
  1. build_dataset()      preprocess_segments 결과를 .npz 로 저장
  2. PoseDataset          저장된 .npz 를 로드해 torch.utils.data.Dataset 제공
  3. split_dataset()      video_id 기준 누수 없는 train / val / test split
  4. make_dataloaders()   클래스 불균형 대응 WeightedRandomSampler + DataLoader 생성
  5. AugmentPipeline      학습 전용 증강 (flip / noise / time_scale)

── DataLoader 출력 형식 ────────────────────────────────────────────
  배치 = (joint_batch, bone_batch, label_batch)
    joint_batch : (N, 3, T, 33, 1)  float32 tensor
    bone_batch  : (N, 3, T, 35, 1)  float32 tensor
    label_batch : (N,)              int64 tensor

  이 형식이 training/trainer.py 의 train_one_epoch() / evaluate() 에서
  그대로 사용됩니다.

── 데이터 누수 방지 ──────────────────────────────────────────────────
  같은 영상(video_id)의 윈도우가 train 과 val 에 동시에 등장하면
  오버랩 윈도우 간 정보 누수가 생깁니다 (stride < window_size 인 경우).
  split_dataset() 은 **video_id 단위로** 먼저 영상을 나눈 뒤 윈도우를
  할당합니다.

── 클래스 불균형 대응 ────────────────────────────────────────────────
  계획서 목표: 클래스당 최소 500 윈도우.
  현실에서는 클래스별 영상 수가 다르면 윈도우 수 차이가 생깁니다.
  make_dataloaders() 의 use_weighted_sampler=True (기본) 를 쓰면
  클래스당 역빈도로 오버샘플링하여 배치 내 클래스 균형을 맞춥니다.

── 디스크 저장 형식 (.npz) ──────────────────────────────────────────
  build_dataset() 이 저장하는 .npz 의 배열 목록:
    joints       (N_total, 3, T, 33, 1)  float32
    bones        (N_total, 3, T, 35, 1)  float32
    labels       (N_total,)              int64
    video_ids    (N_total,)              str  (split 을 위한 메타데이터)
    label_names  (num_classes,)          str  (인덱스 → 이름 역매핑)
"""

from __future__ import annotations

import json
import logging
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from torch.utils.data import (
    Dataset,
    DataLoader,
    WeightedRandomSampler,
    Subset,
)

from data.preprocessor import (
    NUM_JOINTS,
    NUM_BONES,
    augment_joints,
    to_model_tensor,
)

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────
# 1. 데이터셋 빌드 (preprocess_segments → .npz 저장)
# ──────────────────────────────────────────────────────────────

def build_dataset(
    segment_iter,
    save_path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """
    preprocess_segments() 의 출력을 받아 .npz 파일로 저장.

    전처리(extractor→filter→preprocessor)는 무겁기 때문에 한 번 실행하고
    결과를 디스크에 보관합니다. 재학습 시에는 PoseDataset 으로 .npz 를
    바로 로드하면 됩니다.

    Parameters
    ----------
    segment_iter : preprocess_segments() 의 generator
        (Segment, joint_windows, bone_windows) 를 yield.
        joint_windows : (W, 3, T, 33, 1) float32
        bone_windows  : (W, 3, T, 35, 1) float32

    save_path : 저장할 .npz 경로
    overwrite : True 이면 이미 존재해도 덮어씀

    Returns
    -------
    save_path (Path)

    파일 구조:
        joints       (N, 3, T, 33, 1)  float32
        bones        (N, 3, T, 35, 1)  float32
        labels       (N,)              int64
        video_ids    (N,)              object (str)
        label_names  (C,)              object (str)   ← label_index → 이름
    """
    save_path = Path(save_path)
    if save_path.exists() and not overwrite:
        logger.info("이미 존재하는 데이터셋: %s — 건너뜀 (overwrite=False)", save_path)
        return save_path

    save_path.parent.mkdir(parents=True, exist_ok=True)

    all_joints:    list[np.ndarray] = []
    all_bones:     list[np.ndarray] = []
    all_labels:    list[int]        = []
    all_video_ids: list[str]        = []
    label_name_map: dict[int, str]  = {}

    n_segs = 0
    for seg, jw, bw in segment_iter:
        W = jw.shape[0]
        if W == 0:
            continue

        label_idx = seg.label_index
        if label_idx < 0:
            raise ValueError(
                f"Segment.label_index 가 -1 입니다. "
                f"AnnotationManager.build_label_map() 을 먼저 호출하세요.  "
                f"segment={seg}"
            )
        label_name_map[label_idx] = seg.label

        all_joints.append(jw)
        all_bones.append(bw)
        all_labels.extend([label_idx] * W)
        all_video_ids.extend([seg.video_id] * W)
        n_segs += 1

        logger.debug(
            "  %s [%s] → %d windows", seg.video_id, seg.label, W
        )

    if not all_joints:
        raise RuntimeError(
            "segment_iter 에서 유효한 윈도우가 하나도 없습니다. "
            "filter 또는 preprocessor 설정을 확인하세요."
        )

    joints_arr    = np.concatenate(all_joints, axis=0)         # (N, 3, T, 33, 1)
    bones_arr     = np.concatenate(all_bones,  axis=0)         # (N, 3, T, 35, 1)
    labels_arr    = np.array(all_labels,    dtype=np.int64)    # (N,)
    video_ids_arr = np.array(all_video_ids, dtype=object)      # (N,)

    # label_names: 인덱스 순서를 보장하기 위해 정렬
    max_idx    = max(label_name_map.keys())
    label_names = np.array(
        [label_name_map.get(i, f"class_{i}") for i in range(max_idx + 1)],
        dtype=object,
    )

    np.savez_compressed(
        save_path,
        joints=joints_arr,
        bones=bones_arr,
        labels=labels_arr,
        video_ids=video_ids_arr,
        label_names=label_names,
    )

    size_mb = save_path.stat().st_size / 1024 / 1024
    logger.info(
        "데이터셋 저장 완료: %s  "
        "(segments=%d, windows=%d, classes=%d, %.1f MB)",
        save_path, n_segs, len(labels_arr),
        len(label_name_map), size_mb,
    )
    _log_class_stats(labels_arr, label_names)
    return save_path


def _log_class_stats(
    labels: np.ndarray,
    label_names: np.ndarray,
) -> None:
    """클래스별 윈도우 수 로깅 — 불균형 진단용."""
    counts = Counter(labels.tolist())
    total  = len(labels)
    logger.info("  클래스별 윈도우 수:")
    for idx in sorted(counts):
        name = label_names[idx] if idx < len(label_names) else f"class_{idx}"
        cnt  = counts[idx]
        logger.info("    [%2d] %-30s : %5d (%.1f%%)", idx, name, cnt, 100*cnt/total)


# ──────────────────────────────────────────────────────────────
# 2. PoseDataset
# ──────────────────────────────────────────────────────────────

class AugmentPipeline:
    """
    학습용 증강 파이프라인. dataset.py 외부에서 커스터마이즈 가능.

    dataset.py 는 preprocessor.augment_joints() 를 직접 호출하지 않고
    이 callable 을 통해 주입받습니다 — 증강 설정이 바뀌어도 dataset 코드를
    수정하지 않아도 됩니다.

    Parameters
    ----------
    flip_prob   : 좌우 반전 확률 (기본 0.5)
    noise_std   : 가우시안 노이즈 표준편차 (기본 0.01)
    time_scale_range : 시간축 리샘플링 범위 [min, max] (기본 [0.9, 1.1])
                       None 이면 시간축 증강 비활성화

    호출 시그니처:
        pipeline(joint_arr, bone_arr)
            → (augmented_joint_arr, augmented_bone_arr)
            joint_arr : (3, T, 33, 1) float32
            bone_arr  : (3, T, 35, 1) float32
    """

    def __init__(
        self,
        flip_prob: float = 0.5,
        noise_std: float = 0.01,
        time_scale_range: tuple[float, float] | None = None,
    ):
        self.flip_prob         = flip_prob
        self.noise_std         = noise_std
        self.time_scale_range  = time_scale_range

    def __call__(
        self,
        joint_arr: np.ndarray,
        bone_arr:  np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Parameters
        ----------
        joint_arr : (3, T, 33, 1)
        bone_arr  : (3, T, 35, 1)

        Returns
        -------
        aug_joint : (3, T', 33, 1)
        aug_bone  : (3, T', 35, 1)
        """
        # (3, T, V, 1) → (T, V, 3) 로 변환하여 augment_joints 적용
        # joint_arr: C=3, T, V=33, M=1
        j = joint_arr[:, :, :, 0].transpose(1, 2, 0)   # (T, 33, 3)
        b = bone_arr [:, :, :, 0].transpose(1, 2, 0)   # (T, 35, 3)

        do_flip  = random.random() < self.flip_prob
        t_scale  = (
            random.uniform(*self.time_scale_range)
            if self.time_scale_range else 1.0
        )

        j = augment_joints(j, flip=do_flip, noise_std=self.noise_std,
                           time_scale=t_scale)
        b = augment_joints(b, flip=do_flip, noise_std=self.noise_std,
                           time_scale=t_scale)

        # 다시 (3, T', V, 1) 로
        aug_joint = to_model_tensor(j)   # (3, T', 33, 1)
        aug_bone  = to_model_tensor(b)   # (3, T', 35, 1)
        return aug_joint, aug_bone


class PoseDataset(Dataset):
    """
    저장된 .npz 를 로드해 (joint_tensor, bone_tensor, label) 를 제공.

    __getitem__ 이 반환하는 텐서:
        joint : (3, T, 33, 1)  float32 — M 차원은 DataLoader collate 후 (N,3,T,33,1)
        bone  : (3, T, 35, 1)  float32
        label : scalar         int64

    Parameters
    ----------
    npz_path    : build_dataset() 이 생성한 .npz 파일 경로
    indices     : 사용할 샘플 인덱스 (split 적용 후의 부분 집합). None 이면 전체.
    augment_fn  : callable(joint_arr, bone_arr) → (aug_joint, aug_bone)
                  학습 split 에만 AugmentPipeline 을 전달. val/test 는 None.
    """

    def __init__(
        self,
        npz_path: str | Path,
        indices: Sequence[int] | None = None,
        augment_fn: Callable | None = None,
    ):
        npz_path = Path(npz_path)
        if not npz_path.is_file():
            raise FileNotFoundError(f"데이터셋 파일을 찾을 수 없음: {npz_path}")

        data = np.load(npz_path, allow_pickle=True)

        self._joints     = data["joints"]      # (N, 3, T, 33, 1)
        self._bones      = data["bones"]       # (N, 3, T, 35, 1)
        self._labels     = data["labels"]      # (N,)
        self._video_ids  = data["video_ids"]   # (N,)  object array
        self.label_names = data["label_names"].tolist()  # list[str]

        self._indices   = list(indices) if indices is not None else list(range(len(self._labels)))
        self.augment_fn = augment_fn

        logger.info(
            "PoseDataset 로드: %s — %d / %d 샘플, classes=%d, augment=%s",
            npz_path.name, len(self._indices), len(self._labels),
            len(self.label_names), augment_fn is not None,
        )

    # ── Dataset 필수 인터페이스 ───────────────────────────────

    def __len__(self) -> int:
        return len(self._indices)

    def __getitem__(self, idx: int):
        real_idx = self._indices[idx]
        joint = self._joints[real_idx].copy()   # (3, T, 33, 1) float32
        bone  = self._bones [real_idx].copy()   # (3, T, 35, 1) float32
        label = int(self._labels[real_idx])

        if self.augment_fn is not None:
            joint, bone = self.augment_fn(joint, bone)

        return (
            torch.from_numpy(joint).squeeze(-1),   # (3, T, 33)
            torch.from_numpy(bone).squeeze(-1),    # (3, T, 35)
            torch.tensor(label, dtype=torch.long),
        )


    # ── 메타데이터 접근 ──────────────────────────────────────

    @property
    def labels(self) -> np.ndarray:
        """현재 split 의 정수 라벨 배열 (N,) — Sampler 가중치 계산에 사용."""
        return self._labels[self._indices]

    @property
    def video_ids(self) -> np.ndarray:
        """현재 split 의 video_id 배열 (N,)."""
        return self._video_ids[self._indices]

    @property
    def num_classes(self) -> int:
        return len(self.label_names)

    def class_counts(self) -> dict[int, int]:
        """클래스별 샘플 수."""
        return dict(Counter(self.labels.tolist()))

    def stats(self) -> dict:
        """현재 split 의 요약 통계."""
        counts = self.class_counts()
        total  = len(self)
        return {
            "num_samples":   total,
            "num_classes":   self.num_classes,
            "num_videos":    len(set(self.video_ids.tolist())),
            "class_counts":  counts,
            "class_balance": {
                self.label_names[k]: f"{v}/{total} ({100*v/total:.1f}%)"
                for k, v in sorted(counts.items())
            },
        }


# ──────────────────────────────────────────────────────────────
# 3. 데이터 누수 없는 split (video_id 기준)
# ──────────────────────────────────────────────────────────────

def split_dataset(
    npz_path: str | Path,
    train_ratio: float = 0.70,
    val_ratio:   float = 0.15,
    *,
    seed: int = 42,
    augment_fn: Callable | None = None,
) -> tuple["PoseDataset", "PoseDataset", "PoseDataset"]:
    """
    video_id 기준 stratified split → (train, val, test) PoseDataset.

    왜 video_id 기준인가?
        stride < window_size 이면 같은 구간의 윈도우들이 오버랩됩니다.
        윈도우 단위로 random split 하면 오버랩 윈도우가 train/val 에
        동시에 들어가 테스트 점수가 과장됩니다.
        video_id 단위로 영상을 먼저 나누면 이 누수가 완전히 차단됩니다.

    Stratified:
        각 클래스에서 video_id 를 독립적으로 split 해서
        클래스 분포가 train/val/test 모두 비슷하게 유지됩니다.

    Parameters
    ----------
    npz_path     : build_dataset() 이 생성한 .npz 경로
    train_ratio  : 학습 비율 (기본 0.70)
    val_ratio    : 검증 비율 (기본 0.15)  → test = 1 - train - val
    seed         : 재현성을 위한 random seed
    augment_fn   : train 에만 적용할 증강 callable. None 이면 증강 없음.

    Returns
    -------
    (train_dataset, val_dataset, test_dataset)
    """
    if not (0 < train_ratio < 1 and 0 < val_ratio < 1):
        raise ValueError("train_ratio, val_ratio 는 (0, 1) 이어야 합니다.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError(
            f"train_ratio({train_ratio}) + val_ratio({val_ratio}) < 1.0 이어야 합니다."
        )

    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)
    all_labels    = data["labels"]      # (N,)
    all_video_ids = data["video_ids"]   # (N,)  object

    # ── video_id 별 인덱스 그룹 구성 ──────────────────────────
    # {video_id: [sample_idx, ...]}
    vid_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, vid in enumerate(all_video_ids):
        vid_to_indices[str(vid)].append(i)

    # ── 각 video 의 대표 라벨 결정 (최빈 라벨) ────────────────
    vid_label: dict[str, int] = {}
    for vid, idxs in vid_to_indices.items():
        cnt = Counter(int(all_labels[i]) for i in idxs)
        vid_label[vid] = cnt.most_common(1)[0][0]

    # ── 클래스별로 video_id 목록 수집 ──────────────────────────
    class_to_vids: dict[int, list[str]] = defaultdict(list)
    for vid, lbl in vid_label.items():
        class_to_vids[lbl].append(vid)

    rng = random.Random(seed)

    train_vids: set[str] = set()
    val_vids:   set[str] = set()
    test_vids:  set[str] = set()

    for lbl, vids in class_to_vids.items():
        vids = list(vids)
        rng.shuffle(vids)
        n = len(vids)
        n_train = max(1, int(round(n * train_ratio)))
        n_val   = max(1, int(round(n * val_ratio)))
        # test 는 남은 것, 단 최소 0개 (영상이 적으면 test 가 없을 수 있음)
        n_val   = min(n_val, n - n_train)
        n_val   = max(0, n_val)

        train_vids.update(vids[:n_train])
        val_vids.update  (vids[n_train : n_train + n_val])
        test_vids.update (vids[n_train + n_val :])

    # ── video_id → 샘플 인덱스 변환 ───────────────────────────
    def _collect_indices(vid_set: set[str]) -> list[int]:
        idxs: list[int] = []
        for vid in vid_set:
            idxs.extend(vid_to_indices.get(vid, []))
        idxs.sort()
        return idxs

    train_idx = _collect_indices(train_vids)
    val_idx   = _collect_indices(val_vids)
    test_idx  = _collect_indices(test_vids)

    logger.info(
        "split_dataset: train=%d val=%d test=%d  (total=%d)",
        len(train_idx), len(val_idx), len(test_idx),
        len(train_idx) + len(val_idx) + len(test_idx),
    )
    logger.info(
        "  videos: train=%d val=%d test=%d  (total=%d)",
        len(train_vids), len(val_vids), len(test_vids),
        len(vid_to_indices),
    )

    train_ds = PoseDataset(npz_path, train_idx, augment_fn=augment_fn)
    val_ds   = PoseDataset(npz_path, val_idx,   augment_fn=None)
    test_ds  = PoseDataset(npz_path, test_idx,  augment_fn=None)

    return train_ds, val_ds, test_ds


# ──────────────────────────────────────────────────────────────
# 4. WeightedRandomSampler (클래스 불균형 대응)
# ──────────────────────────────────────────────────────────────

def make_weighted_sampler(dataset: PoseDataset) -> WeightedRandomSampler:
    """
    클래스별 역빈도 가중치로 WeightedRandomSampler 생성.

    클래스가 N_c 개 샘플을 가지면 각 샘플에 1/N_c 의 가중치를 부여합니다.
    배치 내에서 클래스 분포가 균등해져 희귀 클래스가 학습에 충분히 반영됩니다.

    계획서 §3.1: "클래스당 윈도우 수 최소 500개" 목표를 위한 보완책.
    """
    labels  = dataset.labels               # (N,)  int
    counts  = Counter(labels.tolist())
    total   = len(labels)

    # 샘플별 가중치
    weights = np.array(
        [1.0 / counts[int(lbl)] for lbl in labels],
        dtype=np.float64,
    )
    weights = weights / weights.sum() * total   # 합이 N 이 되도록 정규화

    return WeightedRandomSampler(
        weights=torch.from_numpy(weights).float(),
        num_samples=total,
        replacement=True,
    )


# ──────────────────────────────────────────────────────────────
# 5. make_dataloaders — 학습용 DataLoader 한 번에 생성
# ──────────────────────────────────────────────────────────────

def make_dataloaders(
    npz_path: str | Path,
    *,
    batch_size:           int   = 32,
    train_ratio:          float = 0.70,
    val_ratio:            float = 0.15,
    use_weighted_sampler: bool  = True,
    augment_fn:           Callable | None = None,
    num_workers:          int   = 0,
    pin_memory:           bool  = False,
    seed:                 int   = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    .npz 파일 하나로 (train_loader, val_loader, test_loader) 를 생성.

    training/train.py 의 진입점에서 호출하는 유일한 함수입니다.

    Parameters
    ----------
    npz_path             : build_dataset() 이 생성한 .npz 경로
    batch_size           : 배치 크기 (기본 32)
    train_ratio          : 학습 비율 (기본 0.70)
    val_ratio            : 검증 비율 (기본 0.15)
    use_weighted_sampler : True 이면 클래스 불균형을 WeightedRandomSampler 로 보정
    augment_fn           : train 에만 적용할 증강 callable.
                           None 이면 AugmentPipeline() 기본값 사용.
    num_workers          : DataLoader worker 수 (0 = 메인 프로세스)
    pin_memory           : GPU 학습 시 True 로 설정하면 전송 속도 향상
    seed                 : split seed

    Returns
    -------
    (train_loader, val_loader, test_loader)

    배치 출력 형식:
        (joint_batch, bone_batch, label_batch)
        joint_batch : (N, 3, T, 33, 1) tensor
        bone_batch  : (N, 3, T, 35, 1) tensor
        label_batch : (N,)             tensor
    """
    if augment_fn is None:
        augment_fn = AugmentPipeline()   # 기본 증강 파이프라인

    train_ds, val_ds, test_ds = split_dataset(
        npz_path,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
        augment_fn=augment_fn,
    )

    # train loader — WeightedRandomSampler 또는 shuffle=True
    if use_weighted_sampler and len(train_ds) > 0:
        sampler      = make_weighted_sampler(train_ds)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            drop_last=True,
        )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    logger.info(
        "DataLoader 생성 완료: "
        "train=%d batches, val=%d batches, test=%d batches  (batch_size=%d)",
        len(train_loader), len(val_loader), len(test_loader), batch_size,
    )

    return train_loader, val_loader, test_loader


# ──────────────────────────────────────────────────────────────
# 6. 기존 .npz 에 샘플 추가 (증분 빌드)
# ──────────────────────────────────────────────────────────────

def append_to_dataset(
    segment_iter,
    npz_path: str | Path,
) -> Path:
    """
    기존 .npz 에 새 샘플을 추가.

    새 영상을 촬영하거나 새 라벨 클래스를 추가할 때 전체 재빌드 없이
    기존 파일에 누적합니다.

    Parameters
    ----------
    segment_iter : preprocess_segments() 의 generator
    npz_path     : 기존 .npz 파일 경로 (없으면 새로 생성)

    Returns
    -------
    npz_path (Path)
    """
    npz_path = Path(npz_path)

    # 기존 데이터 로드
    if npz_path.is_file():
        old_data   = np.load(npz_path, allow_pickle=True)
        old_joints = old_data["joints"]
        old_bones  = old_data["bones"]
        old_labels = old_data["labels"]
        old_vids   = old_data["video_ids"]
        old_names  = old_data["label_names"].tolist()
    else:
        old_joints = np.zeros((0, 3, 1, NUM_JOINTS, 1), dtype=np.float32)
        old_bones  = np.zeros((0, 3, 1, NUM_BONES,  1), dtype=np.float32)
        old_labels = np.zeros((0,), dtype=np.int64)
        old_vids   = np.array([], dtype=object)
        old_names  = []

    # 새 데이터 수집
    new_joints:    list[np.ndarray] = []
    new_bones:     list[np.ndarray] = []
    new_labels:    list[int]        = []
    new_video_ids: list[str]        = []
    new_name_map:  dict[int, str]   = {i: n for i, n in enumerate(old_names)}

    for seg, jw, bw in segment_iter:
        W = jw.shape[0]
        if W == 0:
            continue
        if seg.label_index < 0:
            raise ValueError(
                f"Segment.label_index 가 -1 입니다. "
                f"build_label_map() 을 먼저 호출하세요."
            )
        new_name_map[seg.label_index] = seg.label
        new_joints.append(jw)
        new_bones.append(bw)
        new_labels.extend([seg.label_index] * W)
        new_video_ids.extend([seg.video_id] * W)

    if not new_joints:
        logger.info("추가할 새 샘플이 없습니다.")
        return npz_path

    # 병합
    joints_arr = np.concatenate([old_joints] + new_joints, axis=0)
    bones_arr  = np.concatenate([old_bones]  + new_bones,  axis=0)
    labels_arr = np.concatenate([old_labels, np.array(new_labels, dtype=np.int64)])
    vids_arr   = np.concatenate([old_vids,   np.array(new_video_ids, dtype=object)])
    max_idx    = max(new_name_map.keys()) if new_name_map else 0
    names_arr  = np.array(
        [new_name_map.get(i, f"class_{i}") for i in range(max_idx + 1)],
        dtype=object,
    )

    np.savez_compressed(
        npz_path,
        joints=joints_arr,
        bones=bones_arr,
        labels=labels_arr,
        video_ids=vids_arr,
        label_names=names_arr,
    )

    logger.info(
        "증분 추가 완료: %s  (%d → %d 샘플)",
        npz_path, len(old_labels), len(labels_arr),
    )
    return npz_path


# ──────────────────────────────────────────────────────────────
# 7. 데이터셋 메타데이터 요약 출력 (디버깅용)
# ──────────────────────────────────────────────────────────────

def inspect_dataset(npz_path: str | Path) -> dict:
    """
    .npz 파일의 내용을 읽어 요약 정보를 dict 로 반환.

    별도의 PoseDataset 인스턴스 없이 빠르게 파일 내용을 확인할 때 사용.
    """
    npz_path = Path(npz_path)
    data = np.load(npz_path, allow_pickle=True)

    labels      = data["labels"]
    video_ids   = data["video_ids"]
    label_names = data["label_names"].tolist()
    joints      = data["joints"]

    counts = Counter(labels.tolist())
    result = {
        "path":        str(npz_path),
        "num_samples": int(len(labels)),
        "num_videos":  int(len(set(video_ids.tolist()))),
        "num_classes": int(len(label_names)),
        "joint_shape": list(joints.shape[1:]),   # (3, T, 33, 1)
        "label_names": label_names,
        "class_counts": {
            label_names[k]: int(v)
            for k, v in sorted(counts.items())
            if k < len(label_names)
        },
    }
    return result


# ──────────────────────────────────────────────────────────────
# smoke test
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

    import logging
    import tempfile
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    from data.annotator import Segment
    from data.preprocessor import NUM_JOINTS, NUM_BONES

    rng = np.random.default_rng(0)
    T   = 60

    # ── 더미 segment_iter 생성 ──────────────────────────────────
    # 3개 클래스 × 각 3개 영상 × 영상당 4개 윈도우 = 총 36 샘플
    CLASSES = {0: "squat_correct", 1: "squat_knee_cave", 2: "deadlift_correct"}

    def _make_iter(n_videos_per_class: int = 3, n_windows: int = 4):
        for label_idx, label_name in CLASSES.items():
            for vid_i in range(n_videos_per_class):
                vid_id = f"vid_{label_name}_{vid_i:02d}"
                seg = Segment(vid_id, 0, n_windows * 2, label_name)
                seg.label_index = label_idx

                jw = rng.random(
                    (n_windows, 3, T, NUM_JOINTS, 1), dtype=np.float32
                )
                bw = rng.random(
                    (n_windows, 3, T, NUM_BONES, 1), dtype=np.float32
                )
                yield seg, jw, bw

    tmpdir = Path(tempfile.mkdtemp())
    npz_path = tmpdir / "dataset.npz"

    # ── [1] build_dataset ───────────────────────────────────────
    print("\n[1] build_dataset")
    build_dataset(_make_iter(), npz_path)
    assert npz_path.is_file()
    info = inspect_dataset(npz_path)
    print(f"  num_samples={info['num_samples']}, num_classes={info['num_classes']}")
    print(f"  joint_shape={info['joint_shape']}")
    print(f"  class_counts={info['class_counts']}")
    assert info["num_samples"] == 3 * 3 * 4   # 36
    assert info["num_classes"] == 3

    # overwrite=False 는 건너뜀
    build_dataset(_make_iter(), npz_path, overwrite=False)
    info2 = inspect_dataset(npz_path)
    assert info2["num_samples"] == 36          # 중복 저장 안 됨

    # ── [2] PoseDataset 기본 동작 ───────────────────────────────
    print("\n[2] PoseDataset __getitem__")
    ds = PoseDataset(npz_path)
    assert len(ds) == 36
    j, b, lbl = ds[0]
    assert j.shape == (3, T, NUM_JOINTS, 1), f"joint shape 오류: {j.shape}"
    assert b.shape == (3, T, NUM_BONES,  1), f"bone shape 오류: {b.shape}"
    assert j.dtype == torch.float32
    assert lbl.dtype == torch.int64
    print(f"  ds[0]: joint={tuple(j.shape)}, bone={tuple(b.shape)}, label={lbl.item()}")

    # ── [3] 증강 파이프라인 ─────────────────────────────────────
    print("\n[3] AugmentPipeline")
    aug = AugmentPipeline(flip_prob=1.0, noise_std=0.01, time_scale_range=None)
    ds_aug = PoseDataset(npz_path, augment_fn=aug)
    j_aug, b_aug, _ = ds_aug[0]
    assert j_aug.shape == j.shape, "증강 후 shape 이 달라지면 안 됨 (time_scale=None)"
    assert not torch.allclose(j_aug, j), "증강 후 값이 완전히 같아선 안 됨"
    print(f"  augmented joint: {tuple(j_aug.shape)}, 값 변화={not torch.allclose(j_aug, j)}")

    # ── [4] split_dataset (누수 검증) ───────────────────────────
    print("\n[4] split_dataset — video_id 기준 누수 없는 split")
    train_ds, val_ds, test_ds = split_dataset(
        npz_path, train_ratio=0.7, val_ratio=0.15, seed=42,
    )
    total = len(train_ds) + len(val_ds) + len(test_ds)
    print(f"  train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}, total={total}")
    assert total == 36

    # 핵심: train 과 val 이 같은 video_id 를 공유하지 않아야 함
    train_vids = set(train_ds.video_ids.tolist())
    val_vids   = set(val_ds.video_ids.tolist())
    test_vids  = set(test_ds.video_ids.tolist())
    overlap_tv = train_vids & val_vids
    overlap_tt = train_vids & test_vids
    print(f"  train∩val video 겹침: {overlap_tv} (기대: set())")
    print(f"  train∩test video 겹침: {overlap_tt} (기대: set())")
    assert not overlap_tv,  f"train/val 데이터 누수 발생: {overlap_tv}"
    assert not overlap_tt,  f"train/test 데이터 누수 발생: {overlap_tt}"

    # 각 split 의 클래스 분포 확인
    print("  train class_counts:", train_ds.class_counts())
    print("  val   class_counts:", val_ds.class_counts())
    print("  test  class_counts:", test_ds.class_counts())

    # ── [5] WeightedRandomSampler ───────────────────────────────
    print("\n[5] WeightedRandomSampler")
    sampler = make_weighted_sampler(train_ds)
    print(f"  num_samples={sampler.num_samples}, replacement={sampler.replacement}")
    # 실제 배치 샘플링이 동작하는지 DataLoader 로 확인
    _loader = DataLoader(train_ds, batch_size=8, sampler=sampler)
    _batch  = next(iter(_loader))
    assert _batch[0].shape[0] == 8   # N=8
    assert _batch[0].shape == (8, 3, T, NUM_JOINTS, 1)
    assert _batch[1].shape == (8, 3, T, NUM_BONES,  1)
    assert _batch[2].shape == (8,)
    print(f"  배치 shape: joint={tuple(_batch[0].shape)}, bone={tuple(_batch[1].shape)}, label={tuple(_batch[2].shape)}")

    # ── [6] make_dataloaders ─────────────────────────────────────
    print("\n[6] make_dataloaders")
    train_loader, val_loader, test_loader = make_dataloaders(
        npz_path, batch_size=8, num_workers=0,
    )
    print(f"  train={len(train_loader)} batches, val={len(val_loader)}, test={len(test_loader)}")
    # 배치 shape 확인
    jb, bb, lb = next(iter(train_loader))
    assert jb.shape[1:] == (3, T, NUM_JOINTS, 1)
    assert bb.shape[1:] == (3, T, NUM_BONES,  1)
    assert lb.dtype == torch.int64
    print(f"  배치 joint={tuple(jb.shape)}, bone={tuple(bb.shape)}, label={tuple(lb.shape)}")

    # ── [7] append_to_dataset ────────────────────────────────────
    print("\n[7] append_to_dataset (증분 빌드)")
    before = inspect_dataset(npz_path)["num_samples"]

    # 새 클래스(label_idx=3) 추가
    def _extra_iter():
        for i in range(2):
            vid_id = f"vid_new_{i:02d}"
            seg = Segment(vid_id, 0, 8, "pushup_correct")
            seg.label_index = 3
            jw = rng.random((2, 3, T, NUM_JOINTS, 1), dtype=np.float32)
            bw = rng.random((2, 3, T, NUM_BONES,  1), dtype=np.float32)
            yield seg, jw, bw

    append_to_dataset(_extra_iter(), npz_path)
    after = inspect_dataset(npz_path)["num_samples"]
    print(f"  {before} → {after} 샘플 (+{after - before})")
    assert after == before + 4   # 2 vid × 2 windows

    # ── [8] inspect_dataset ──────────────────────────────────────
    print("\n[8] inspect_dataset")
    info = inspect_dataset(npz_path)
    print(f"  num_samples={info['num_samples']}, num_classes={info['num_classes']}")
    print(f"  label_names={info['label_names']}")
    print(f"  class_counts={info['class_counts']}")

    # ── [9] 잘못된 인자 검증 ────────────────────────────────────
    print("\n[9] 잘못된 인자 검증")

    # 존재하지 않는 파일
    try:
        PoseDataset(tmpdir / "nonexistent.npz")
    except FileNotFoundError:
        print("  FileNotFoundError OK")

    # split_ratio 합이 1 이상
    try:
        split_dataset(npz_path, train_ratio=0.8, val_ratio=0.3)
    except ValueError:
        print("  train+val>=1 → ValueError OK")

    # label_index=-1 인 segment
    def _bad_iter():
        seg = Segment("x", 0, 1, "bad")
        seg.label_index = -1
        jw = rng.random((1, 3, T, NUM_JOINTS, 1), dtype=np.float32)
        bw = rng.random((1, 3, T, NUM_BONES,  1), dtype=np.float32)
        yield seg, jw, bw

    try:
        build_dataset(_bad_iter(), tmpdir / "bad.npz")
    except ValueError:
        print("  label_index=-1 → ValueError OK")

    print("\n✓ 모든 smoke test 통과")
