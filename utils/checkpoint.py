"""
utils/checkpoint.py
===================
체크포인트 저장 · 로드 · 관리 유틸리티 — Dual-Stream-Ghost-ST-GCN.

────────────────────────────────────────────────────────────────
파일 역할 (프로젝트 구조에서의 위치)
────────────────────────────────────────────────────────────────
    utils/
    ├── adjacency.py
    ├── checkpoint.py   ◀── 이 파일
    └── visualize.py

`model.save()` / `DualStreamGhostSTGCN.load()` 와의 역할 분리
────────────────────────────────────────────────────────────────
  model/model.py 의 메서드들은 **모델 가중치만** 다룬다:
    - model.save(path, extra)       : state_dict + num_classes + extra
    - DualStreamGhostSTGCN.load()   : 새 인스턴스 생성 후 weight 복원

  본 파일은 그 위의 **학습 인프라 계층** 을 담당:
    - 옵티마이저 / 스케줄러 / GradScaler 까지 포함한 학습 재개용 스냅샷
    - atomic write (.tmp → rename) 로 중단 시 파일 손상 방지
    - top-k best checkpoint 자동 보존 (디스크 사용량 제어)
    - 메타데이터 일관성 검증 (state_dict ↔ num_classes 매핑 등)
    - 추론 전용 경량화 (옵티마이저 state 제거)
    - Early stopping 헬퍼

────────────────────────────────────────────────────────────────
체크포인트 페이로드 스키마 (이 프로젝트 규약)
────────────────────────────────────────────────────────────────
  공통 필수
    "state_dict"           : model.state_dict()
    "num_classes"          : int

  학습 메타 (선택)
    "epoch"                : int
    "val_acc"              : float
    "val_loss"             : float
    "train_acc"            : float
    "train_loss"           : float

  모델 하이퍼파라미터 (선택, load 시 폴백용)
    "ghost_ratio"          : int     (default 2)
    "dropout"              : float   (default 0.5)
    "use_ms_tcn"           : bool    (default False)
    "use_local_att"        : bool    (default True)

  학습 재개용 (선택, "last_epoch.pt" 에만 들어감)
    "optimizer_state_dict" : dict
    "scheduler_state_dict" : dict
    "scaler_state_dict"    : dict     (AMP 사용 시)
    "rng_state"            : dict     (재현성용, optional)

  ⚠ 호환성 주의:
    - 키 이름은 "state_dict" 이며 "model_state_dict" 가 아님.
    - 이전 버전 체크포인트(model_state_dict) 와의 호환을 위해
      load_checkpoint() 가 자동 별칭 변환을 수행한다.

────────────────────────────────────────────────────────────────
주요 API
────────────────────────────────────────────────────────────────
  save_checkpoint()         : 학습 중 풀스냅샷 저장 (atomic write)
  load_checkpoint()         : raw payload dict 로드 (모델 생성 없음)
  load_model_for_inference(): eval 모드 모델 인스턴스 반환
  resume_training()         : (model, opt, sched, scaler) 일괄 복원
  strip_optimizer()         : 옵티마이저 state 제거 → 추론용 경량화
  list_checkpoints()        : 디렉터리 내 .pt 메타 일람
  CheckpointManager         : best/last + top-k 유지 매니저
  EarlyStopping             : 인내심(patience) 기반 조기 종료

────────────────────────────────────────────────────────────────
빠른 사용 예
────────────────────────────────────────────────────────────────
    from utils.checkpoint import CheckpointManager

    ckpt_mgr = CheckpointManager(save_dir="./checkpoints", topk=3)
    for epoch in range(1, num_epochs + 1):
        ...
        is_best = ckpt_mgr.update(
            model=model, optimizer=optimizer, scheduler=scheduler,
            scaler=scaler, epoch=epoch,
            metrics={"val_acc": val_acc, "val_loss": val_loss},
            model_hparams={"ghost_ratio": 2, "dropout": 0.5,
                           "use_ms_tcn": False, "use_local_att": True},
            num_classes=num_classes,
        )
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# 타입 alias
# ─────────────────────────────────────────────────────────────────────────────

PathLike = Union[str, Path]
StateDict = Dict[str, torch.Tensor]
Payload = Dict[str, Any]

# 표준 체크포인트 파일명
BEST_CKPT_NAME = "best_model.pt"
LAST_CKPT_NAME = "last_epoch.pt"
TOPK_PATTERN = re.compile(r"^epoch(\d+)_acc([0-9]+\.[0-9]+)\.pt$")


# ─────────────────────────────────────────────────────────────────────────────
# 1. Atomic save / load — 단일 체크포인트 단위
# ─────────────────────────────────────────────────────────────────────────────

def _atomic_torch_save(payload: Payload, path: PathLike) -> None:
    """
    중단 시 파일이 깨지지 않도록 .tmp 에 쓰고 마지막에 rename.

    같은 파일시스템 안에서만 원자성이 보장된다 — 기본적으로 같은 디렉터리의
    임시파일을 사용하므로 보통 안전하다.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # 동일 디렉터리에 임시파일 생성 (cross-fs rename 방지)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=str(path.parent),
    )
    os.close(fd)
    try:
        torch.save(payload, tmp_path)
        # POSIX 에서 rename 은 원자적
        os.replace(tmp_path, str(path))
    except Exception:
        # 실패 시 임시파일 정리
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def save_checkpoint(
    path: PathLike,
    *,
    model: torch.nn.Module,
    num_classes: int,
    epoch: int,
    metrics: Optional[Dict[str, float]] = None,
    model_hparams: Optional[Dict[str, Any]] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional["torch.cuda.amp.GradScaler"] = None,
    save_rng_state: bool = False,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    학습 스냅샷을 atomic 하게 저장.

    Parameters
    ----------
    path : str | Path
        저장 경로 (.pt). 부모 디렉터리는 자동 생성.
    model : nn.Module
        DualStreamGhostSTGCN 또는 그 외 학습 중인 모델.
    num_classes : int
        클래스 수 (load 시 모델 재구성에 필수).
    epoch : int
        현재 에폭 번호 (1-based 또는 0-based, 일관성만 유지).
    metrics : dict, optional
        예) {"val_acc": 0.91, "val_loss": 0.34, "train_acc": 0.94}
        키는 자유롭게 추가 가능 — payload 의 최상위에 평탄화되어 저장됨.
    model_hparams : dict, optional
        DualStreamGhostSTGCN 의 재구성에 필요한 하이퍼파라미터:
            {"ghost_ratio": 2, "dropout": 0.5,
             "use_ms_tcn": False, "use_local_att": True}
        ▶ 추론 시 load_model_for_inference() 가 이 값들을 그대로 사용.
    optimizer / scheduler / scaler : optional
        학습 재개(resume)용. None 이면 저장하지 않음 → best.pt 용도.
    save_rng_state : bool, default False
        torch / numpy / python RNG 상태까지 저장 (완전 재현성용).
    extra : dict, optional
        프로젝트 고유 메타데이터 (실험 ID, git hash 등).
    """
    payload: Payload = {
        "state_dict": model.state_dict(),
        "num_classes": int(num_classes),
        "epoch": int(epoch),
    }

    if metrics:
        # metrics 키는 payload 최상위에 평탄화 — 기존 코드 호환성 유지
        for k, v in metrics.items():
            payload[k] = float(v) if isinstance(v, (int, float)) else v

    if model_hparams:
        for k, v in model_hparams.items():
            payload[k] = v

    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if scaler is not None:
        payload["scaler_state_dict"] = scaler.state_dict()

    if save_rng_state:
        rng_state = {
            "torch_cpu": torch.get_rng_state(),
        }
        if torch.cuda.is_available():
            rng_state["torch_cuda_all"] = torch.cuda.get_rng_state_all()
        try:
            import numpy as np
            rng_state["numpy"] = np.random.get_state()
        except ImportError:
            pass
        try:
            import random
            rng_state["python"] = random.getstate()
        except ImportError:
            pass
        payload["rng_state"] = rng_state

    if extra:
        # extra 가 예약 키를 덮어쓰지 않도록 가드
        reserved = {"state_dict", "optimizer_state_dict",
                    "scheduler_state_dict", "scaler_state_dict"}
        for k, v in extra.items():
            if k in reserved:
                raise ValueError(
                    f"extra 에 예약 키 '{k}' 가 포함되어 있습니다. "
                    f"전용 인자(optimizer= 등)로 전달하세요."
                )
            payload[k] = v

    _atomic_torch_save(payload, path)
    logger.info(
        "Saved checkpoint  '%s'  (epoch=%d, keys=%s)",
        str(path), epoch, sorted(payload.keys()),
    )


def load_checkpoint(
    path: PathLike,
    map_location: Union[str, torch.device, None] = "cpu",
    *,
    strict_schema: bool = False,
) -> Payload:
    """
    체크포인트 raw payload 를 로드 (모델은 생성하지 않음).

    Parameters
    ----------
    path : str | Path
    map_location : str | torch.device, default "cpu"
        torch.load 에 그대로 전달.
    strict_schema : bool, default False
        True 면 `state_dict` 와 `num_classes` 키가 반드시 존재해야 한다.
        False 면 키가 없어도 로드는 성공시키되 경고만 출력.

    Returns
    -------
    payload : dict
        ⚠ 호환성 처리:
          - "model_state_dict" 키가 있으면 "state_dict" 로 별칭 추가
          - 둘 다 있으면 "state_dict" 가 우선

    Raises
    ------
    FileNotFoundError
        path 가 존재하지 않을 때.
    KeyError
        strict_schema=True 인데 필수 키가 없을 때.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    payload: Payload = torch.load(str(path), map_location=map_location)

    if not isinstance(payload, dict):
        # 과거 코드가 state_dict 만 저장한 경우 등 — wrapping
        payload = {"state_dict": payload}

    # 키 별칭 처리 ────────────────────────────────────────────────────────
    if "state_dict" not in payload and "model_state_dict" in payload:
        payload["state_dict"] = payload["model_state_dict"]
        logger.info(
            "[load_checkpoint] 'model_state_dict' → 'state_dict' "
            "별칭 매핑 적용 (legacy 호환)"
        )

    # 스키마 검증 ────────────────────────────────────────────────────────
    missing = []
    if "state_dict" not in payload:
        missing.append("state_dict")
    if "num_classes" not in payload:
        missing.append("num_classes")

    if missing:
        msg = f"Checkpoint {path} 에 필수 키 누락: {missing}"
        if strict_schema:
            raise KeyError(msg)
        logger.warning(msg + "  (strict_schema=False 이므로 진행)")

    return payload


# ─────────────────────────────────────────────────────────────────────────────
# 2. Inference / Resume 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

def load_model_for_inference(
    path: PathLike,
    device: Optional[torch.device] = None,
    *,
    num_classes_override: Optional[int] = None,
):
    """
    체크포인트 → eval 모드 DualStreamGhostSTGCN 인스턴스.

    내부적으로 ::
        from model.model import DualStreamGhostSTGCN
        from model.graph import build_mediapipe_graphs
        return DualStreamGhostSTGCN.load(path, A_joint, A_bone, device, ...)

    추론용 (BN → running stats, Dropout → identity).
    추가로 학습 메타(epoch, val_acc 등)는 model.ckpt_meta 속성에 저장한다.

    Parameters
    ----------
    path : str | Path
    device : torch.device, optional. 기본 CPU.
    num_classes_override : int, optional
        체크포인트의 num_classes 를 무시하고 강제 적용. (전이학습용)

    Returns
    -------
    model : DualStreamGhostSTGCN
        .eval() 호출된 상태.
        .ckpt_meta = {"epoch":..., "val_acc":..., ...} 부착.
    """
    # 지연 import — utils → model 의 단방향 의존을 깨지 않기 위해
    from model.model import DualStreamGhostSTGCN
    from model.graph import build_mediapipe_graphs

    if device is None:
        device = torch.device("cpu")

    payload = load_checkpoint(path, map_location=device, strict_schema=False)

    # 어댑시언시 행렬
    A_joint, A_bone = build_mediapipe_graphs()
    A_joint = A_joint.to(device)
    A_bone = A_bone.to(device)

    # 하이퍼파라미터: 체크포인트 > override > 기본값 순서
    model_kwargs: Dict[str, Any] = {}
    if num_classes_override is not None:
        model_kwargs["num_classes"] = num_classes_override

    # DualStreamGhostSTGCN.load() 가 ghost_ratio/dropout/use_ms_tcn/use_local_att
    # 등을 payload 에서 알아서 꺼내 쓴다. 추가 override 만 model_kwargs 로 전달.
    model = DualStreamGhostSTGCN.load(
        path=str(path),
        A_joint=A_joint,
        A_bone=A_bone,
        device=device,
        **model_kwargs,
    )
    model.eval()

    # 메타데이터 부착 — 호출자가 로깅 / 분석에 쓸 수 있도록
    meta = {
        k: payload[k] for k in (
            "epoch", "val_acc", "val_loss", "train_acc", "train_loss",
            "ghost_ratio", "dropout", "use_ms_tcn", "use_local_att",
            "num_classes",
        ) if k in payload
    }
    setattr(model, "ckpt_meta", meta)

    logger.info(
        "Loaded for inference: %s  meta=%s  device=%s",
        str(path), meta, device,
    )
    return model


def resume_training(
    path: PathLike,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    scaler: Optional["torch.cuda.amp.GradScaler"] = None,
    device: Union[str, torch.device] = "cpu",
    restore_rng: bool = False,
    strict_state_dict: bool = True,
) -> Tuple[int, float]:
    """
    학습 재개 — 주어진 model / optimizer / scheduler / scaler 객체에
    체크포인트 상태를 *in-place* 복원.

    *model 등은 이미 정상 생성되어 있어야 한다* (이 함수는 새 인스턴스를
    만들지 않는다 — 그 책임은 train.py 에 있음).

    Returns
    -------
    start_epoch : int
        체크포인트 epoch + 1. 즉, 다음으로 실행해야 할 에폭 번호.
    best_val_acc : float
        체크포인트의 val_acc (없으면 0.0).
    """
    payload = load_checkpoint(path, map_location=device, strict_schema=True)

    # 모델 ───────────────────────────────────────────────────────────────
    missing_keys, unexpected_keys = model.load_state_dict(
        payload["state_dict"], strict=strict_state_dict
    )
    if missing_keys:
        logger.warning("Resume: missing keys = %s", missing_keys)
    if unexpected_keys:
        logger.warning("Resume: unexpected keys = %s", unexpected_keys)

    # 옵티마이저 / 스케줄러 / 스케일러 ───────────────────────────────────
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in payload:
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if scaler is not None and "scaler_state_dict" in payload:
        scaler.load_state_dict(payload["scaler_state_dict"])

    # RNG ───────────────────────────────────────────────────────────────
    if restore_rng and "rng_state" in payload:
        rng = payload["rng_state"]
        if "torch_cpu" in rng:
            torch.set_rng_state(rng["torch_cpu"])
        if torch.cuda.is_available() and "torch_cuda_all" in rng:
            torch.cuda.set_rng_state_all(rng["torch_cuda_all"])
        try:
            import numpy as np
            if "numpy" in rng:
                np.random.set_state(rng["numpy"])
        except ImportError:
            pass
        try:
            import random
            if "python" in rng:
                random.setstate(rng["python"])
        except ImportError:
            pass

    start_epoch = int(payload.get("epoch", 0)) + 1
    best_val_acc = float(payload.get("val_acc", 0.0))

    logger.info(
        "Resumed from %s  → start_epoch=%d  best_val_acc=%.4f",
        str(path), start_epoch, best_val_acc,
    )
    return start_epoch, best_val_acc


# ─────────────────────────────────────────────────────────────────────────────
# 3. Checkpoint 가공 / 조회 유틸
# ─────────────────────────────────────────────────────────────────────────────

def strip_optimizer(
    src_path: PathLike,
    dst_path: PathLike,
    *,
    keep_keys: Iterable[str] = (
        "state_dict", "num_classes", "epoch",
        "val_acc", "val_loss",
        "ghost_ratio", "dropout", "use_ms_tcn", "use_local_att",
    ),
) -> None:
    """
    학습용 체크포인트(옵티마이저 등 포함) → 추론용 경량 체크포인트로 변환.

    옵티마이저 state 는 모델 가중치보다 큰 경우가 흔하므로, 배포·릴리스 단계에서
    제거하면 파일 크기가 보통 1/2 ~ 1/3 로 줄어든다.

    keep_keys 에 포함된 키만 살아남으며, 나머지(optimizer_state_dict,
    scheduler_state_dict, scaler_state_dict, rng_state 등) 는 모두 제거.
    """
    payload = load_checkpoint(src_path, map_location="cpu", strict_schema=True)
    keep = set(keep_keys)
    slim = {k: v for k, v in payload.items() if k in keep}
    _atomic_torch_save(slim, dst_path)

    src_size = os.path.getsize(src_path)
    dst_size = os.path.getsize(dst_path)
    logger.info(
        "Stripped optimizer: %s (%.1f MB) → %s (%.1f MB), ratio=%.2f",
        str(src_path), src_size / 1024**2,
        str(dst_path), dst_size / 1024**2,
        dst_size / max(src_size, 1),
    )


@dataclass
class CheckpointInfo:
    """list_checkpoints() 가 반환하는 단일 체크포인트 메타데이터."""
    path: Path
    epoch: Optional[int] = None
    val_acc: Optional[float] = None
    val_loss: Optional[float] = None
    num_classes: Optional[int] = None
    size_mb: float = 0.0

    def __repr__(self) -> str:
        acc = f"{self.val_acc:.4f}" if self.val_acc is not None else "  ?  "
        ep = f"{self.epoch:3d}" if self.epoch is not None else "  ?"
        return (f"CheckpointInfo({self.path.name}, epoch={ep}, "
                f"val_acc={acc}, size={self.size_mb:.1f}MB)")


def list_checkpoints(
    directory: PathLike,
    *,
    sort_by: str = "val_acc",
    descending: bool = True,
) -> List[CheckpointInfo]:
    """
    디렉터리 내 *.pt 파일들을 메타데이터와 함께 나열.

    val_acc / epoch 순 정렬 지원 — 인간이 비교 분석할 때 유용.

    Parameters
    ----------
    directory : str | Path
    sort_by : {"val_acc", "epoch", "name"}, default "val_acc"
    descending : bool, default True

    Returns
    -------
    list of CheckpointInfo
    """
    directory = Path(directory)
    if not directory.exists():
        return []

    items: List[CheckpointInfo] = []
    for p in sorted(directory.glob("*.pt")):
        try:
            # 무거운 state_dict 로딩 회피 — 메타만 빠르게 읽기
            payload = torch.load(str(p), map_location="cpu", weights_only=False)
            if not isinstance(payload, dict):
                payload = {}
        except Exception as e:
            logger.warning("Failed to read %s: %s", p, e)
            payload = {}

        items.append(CheckpointInfo(
            path=p,
            epoch=payload.get("epoch"),
            val_acc=payload.get("val_acc"),
            val_loss=payload.get("val_loss"),
            num_classes=payload.get("num_classes"),
            size_mb=os.path.getsize(p) / 1024**2,
        ))

    # 정렬 ───────────────────────────────────────────────────────────────
    def _key(info: CheckpointInfo):
        if sort_by == "val_acc":
            return info.val_acc if info.val_acc is not None else -1.0
        if sort_by == "epoch":
            return info.epoch if info.epoch is not None else -1
        return info.path.name

    items.sort(key=_key, reverse=descending)
    return items


# ─────────────────────────────────────────────────────────────────────────────
# 4. CheckpointManager — best / last / top-k 통합 관리
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CheckpointManager:
    """
    체크포인트 디스크 관리자.

    저장 정책 (epoch 마다 update() 호출):
      [1] last_epoch.pt   — 매 에폭 덮어쓰기 (옵티마이저·스케줄러 포함, resume용)
      [2] best_model.pt   — val_acc 갱신 시에만 덮어쓰기 (추론용 슬림 형식)
      [3] topk            — topk > 0 이면 상위 K개를 epoch별 파일로 보관
                            (자동 prune: K+1번째는 삭제)

    Parameters
    ----------
    save_dir : str | Path
        체크포인트 저장 디렉터리. 자동 생성.
    topk : int, default 0
        > 0 이면 추가로 epoch별 best-K 보관.
        0 이면 best/last 만 유지.
    metric_key : str, default "val_acc"
        update() 의 metrics 에서 best 판정에 사용할 키. 클수록 좋다고 가정.
    metric_mode : {"max", "min"}, default "max"
        loss 등 작을수록 좋은 메트릭은 "min" 으로 설정.
    save_optimizer_in_best : bool, default False
        False (권장): best_model.pt 는 추론용 슬림 형식 (옵티마이저 미포함).
        True : best 에도 옵티마이저 저장 (resume 가능, 파일 큼).

    Attributes
    ----------
    best_metric : float
        지금까지 본 최고 메트릭. update()가 갱신.
    best_epoch : int
        최고 메트릭이 갱신된 에폭.
    """
    save_dir: PathLike
    topk: int = 0
    metric_key: str = "val_acc"
    metric_mode: str = "max"
    save_optimizer_in_best: bool = False

    best_metric: float = field(init=False)
    best_epoch: int = field(default=-1, init=False)

    def __post_init__(self):
        self.save_dir = Path(self.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if self.metric_mode not in ("max", "min"):
            raise ValueError(
                f"metric_mode must be 'max' or 'min', got {self.metric_mode!r}"
            )
        self.best_metric = float("-inf") if self.metric_mode == "max" else float("inf")

    # ── 비교 헬퍼 ─────────────────────────────────────────────────────────
    def _is_better(self, current: float) -> bool:
        if self.metric_mode == "max":
            return current > self.best_metric
        return current < self.best_metric

    # ── 메인 진입점 ──────────────────────────────────────────────────────
    def update(
        self,
        *,
        model: torch.nn.Module,
        epoch: int,
        metrics: Dict[str, float],
        num_classes: int,
        model_hparams: Optional[Dict[str, Any]] = None,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
        scaler: Optional["torch.cuda.amp.GradScaler"] = None,
        extra: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        에폭 종료 시점에 호출. 항상 last 를 갱신하고, 메트릭이 개선되면 best 도 갱신.

        Returns
        -------
        is_best : bool
            이번 에폭에 best 가 갱신되었는지.
        """
        if self.metric_key not in metrics:
            raise KeyError(
                f"metrics 에 metric_key='{self.metric_key}' 가 없습니다. "
                f"가용 키: {list(metrics.keys())}"
            )
        current = float(metrics[self.metric_key])

        # ── [1] last (resume 가능 형식) ────────────────────────────────
        save_checkpoint(
            self.save_dir / LAST_CKPT_NAME,
            model=model,
            num_classes=num_classes,
            epoch=epoch,
            metrics=metrics,
            model_hparams=model_hparams,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            extra=extra,
        )

        is_best = self._is_better(current)
        if is_best:
            self.best_metric = current
            self.best_epoch = epoch

            # ── [2] best (기본: 추론용 슬림) ─────────────────────────
            save_checkpoint(
                self.save_dir / BEST_CKPT_NAME,
                model=model,
                num_classes=num_classes,
                epoch=epoch,
                metrics=metrics,
                model_hparams=model_hparams,
                optimizer=optimizer if self.save_optimizer_in_best else None,
                scheduler=scheduler if self.save_optimizer_in_best else None,
                scaler=scaler if self.save_optimizer_in_best else None,
                extra=extra,
            )
            logger.info(
                "[CheckpointManager] new best  epoch=%d  %s=%.4f",
                epoch, self.metric_key, current,
            )

            # ── [3] top-K snapshot ────────────────────────────────────
            if self.topk > 0:
                self._save_topk_snapshot(
                    model=model, epoch=epoch, metric=current,
                    num_classes=num_classes,
                    model_hparams=model_hparams,
                    metrics=metrics, extra=extra,
                )

        return is_best

    # ── top-K 관리 ───────────────────────────────────────────────────────
    def _save_topk_snapshot(
        self,
        *,
        model: torch.nn.Module,
        epoch: int,
        metric: float,
        num_classes: int,
        model_hparams: Optional[Dict[str, Any]],
        metrics: Dict[str, float],
        extra: Optional[Dict[str, Any]],
    ) -> None:
        """epoch{e}_acc{m:.4f}.pt 파일로 추가 저장 + topk 초과분 삭제."""
        snap_name = f"epoch{epoch:03d}_acc{metric:.4f}.pt"
        snap_path = self.save_dir / snap_name
        save_checkpoint(
            snap_path,
            model=model, num_classes=num_classes, epoch=epoch,
            metrics=metrics, model_hparams=model_hparams,
            extra=extra,
        )
        self._prune_topk()

    def _prune_topk(self) -> None:
        """epoch*_acc*.pt 파일 중 메트릭 상위 topk 개만 남기고 삭제."""
        candidates: List[Tuple[float, Path]] = []
        for p in self.save_dir.glob("epoch*_acc*.pt"):
            m = TOPK_PATTERN.match(p.name)
            if m is None:
                continue
            metric = float(m.group(2))
            candidates.append((metric, p))

        # 메트릭 모드에 따라 정렬
        reverse = (self.metric_mode == "max")
        candidates.sort(key=lambda x: x[0], reverse=reverse)

        # topk 초과 삭제
        for _, p in candidates[self.topk:]:
            try:
                p.unlink()
                logger.info("[CheckpointManager] pruned %s", p.name)
            except OSError as e:
                logger.warning("Failed to prune %s: %s", p, e)

    # ── 편의 접근자 ──────────────────────────────────────────────────────
    @property
    def best_path(self) -> Path:
        return self.save_dir / BEST_CKPT_NAME

    @property
    def last_path(self) -> Path:
        return self.save_dir / LAST_CKPT_NAME


# ─────────────────────────────────────────────────────────────────────────────
# 5. EarlyStopping — 체크포인트와 짝지어 쓰는 조기 종료 헬퍼
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EarlyStopping:
    """
    인내심(patience) 기반 조기 종료.

    train.py 에서 매 에폭 step() 을 호출하고, .should_stop 이 True 가 되면
    학습 루프를 break 한다. CheckpointManager 와 독립적으로 동작 — 메트릭
    개선 여부 판단 로직은 별도로 유지하지만 metric_mode 의미는 동일.

    Parameters
    ----------
    patience : int, default 15
        메트릭 개선 없이 허용할 최대 에폭 수.
    min_delta : float, default 1e-4
        "개선"으로 간주할 최소 변화량 — 잡음에 흔들리지 않게 함.
    metric_mode : {"max", "min"}, default "max"
    """
    patience: int = 15
    min_delta: float = 1e-4
    metric_mode: str = "max"

    best: float = field(init=False)
    counter: int = field(default=0, init=False)
    should_stop: bool = field(default=False, init=False)

    def __post_init__(self):
        if self.metric_mode not in ("max", "min"):
            raise ValueError(
                f"metric_mode must be 'max' or 'min', got {self.metric_mode!r}"
            )
        self.best = float("-inf") if self.metric_mode == "max" else float("inf")

    def step(self, current: float) -> bool:
        """
        Returns
        -------
        improved : bool
            이번 step 에서 best 가 갱신되었는지.
        """
        if self.metric_mode == "max":
            improved = current > self.best + self.min_delta
        else:
            improved = current < self.best - self.min_delta

        if improved:
            self.best = current
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True

        return improved

    def reset(self) -> None:
        self.counter = 0
        self.should_stop = False
        self.best = float("-inf") if self.metric_mode == "max" else float("inf")


# ─────────────────────────────────────────────────────────────────────────────
# 6. 동작 확인 (직접 실행 시)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import tempfile

    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    print("=" * 60)
    print("utils/checkpoint.py  동작 확인")
    print("=" * 60)

    # ── 더미 모델 / 옵티마이저 / 스케줄러 ────────────────────────────────
    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = torch.nn.Linear(8, 4)
            self.num_classes = 4

        def forward(self, x):
            return self.fc(x)

    model = _DummyModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        # ── [1] save_checkpoint() / load_checkpoint() ──────────────────
        print("\n[1] save_checkpoint() / load_checkpoint()")
        save_checkpoint(
            tmpdir / "test.pt",
            model=model, num_classes=4, epoch=5,
            metrics={"val_acc": 0.85, "val_loss": 0.42},
            model_hparams={"ghost_ratio": 2, "dropout": 0.5,
                           "use_ms_tcn": False, "use_local_att": True},
            optimizer=optimizer, scheduler=scheduler,
        )
        payload = load_checkpoint(tmpdir / "test.pt", strict_schema=True)
        assert "state_dict" in payload
        assert payload["num_classes"] == 4
        assert payload["epoch"] == 5
        assert payload["val_acc"] == 0.85
        assert payload["ghost_ratio"] == 2
        assert "optimizer_state_dict" in payload
        assert "scheduler_state_dict" in payload
        print("  ✓ save → load 라운드트립 정상")

        # ── [2] 호환성: model_state_dict → state_dict 자동 변환 ────────
        print("\n[2] legacy 키 별칭 변환")
        legacy = {
            "model_state_dict": model.state_dict(),
            "num_classes": 4,
            "epoch": 3,
            "val_acc": 0.77,
        }
        torch.save(legacy, tmpdir / "legacy.pt")
        legacy_payload = load_checkpoint(tmpdir / "legacy.pt")
        assert "state_dict" in legacy_payload, \
            "model_state_dict → state_dict 별칭 실패"
        print("  ✓ 'model_state_dict' → 'state_dict' 별칭 적용")

        # ── [3] resume_training() ──────────────────────────────────────
        print("\n[3] resume_training()")
        new_model = _DummyModel()
        new_optimizer = torch.optim.SGD(new_model.parameters(), lr=0.001)
        new_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            new_optimizer, T_max=10
        )
        start_epoch, best_acc = resume_training(
            tmpdir / "test.pt",
            model=new_model,
            optimizer=new_optimizer,
            scheduler=new_scheduler,
            device="cpu",
        )
        assert start_epoch == 6, f"expected 6, got {start_epoch}"
        assert best_acc == 0.85, f"expected 0.85, got {best_acc}"
        # 가중치가 실제로 복원됐는지 확인
        orig_w = model.fc.weight.data
        new_w = new_model.fc.weight.data
        assert torch.allclose(orig_w, new_w), "weight 복원 실패"
        print(f"  ✓ start_epoch={start_epoch}, best_acc={best_acc}")
        print("  ✓ 가중치 일치 확인")

        # ── [4] strip_optimizer() ──────────────────────────────────────
        print("\n[4] strip_optimizer()")
        strip_optimizer(tmpdir / "test.pt", tmpdir / "test_slim.pt")
        slim = load_checkpoint(tmpdir / "test_slim.pt")
        assert "state_dict" in slim
        assert "optimizer_state_dict" not in slim, "optimizer 가 제거되지 않음"
        assert "scheduler_state_dict" not in slim
        print(f"  ✓ 옵티마이저/스케줄러 제거 완료")
        print(f"  ✓ 크기: {os.path.getsize(tmpdir / 'test.pt'):,}B "
              f"→ {os.path.getsize(tmpdir / 'test_slim.pt'):,}B")

        # ── [5] CheckpointManager — best/last 갱신 ─────────────────────
        print("\n[5] CheckpointManager")
        mgr = CheckpointManager(
            save_dir=tmpdir / "ckpts", topk=2,
            metric_key="val_acc", metric_mode="max",
        )

        # 시뮬레이션: 메트릭 추이 [0.70, 0.85, 0.80, 0.90, 0.88]
        accs = [0.70, 0.85, 0.80, 0.90, 0.88]
        is_best_history = []
        for ep, acc in enumerate(accs, start=1):
            is_best = mgr.update(
                model=model, epoch=ep,
                metrics={"val_acc": acc, "val_loss": 1.0 - acc},
                num_classes=4,
                model_hparams={"ghost_ratio": 2, "dropout": 0.5,
                               "use_ms_tcn": False, "use_local_att": True},
                optimizer=optimizer, scheduler=scheduler,
            )
            is_best_history.append(is_best)

        # best 갱신 패턴: [T, T, F, T, F]
        assert is_best_history == [True, True, False, True, False], \
            f"is_best 패턴 오류: {is_best_history}"
        assert mgr.best_metric == 0.90
        assert mgr.best_epoch == 4
        assert mgr.best_path.exists()
        assert mgr.last_path.exists()
        print(f"  ✓ is_best 추이 = {is_best_history}")
        print(f"  ✓ best_metric={mgr.best_metric}, best_epoch={mgr.best_epoch}")

        # top-2 유지 검증: 0.85(ep2), 0.90(ep4) 만 살아남아야
        topk_files = sorted((tmpdir / "ckpts").glob("epoch*_acc*.pt"))
        topk_accs = sorted([
            float(TOPK_PATTERN.match(p.name).group(2)) for p in topk_files
        ], reverse=True)
        assert len(topk_files) == 2, \
            f"top-k 유지 실패: {len(topk_files)} 개 파일 ({[p.name for p in topk_files]})"
        assert topk_accs == [0.90, 0.85], f"top-k 정렬 오류: {topk_accs}"
        print(f"  ✓ top-2 유지: {[p.name for p in topk_files]}")

        # ── [6] list_checkpoints() ─────────────────────────────────────
        print("\n[6] list_checkpoints()")
        infos = list_checkpoints(tmpdir / "ckpts", sort_by="val_acc")
        assert len(infos) >= 2
        # 최상위가 best_model.pt 또는 ep4 (둘 다 acc=0.90)
        assert infos[0].val_acc == 0.90, f"정렬 오류: {infos[0]}"
        print(f"  ✓ {len(infos)} 개 체크포인트 발견")
        for info in infos[:3]:
            print(f"      {info}")

        # ── [7] EarlyStopping ──────────────────────────────────────────
        print("\n[7] EarlyStopping")
        es = EarlyStopping(patience=3, min_delta=0.001, metric_mode="max")
        # 0.5 → 0.7(개선) → 0.71(미세개선, min_delta 미달) → 0.72(미달) → 0.68(악화)
        history = [0.5, 0.7, 0.7005, 0.6998, 0.68]
        improvements = [es.step(v) for v in history]
        # 0.5(첫값, 개선) → 0.7(개선) → 그 후 3번 미개선이면 stop
        assert improvements == [True, True, False, False, False]
        assert es.counter == 3
        assert es.should_stop is True
        print(f"  ✓ improvements={improvements}")
        print(f"  ✓ counter={es.counter}, should_stop={es.should_stop}")

        # ── [8] atomic write 검증 — .tmp 파일이 안 남는지 ──────────────
        print("\n[8] atomic write — 잔여 .tmp 파일 없음")
        leftover = list(tmpdir.rglob("*.tmp"))
        assert len(leftover) == 0, f".tmp 파일 잔여: {leftover}"
        print("  ✓ .tmp 파일 잔여 없음")

    print("\n" + "=" * 60)
    print("✓ 모든 검증 통과 — utils/checkpoint.py 정상 동작")
    print("=" * 60)
