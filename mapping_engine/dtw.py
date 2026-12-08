"""Band-constrained multidimensional DTW with interpretable per-feature units.

No uncalibrated 'accuracy percentage' is invented from the DTW distance.
"""
import math
import numpy as np


def compare(reference, observed, features, band_fraction=0.45):
    """Return normalized path mean cost + alignment, or a withheld reason.

    Input each a sequence of dictionaries of numerical feature values.
    A shared per-feature scale is declared in the reference for consistency.
    """
    scales = [float(f.get("scale", 20.0)) for f in features]
    if not scales or any(not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("DTW scales must be finite and positive")
    names = [f["name"] for f in features]
    if not reference or not observed or min(len(reference), len(observed)) < 8:
        return {"valid": False, "reason": "INSUFFICIENT_SEQUENCE"}
    def matrix(rows):
        return np.array([[float(r.get(name, np.nan)) if r.get(name) is not None else np.nan for name in names] for r in rows], dtype=float)
    a, b = matrix(reference), matrix(observed)
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"valid": False, "reason": "FEATURE_MISSING"}
    n, m = len(a), len(b)
    if max(n, m) > 1800:
        return {"valid": False, "reason": "SEQUENCE_TOO_LONG"}
    # Normalize temporal length before DTW: supports differing repetition speeds.
    def resample(v, length):
        xs = np.linspace(0, 1, len(v))
        targets = np.linspace(0, 1, length)
        return np.stack([np.interp(targets, xs, v[:, k]) for k in range(v.shape[1])], axis=1)
    # Resample both to fixed budget; DTW still estimates nonlinear phase alignment.
    a = resample(a, min(90, max(20, n)))
    b = resample(b, min(90, max(20, m)))
    n, m = len(a), len(b)
    window = max(abs(n - m), int(max(n, m) * band_fraction))
    dp = np.full((n + 1, m + 1), np.inf)
    dp[0, 0] = 0.0
    back = np.zeros((n + 1, m + 1), dtype=np.uint8)
    costs = np.empty((n, m), dtype=float)
    for i in range(1, n + 1):
        for j in range(max(1, i - window), min(m, i + window) + 1):
            diff = (a[i - 1] - b[j - 1]) / scales
            cost = float(np.sqrt(np.mean(diff * diff)))
            costs[i - 1, j - 1] = cost
            prev = (dp[i-1, j-1], dp[i-1,j], dp[i,j-1])
            choice = int(np.argmin(prev))
            dp[i,j] = cost + prev[choice]
            back[i,j] = choice
    if not np.isfinite(dp[n,m]):
        return {"valid": False, "reason": "NO_DTW_PATH"}
    path = []
    i,j=n,m
    while i and j:
        path.append((i-1,j-1))
        direction=back[i,j]
        if direction == 0: i-=1; j-=1
        elif direction == 1: i-=1
        else: j-=1
    path.reverse()
    residuals=np.array([a[i]-b[j] for i,j in path])
    mae={name:round(float(np.mean(np.abs(residuals[:,idx]))),2) for idx,name in enumerate(names)}
    return {"valid":True,"distance":round(float(dp[n,m]/len(path)),4),
            "feature_mae":mae,"path_length":len(path),"reference_frames":len(reference),
            "observed_frames":len(observed),"duration_note":"속도/멈춤 평가는 DTW와 별도로 확인",
            "alignment":[list(x) for x in path]}
