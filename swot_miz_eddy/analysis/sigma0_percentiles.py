"""
Global 0.5 / 99.5 percentiles of the ``sigma0`` variable over all SWOT L2_LR
Unsmoothed npz files whose acquisition date falls in a given range.

Why not just np.percentile on everything?
----------------------------------------
Each file holds ~2.6-2.9 M sigma0 values; ~8.8 k files in one year gives
~2.5e10 values (~100 GB as float32), too much to concatenate in RAM.

Two-pass strategy (exact result)
--------------------------------
Pass 1: stream every file into a very fine log10-spaced histogram
        (4e6 bins over 12 decades -> 3e-6 dex/bin) plus exact counts of
        NaN / negatives / zeros.  This locates each quantile to ~1e-5 relative.
Pass 2: with that estimate, stream the files again and collect only the values
        inside a narrow window around each quantile, together with the exact
        number of values below / above the window.  The quantile is then read
        off the exact global order statistic (numpy 'linear' interpolation),
        because count_below + sorted(window) reproduces the ordering around the
        target rank exactly.

The result equals what np.percentile would return on the concatenation of all
finite sigma0 values.

Usage
-----
    python -m swot_miz_eddy.analysis.sigma0_percentiles --start 20230801 --end 20240731

Input and output directories come from the central path configuration
(``swot_miz_eddy/configs/paths.default.yaml`` by default): npz files are read from
``output_npz_dir`` and results are written to ``results_dir``.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from swot_miz_eddy.paths import load_paths


PATHS_CONFIG, PATHS_SOURCE = load_paths()
NPZ_DIR = PATHS_CONFIG["output_npz_dir"]
NAME_RE = re.compile(r"_(\d{8})T\d{6}_\d{8}T\d{6}_")

LOG_LO = -6.0          # log10 lower edge (sigma0 = 1e-6)
LOG_HI = 6.0           # log10 upper edge (sigma0 = 1e6)
NBINS = 500_000        # 2.4e-5 dex per bin
QS = (0.5, 99.5)
WINDOW_REL = 2e-3      # +/-0.2 % around the pass-1 estimate


def list_files(start: str, end: str) -> list[str]:
    out = []
    for name in os.listdir(NPZ_DIR):
        if not name.endswith(".npz"):
            continue
        m = NAME_RE.search(name)
        if not m:
            continue
        d = m.group(1)
        if start <= d <= end:
            out.append(os.path.join(NPZ_DIR, name))
    out.sort()
    return out


def _load_valid(path: str) -> np.ndarray:
    with np.load(path) as data:
        arr = data["sigma0"]
    flat = np.asarray(arr).ravel()
    if flat.dtype.kind != "f":
        flat = flat.astype(np.float64)
    return flat[np.isfinite(flat)]


# --------------------------------------------------------------------------
# pass 1
# --------------------------------------------------------------------------
def _hist_chunk(args) -> dict:
    paths, log_lo, log_hi, nbins = args
    width = (log_hi - log_lo) / nbins
    scale = nbins / (log_hi - log_lo)
    hist = np.zeros(nbins, dtype=np.int64)
    n_valid = n_nonfinite = n_neg = n_zero = n_low = n_high = 0
    gmin, gmax = np.inf, -np.inf
    per_file, failures = [], []
    done = 0
    for path in paths:
        try:
            with np.load(path) as d:
                arr = d["sigma0"]
            flat = np.asarray(arr).ravel()
            if flat.dtype.kind != "f":
                flat = flat.astype(np.float64)
            finite = np.isfinite(flat)
            n_nonfinite += int(flat.size - finite.sum())
            v = flat[finite]
        except Exception as exc:  # noqa: BLE001 - report and continue
            failures.append([os.path.basename(path), repr(exc)])
            continue
        if v.size == 0:
            continue
        n_valid += int(v.size)
        n_neg += int((v < 0).sum())
        n_zero += int((v == 0).sum())
        pos = v[v > 0]
        if pos.size:
            lg = np.log10(pos.astype(np.float64))
            n_low += int((lg < log_lo).sum())
            n_high += int((lg > log_hi).sum())
            idx = (lg - log_lo) * scale
            np.clip(idx, 0, nbins - 1, out=idx)
            hist += np.bincount(idx.astype(np.int64), minlength=nbins)
        fmin = float(v.min())
        fmax = float(v.max())
        gmin = min(gmin, fmin)
        gmax = max(gmax, fmax)
        pf = np.percentile(v, list(QS))
        per_file.append([os.path.basename(path), int(v.size), fmin, fmax,
                         float(pf[0]), float(pf[1])])
        done += 1
        if done % 200 == 0:
            print(f"  pass1 [{os.getpid()}] {done}/{len(paths)}",
                  file=sys.stderr, flush=True)
    return {"hist": hist, "n_valid": n_valid, "n_nonfinite": n_nonfinite,
            "n_neg": n_neg, "n_zero": n_zero, "n_low": n_low,
            "n_high": n_high, "min": gmin, "max": gmax,
            "per_file": per_file, "failures": failures}


def quantile_from_hist(hist: np.ndarray, n_total: int, n_neg: int, n_zero: int,
                       q: float) -> float:
    """Rough quantile (linear interp inside the hit log-bin)."""
    width = (LOG_HI - LOG_LO) / NBINS
    h = (n_total - 1) * q / 100.0
    i = h - (n_neg + n_zero)
    if i <= 0:
        return float(np.nan)
    cum = np.cumsum(hist)
    b = int(np.searchsorted(cum, i, side="right"))
    b = min(b, NBINS - 1)
    below = cum[b - 1] if b > 0 else 0
    cnt = hist[b]
    f = (i - below) / cnt if cnt else 0.0
    lo_val = 10.0 ** (LOG_LO + b * width)
    hi_val = 10.0 ** (LOG_LO + (b + 1) * width)
    return float(lo_val + f * (hi_val - lo_val))


# --------------------------------------------------------------------------
# pass 2
# --------------------------------------------------------------------------
def _window_chunk(args) -> dict:
    paths, windows = args
    nw = len(windows)
    below = np.zeros(nw, dtype=np.int64)
    above = np.zeros(nw, dtype=np.int64)
    bufs: list[list[np.ndarray]] = [[] for _ in range(nw)]
    done = 0
    for path in paths:
        try:
            v = _load_valid(path)
        except Exception:  # noqa: BLE001 - already reported in pass 1
            continue
        if v.size == 0:
            continue
        for k, (lo, hi) in enumerate(windows):
            below[k] += int((v < lo).sum())
            above[k] += int((v > hi).sum())
            sel = v[(v >= lo) & (v <= hi)]
            if sel.size:
                bufs[k].append(sel)
        done += 1
        if done % 500 == 0:
            print(f"  pass2 [{os.getpid()}] {done}/{len(paths)}",
                  file=sys.stderr, flush=True)
    return {"below": below, "above": above,
            "values": [np.concatenate(b) if b else np.empty(0, np.float32)
                       for b in bufs]}


def main() -> None:
    results_dir = PATHS_CONFIG["results_dir"]
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20230801")
    ap.add_argument("--end", default="20240731")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=os.path.join(
        results_dir, "sigma0_percentile_result.json"))
    ap.add_argument("--skip-pass2", action="store_true")
    args = ap.parse_args()

    files = list_files(args.start, args.end)
    print(f"Paths config: {PATHS_SOURCE}", file=sys.stderr)
    print(f"NPZ dir: {NPZ_DIR}", file=sys.stderr)
    print(f"{len(files)} npz files, dates {args.start}-{args.end}",
          file=sys.stderr)
    if not files:
        raise SystemExit("no files matched")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    nw = max(1, min(args.workers, len(files)))
    chunks = [files[i::nw] for i in range(nw)]
    t0 = time.time()

    # ---------------- pass 1 ----------------
    with ThreadPoolExecutor(max_workers=nw) as ex:
        results = list(ex.map(_hist_chunk,
                              [(c, LOG_LO, LOG_HI, NBINS) for c in chunks]))
    hist = np.zeros(NBINS, dtype=np.int64)
    n_valid = n_nonfinite = n_neg = n_zero = n_low = n_high = 0
    gmin, gmax = np.inf, -np.inf
    per_file, failures = [], []
    for r in results:
        hist += r["hist"]
        n_valid += r["n_valid"]
        n_nonfinite += r["n_nonfinite"]
        n_neg += r["n_neg"]
        n_zero += r["n_zero"]
        n_low += r["n_low"]
        n_high += r["n_high"]
        gmin = min(gmin, r["min"])
        gmax = max(gmax, r["max"])
        per_file.extend(r["per_file"])
        failures.extend(r["failures"])
    t1 = time.time()

    rough = {q: quantile_from_hist(hist, n_valid, n_neg, n_zero, q) for q in QS}
    print(f"pass1 done in {t1 - t0:.0f}s; rough {rough}", file=sys.stderr)

    # ---------------- pass 2 ----------------
    final = {}
    windows = []
    verify = {}
    if not args.skip_pass2 and all(np.isfinite(v) for v in rough.values()):
        windows = [(q, rough[q] * (1 - WINDOW_REL), rough[q] * (1 + WINDOW_REL))
                   for q in QS]
        for attempt in range(4):
            print(f"pass2 attempt {attempt + 1}: windows {windows}",
                  file=sys.stderr)
            with ThreadPoolExecutor(max_workers=nw) as ex:
                res = list(ex.map(_window_chunk,
                                  [(c, [w[1:] for w in windows])
                                   for c in chunks]))
            for k, q in enumerate(QS):
                lo, hi = windows[k][1], windows[k][2]
                cbelow = int(sum(r["below"][k] for r in res))
                cabove = int(sum(r["above"][k] for r in res))
                vals = [r["values"][k] for r in res if r["values"][k].size]
                arr = np.sort(np.concatenate(vals)) if vals else np.empty(0)
                h = (n_valid - 1) * q / 100.0
                k0, k1 = int(np.floor(h)), int(np.ceil(h))
                ok = (cbelow <= k0 and k1 < cbelow + arr.size
                      and cbelow + arr.size + cabove == n_valid)
                print(f"  q={q}: below={cbelow} window={arr.size} "
                      f"above={cabove} total={cbelow + arr.size + cabove} "
                      f"(n_valid={n_valid}) ok={ok}", file=sys.stderr)
                if ok:
                    a0, a1 = arr[k0 - cbelow], arr[k1 - cbelow]
                    final[q] = float(a0 + (h - k0) * (a1 - a0))
                    verify[q] = {"count_below_window": cbelow,
                                 "values_in_window": int(arr.size),
                                 "count_above_window": cabove,
                                 "window": [lo, hi]}
            if len(final) == len(QS):
                break
            # widen windows around the current best estimate and retry
            windows = [(q, lo - 2.0 * (hi - lo), hi + 2.0 * (hi - lo))
                       for q, lo, hi in windows]
    t2 = time.time()

    out = {
        "date_range": [args.start, args.end],
        "npz_dir": NPZ_DIR,
        "n_files": len(files),
        "n_files_ok": len(per_file),
        "n_failures": len(failures),
        "n_valid_values": int(n_valid),
        "n_nonfinite_values_excluded": int(n_nonfinite),
        "n_negative": int(n_neg),
        "n_zero": int(n_zero),
        "min": float(gmin),
        "max": float(gmax),
        "percentiles": {f"p{q}": final.get(q) for q in QS},
        "histogram_estimates": {f"p{q}": rough[q] for q in QS},
        "method": "two-pass exact order statistics (numpy 'linear' interpolation)",
        "verification": verify,
        "timing_sec": {"pass1": round(t1 - t0, 1),
                       "pass2": round(t2 - t1, 1),
                       "total": round(t2 - t0, 1)},
        "failures": failures,
    }
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)

    csv_path = os.path.splitext(args.out)[0] + "_per_file.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("file,n_valid,min,max,p0.5,p99.5\n")
        for row in sorted(per_file):
            fh.write(",".join(repr(x) if isinstance(x, float) else str(x)
                              for x in row) + "\n")

    print(json.dumps({k: out[k] for k in
                      ("n_files", "n_files_ok", "n_valid_values",
                       "n_nonfinite_values_excluded", "n_negative", "n_zero",
                       "min", "max", "percentiles", "timing_sec")},
                     indent=2, ensure_ascii=False))
    print(f"written: {args.out}\n         {csv_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
