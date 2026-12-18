# Compact DFT — a real-input DFT in M+1 complex coefficients

A small, single-file implementation of a real-input DFT that computes only the
non-redundant half of the spectrum directly: **M + 1 = N/2 + 1 complex numbers**,
the same object `numpy.fft.rfft` returns — and, on the machine measured below,
faster than it.

```
comactdft.py       the engine: one class, CompactDFT
benchmark.py       correctness + timing: command line AND paste-into-a-cell notebook (self-contained)
benchmark.ipynb    paste-ready notebook: one cell holding the text of benchmark.py
README.md          this file
```

Requirements: Python 3.9+, `numpy`, `numba`. Single-threaded, float64, x86-64.

---

## Quick start

```bash
pip install numpy numba
```

```python
import numpy as np
from comactdft import CompactDFT

N = 1_000_000
plan = CompactDFT(N)                                   # build the plan once per length

x  = np.random.default_rng(0).integers(0, 256, N, dtype=np.uint8)

Zh = plan.compact(x)        # (M+1,) complex128   — same object as np.fft.rfft(x)
Z  = plan.forward(x)        # (N,)   complex128   — same object as np.fft.fft(x)
xr = plan.inverse(Zh)       # (N,)   float64      — same object as np.fft.irfft(Zh, n=N)
```

`x` may be `uint8` (bytes are read directly — no conversion pass), `float64`, or
any real numeric array (converted to `float64`). The first call for a given length
compiles the numba kernels (a second or two); after that calls are microsecond-scale.

---

## Run in a notebook (Kaggle / Colab / Jupyter)

`benchmark.py` is **self-contained and notebook-safe: paste its full text into one notebook
cell and run it — no other file is needed.**

- If `comactdft.py` is importable (same folder), that engine is used.
- Otherwise the same `CompactDFT` engine is embedded inside `benchmark.py`, so a fresh
  Kaggle / Colab kernel works with nothing but the pasted cell. Which engine is in use is
  printed on the `engine :` line.

Inside a Jupyter / IPython kernel it detects IPython, skips argparse (the kernel's argv is
not ours), runs the 93-size correctness pass and the 6-size timing table, and renders the
table plus a speed-up chart with `IPython.display`. The results stay in the cell namespace
as `ok`, `worst`, `fails`, `rows`, `summary`.

| where | steps |
|---|---|
| **Kaggle** | new notebook → paste the full text of `benchmark.py` into a cell → Run (`numpy` + `numba` are preinstalled on Kaggle) |
| **Google Colab** | same — paste the full text of `benchmark.py` into a cell → Run |
| **Local** | `pip install numpy numba jupyter` → `jupyter notebook` (or VS Code / JupyterLab) → paste the full text of `benchmark.py` into a cell → Run |

A run takes ~30–60 s on a laptop-class CPU: 93-size correctness pass → timed table → chart
(`benchmark_speedup.png`) → summary. If `numba` is missing the cell raises
`ImportError: benchmark.py needs numpy and numba …` — run `!pip install numba` and re-run.
To time other sizes from the next cell:

```python
rows_all, summary_all = run_benchmark(supported_lengths(MAX_N), repeats=3, min_time=0.02)   # all 93
# or: rows, summary = run_benchmark([100, 10000, 1000000])
```

`benchmark.ipynb` is a ready-made version of exactly that — a single code cell containing
the text of `benchmark.py` — so opening it and choosing **Run All** does the same thing.

---

## What "compact" means

For a real signal `x[0..N-1]` its DFT satisfies `Z[N-k] = conj(Z[k])`. A full
complex FFT returns N complex numbers of which N/2−1 are redundant; `rfft` returns
the non-redundant half. The Compact DFT returns the same half and never forms the
redundant part:

| quantity | Compact DFT | full complex FFT of x | `np.fft.rfft` |
|---|---|---|---|
| output | **M+1 complex** | N complex | M+1 complex |
| bytes (N = 1,048,576) | 8 MiB | 16 MiB | 8 MiB |
| core transform | M-point complex, mixed-radix {5,4,2} | N-point complex FFT | M-point complex |
| work buffers | 2 × M complex (ping-pong) | N complex | internal |
| extra pass | pack fused into stage 0; one O(M) unpack | — | — |
| inverse | from the M+1 coefficients alone | needs both halves | `irfft` |

```
Z[k]      = E[k] + W_N^k · O[k]        k = 0..M       (the M+1 outputs)
Z[N-k]    = conj(Z[k])                                (redundant half, never stored)
E[k], O[k] from the M-point DFT U of u[m] = x[2m] + i·x[2m+1]
```

---

## API

| call | result | numpy equivalent |
|---|---|---|
| `plan = CompactDFT(n)` | plan for length `n`; tables cached per length | — |
| `plan.compact(x)` | `(M+1,) complex128` — `Z[0..M]`, real endpoints | `np.fft.rfft(x)` |
| `plan.forward(x)` | `(N,) complex128` — full mirror-symmetric spectrum | `np.fft.fft(x)` |
| `plan.inverse(z)` | `(N,) float64` — accepts the M+1 compact array **or** a full N spectrum | `np.fft.irfft(z, n=N)` |
| `plan.rfft` / `plan.fft` / `plan.irfft` | aliases of `compact` / `forward` / `inverse` | |
| `supported_lengths(limit)` | sorted list of all supported `N ≤ limit` | — |

Errors are explicit: a wrong length, a complex input, or a length outside the
supported family raises `ValueError` / `TypeError`.

**Threading:** a `CompactDFT` instance owns two mutable work buffers — use one
instance per thread. The read-only factor and twiddle tables are shared through a
module-level cache, so creating a plan for the same `N` again is cheap.

---

## Benchmark

Measured with `python benchmark.py` on a 2-core Intel Xeon VM (4 GB RAM), Python
3.12.3, numpy 2.5.5 (pocketfft), numba 0.68.1, single-threaded. Per-call time,
input in memory, best of 5 timed batches (~40 ms each). Ratios > 1 mean Compact
DFT is faster; **`rfft` is the like-for-like baseline** (both return M+1 complex
coefficients), `fft` is shown to size the "half the output" effect.

| N | np.fft.fft | np.fft.rfft | Compact full | Compact (M+1) | vs fft | vs rfft |
|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5.45 µs | 4.67 µs | 2.38 µs | 2.28 µs | 2.29× | 2.05× |
| 1,000 | 14.32 µs | 9.99 µs | 6.68 µs | 6.32 µs | 2.14× | 1.58× |
| 10,000 | 125.26 µs | 70.12 µs | 65.44 µs | 62.31 µs | 1.91× | 1.13× |
| 100,000 | 1603.80 µs | 895.54 µs | 742.93 µs | 689.89 µs | 2.16× | 1.30× |
| 1,000,000 | 24.44 ms | 12.24 ms | 10.63 ms | 9.90 ms | 2.30× | 1.24× |
| 1,048,576 | 36.13 ms | 13.87 ms | 10.75 ms | 10.04 ms | 3.36× | 1.38× |

Geometric mean over these six sizes: **2.32× faster than `np.fft.fft`, 1.42× faster
than `np.fft.rfft`** (6/6 sizes faster in both comparisons).

`python benchmark.py --all` times every supported length (93 sizes from 2 to
1,048,576). Expect the picture to be systematic: small sizes (≤ 500) win by
2–3.5× because numpy's per-call overhead dominates; factor-5 sizes at scale are
comfortable wins; the mid-size power-of-two band (16k–64k) is the closest race
(ratios 0.9–1.5×, noise-bound — treat near-1 values as ties, as run-to-run noise
on a shared VM is ±10–20 % at individual sizes). The baseline, numpy's pocketfft,
is a highly tuned C++ library, so the realistic envelope is the one measured here:
ahead by ~1.1–1.4× at large sizes and ~2× at small ones, not orders of magnitude.

**Reading the columns:** `Compact full` = `plan.forward(x)` (N complex outputs),
`Compact (M+1)` = `plan.compact(x)` (M+1 complex outputs). `vs fft` = `fft ÷ full`,
`vs rfft` = `rfft ÷ compact`.

---

## Accuracy

`python benchmark.py` checks all **93 supported lengths** (2 … 1,048,576) against
`numpy.fft` on random `uint8` inputs:

| check | worst over all 93 sizes |
|---|---:|
| forward, max pointwise rel error `max‖Z−Znp‖ / max‖Znp‖` | 8.42e-17 |
| compact, max pointwise rel error | 8.19e-17 |
| compact vs `np.fft.rfft` | 7.45e-17 |
| relative L2 error | 2.78e-16 |
| inverse of an arbitrary valid half-spectrum vs `np.fft.irfft` | 8.40e-16 |
| round-trip `max‖inverse(compact(x)) − x‖` | 3.13e-13 |
| Parseval `|Σ|Z|²/N − Σx²| / Σx²` | 2.20e-16 |
| conjugate symmetry `max|Z[k] − conj(Z[N−k])|` | **exact 0.0** (by construction) |

Both transforms are at rounding level. Against a 60-digit mpmath reference
(N = 100, 250, 1,000) the Compact DFT's max relative error is 4.04–4.30e-17 versus
numpy's 2.36–3.78e-17 — same order as one ulp of the sum.

`RESULT: PASS (93/93 sizes)`; the script exits non-zero if any size fails.

---

## How it works

**Lengths.** `N = 2·M` with `M = 2^a·5^b`, peeled in the order 5, 4, 2
(so 4 = 2² is used wherever possible). E.g. `10,000 → M = 5,000 = 5·5·5·5·4·2`,
`1,000,000 → M = 500,000 = 5⁶·4·4·2`, `1,048,576 → M = 2¹⁹`.

**Pipeline** — `x (real, N)` → fused stage 0 → Stockham stages (radix 5·4·2, M
points) → mirror unpack → `Z_half (M+1)`; the inverse reconstructs `x` from
`Z_half` alone through the same engine.

- **Pack fused into stage 0.** The classical half-size pack `u[m] = x[2m] + i·x[2m+1]`
  is never materialised: stage 0's first butterfly reads `x[2t]`, `x[2t+1]`
  straight from the input (works on `uint8` bytes with no conversion pass) and
  writes its output once. This removes one full read+write pass over M complex values.
- **Stockham autosort.** Stage s has radix r ∈ {5,4,2}, block length L and stride
  S = M/(r·L); butterflies are read at `k + r·j·S + m·S` and written to
  `k + (j + m·L)·S`, so no bit-reversal permutation is ever needed. Two M-element
  complex buffers ping-pong.
- **Exact butterflies.** Radix 4 uses ±1 and ±i only (`(x + iy)·(−i) = y − ix`).
  Radix 5 folds conjugate pairs (`a1±a4`, `a2±a3`) with algebraic constants
  `c1 = (√5−1)/4`, `c2 = −(√5+1)/4`, `s1 = sin 72°`, `s2 = sin 144°`.
- **Twiddle-free `j = 0` butterfly** in every stage, and **no modulo** in twiddle
  indexing: at a stage with radix r the twiddle index satisfies `tw1 < M/r`, hence
  `2·tw1, 3·tw1, 4·tw1 < M` — the tables are indexed directly.
- **Twiddle table.** `W_N^k = exp(−2πik/N)` is built once per length by folding k
  into the first octant `[0, N/8]` and unfolding by symmetry. Fold distances are
  kept in floating point (`N/2.0`, `N/4.0`, `N/8.0`) so the table is correct for
  every N, not only multiples of 8; the 0°/45°/90°/180°/270° points are pinned to
  exact IEEE anchors (1, √0.5, −i, −1, +i) and `W[k] == conj(W[N−k])` holds
  bit-for-bit. Over 26 lengths tested the table agrees with `exp(−2πik/N)` to
  ≤ 1.5e-15, with zero asymmetric conjugate pairs.
- **Mirror unpack.** For `k = 1..⌊M/2⌋`:

  ```
  E[k] = ½ (U[k] + conj(U[M−k]))          O[k] = −i/2 (U[k] − conj(U[M−k]))
  Z[k] = E[k] + W_N^k O[k]                Z[N−k] = conj(Z[k])
  Z[M−k] = conj(E[k] − W_N^k O[k])        Z[M+k] = conj(Z[M−k])
  Z[0] = Re U[0] + Im U[0]                Z[M] = Re U[0] − Im U[0]   (both real)
  ```

  `compact()` stops after writing `k = 0..M`; `forward()` fills all N values from
  the same loop.
- **Exact inverse.** Invert the mirror algebra from `Z_half` (recovering `U`),
  run the same forward mixed-radix engine on `conj(U)`, and finish with
  `x[2m] = Re(conj(Urec[m])/M)`, `x[2m+1] = Im(conj(Urec[m])/M)`. No trig is
  evaluated; the same tables and kernels are reused.
- **Kernels** are compiled with numba `@njit(fastmath=True)`, single-threaded.

---

## Supported lengths

`N = 2^(a+1) · 5^b` — **93 lengths up to 1,048,576** (91 up to 1,000,000):
`2, 4, 8, 10, 16, 20, 32, 40, 50, 64, 80, 100, …, 1000000, 1048576`.
Use `supported_lengths(limit)` to enumerate them. Any other length raises
`ValueError` (no silent slow path); zero-padding to a supported length is the
workaround.

---

## Limitations and notes

- **Length family only** — no Bluestein / zero-pad fallback inside the engine.
- **Single-threaded**; a plan instance is not thread-safe (one plan per thread).
- **Numerics:** kernels use `fastmath=True` (FMA / reassociation) and assume finite
  input; NaN/Inf propagation is not IEEE-strict.
- **No GPU / cuFFT numbers here** — all results are double-precision x86-64,
  single-thread.
- **Baseline strength:** numpy's pocketfft is highly tuned; the measured envelope
  is parity-to-1.4× ahead at large sizes and ~2× ahead at small sizes, with the
  exact tilts depending on CPU, numpy build and cache.

---

## Reproducing the numbers

```bash
python benchmark.py                       # 93-size correctness pass + 6-size timing table
python benchmark.py --all                 # time every supported length
python benchmark.py --sizes 100,10000,1000000
python benchmark.py --json results.json   # also save raw numbers
python benchmark.py --help
```

Or in a notebook — paste the full text of `benchmark.py` into a cell and run it (see
"Run in a notebook" above); `benchmark.ipynb` holds that cell ready-made:

```bash
jupyter nbconvert --to notebook --execute --inplace benchmark.ipynb    # headless run of the same cell
```

Exit code is 0 only if every correctness check passes.
