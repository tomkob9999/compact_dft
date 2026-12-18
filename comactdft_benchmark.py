#!/usr/bin/env python3
"""benchmark.py — correctness + head-to-head timing for the Compact DFT.

1) Correctness vs numpy.fft on every supported length up to 1,048,576
   (51 sizes): forward, compact, inverse of an arbitrary valid half-spectrum,
   round-trip, conjugate symmetry, Parseval.
2) Head-to-head timing against np.fft.rfft (the like-for-like baseline: M+1
   complex outputs) and np.fft.fft (N complex outputs).

Usage (command line):
    python benchmark.py                  # all-size correctness + quick timing table
    python benchmark.py --all            # timing table over every supported size
    python benchmark.py --sizes 100,10000,1000000
    python benchmark.py --no-check       # timing only
    python benchmark.py --json out.json  # also save the raw numbers
Exit code 0 = all correctness checks passed.

Usage (Jupyter / IPython notebook — no .ipynb file needed):
    Paste the FULL text of this file into ONE notebook cell and run it.
    The file is self-contained: it uses comactdft.py when that is importable,
    otherwise the same CompactDFT engine is embedded below — a fresh Kaggle /
    Colab kernel needs no other file.
    Inside a notebook kernel the script detects IPython, skips argparse (the
    kernel's argv is not ours), runs the 93-size correctness check and the
    quick timing table, and renders the table + a speed-up chart with
    IPython.display.  The results stay in the namespace as `ok`, `worst`,
    `fails`, `rows`, `summary`.  Customise in the next cell, e.g.
        rows, summary = run_benchmark(supported_lengths(MAX_N))   # all 93 sizes
"""
import argparse
import json
import math
import os
import platform
import sys
import threading
import time

import numpy as np

try:
    # Repo layout: the engine lives in its own file (comactdft.py on sys.path).
    from comactdft import CompactDFT, supported_lengths
    ENGINE_SOURCE = "comactdft.py"
except ImportError:
    # Single-file paste (e.g. a fresh Kaggle / Colab cell with no comactdft.py):
    # the same CompactDFT engine is embedded below, so this file is self-contained.
    try:
        from numba import njit
    except ImportError as exc:
        raise ImportError(
            "benchmark.py needs numpy and numba — run  !pip install numba  and re-run") from exc

    ENGINE_SOURCE = "embedded engine (comactdft.py not found on sys.path)"

    def _exact_symmetric_roots_of_unity(N: int, count: int) -> np.ndarray:
        """exp(-2*pi*i*k/N) for k = 0..count-1, octant folded, float fold distances.

        Folding k into [0, N/8] and unfolding by symmetry keeps the table accurate
        for every N (not only multiples of 8).  The 0/45/90/180/270-degree points
        are pinned to exact IEEE values (1, sqrt(0.5), -i, -1, +i), and the mirror is
        built so that W[k] == conj(W[N-k]) holds bit-for-bit.
        """
        k = np.arange(count, dtype=np.int64)
        k_mod = k % N

        in_lower_half = k_mod > (N / 2.0)
        k_half = np.where(in_lower_half, N - k_mod, k_mod).astype(np.float64)

        in_q2 = k_half > (N / 4.0)
        k_quarter = np.where(in_q2, (N / 2.0) - k_half, k_half)

        in_oct2 = k_quarter > (N / 8.0)
        k_oct = np.where(in_oct2, (N / 4.0) - k_quarter, k_quarter)

        theta = (2.0 * np.pi * k_oct) / N
        c = np.cos(theta)
        s = np.sin(theta)

        is_zero = (k_oct == 0)
        c = np.where(is_zero, 1.0, c)
        s = np.where(is_zero, 0.0, s)

        is_45 = (8 * k_oct == N)
        s2_inv = np.sqrt(0.5)
        c = np.where(is_45, s2_inv, c)
        s = np.where(is_45, s2_inv, s)

        c_q, s_q = np.where(in_oct2, s, c), np.where(in_oct2, c, s)
        c_h, s_h = np.where(in_q2, -c_q, c_q), s_q
        re = c_h
        im = np.where(in_lower_half, s_h, -s_h)
        im = np.where((k_mod == 0) | (2 * k_mod == N), 0.0, im)
        return re + 1j * im


    # --------------------------------------------------------------------------- #
    # Plan tables (read-only, cached per length)
    # --------------------------------------------------------------------------- #

    _TABLES: dict = {}
    _TABLES_LOCK = threading.Lock()


    def supported_lengths(limit: int) -> list:
        """Sorted list of all supported lengths N = 2^(a+1) * 5^b with N <= limit."""
        out = set()
        p2 = 1
        while 2 * p2 <= limit:
            v = p2
            while 2 * v <= limit:
                out.add(2 * v)
                v *= 5
            p2 *= 2
        return sorted(out)


    def _build_tables(n: int):
        if n < 2 or n % 2:
            raise ValueError(f"CompactDFT length must be even and >= 2; got N={n}")
        m = n // 2
        rem = m
        factors = []
        for r in (5, 4, 2):          # peel 5 first, then 4 = 2^2, then 2
            while rem % r == 0:
                factors.append(r)
                rem //= r
        if rem != 1:
            near = [s for s in supported_lengths(max(n * 2, 16)) if abs(s - n) <= max(2, n // 8)]
            hint = f" (nearest supported: {near[:6]})" if near else ""
            raise ValueError(
                f"unsupported length N={n}: M=N/2={m} has prime factor {rem}; "
                f"supported lengths are N = 2^(a+1) * 5^b, e.g. 2, 4, 8, 10, ..., 1000, 10000, "
                f"100000, 1000000, 1048576{hint}. Zero-pad to a supported length if needed.")
        factors_arr = np.array(factors, dtype=np.int64)
        w_m = _exact_symmetric_roots_of_unity(m, m)          # M-point twiddles
        w_unpack = _exact_symmetric_roots_of_unity(n, m + 1)  # unpack twiddles W_N^k
        return factors_arr, w_m, w_unpack


    def _tables_for(n: int):
        t = _TABLES.get(n)
        if t is not None:
            return t
        with _TABLES_LOCK:
            t = _TABLES.get(n)
            if t is None:
                t = _build_tables(n)
                _TABLES[n] = t
        return t


    # --------------------------------------------------------------------------- #
    # Compiled kernels (single-threaded numba)
    # --------------------------------------------------------------------------- #

    @njit(fastmath=True)
    def _stage_dispatch(A, B, M, radix, length, next_stride, W_M):
        """One Stockham stage on complex data A -> B.

        length = completed radix digits, next_stride = M/(radix*length).
        Reads butterflies at k + r*j*S + m*S, writes them to k + (j + m*length)*S
        (autosort: no bit-reversal permutation is ever needed).
        """
        c1 = 0.30901699437494745      # (sqrt(5) - 1) / 4
        c2 = -0.8090169943749473      # -(sqrt(5) + 1) / 4
        s1 = 0.9510565162951535       # sin(72 deg)
        s2 = 0.5877852522924731       # sin(144 deg)
        if radix == 2:
            for j in range(length):
                j_out0 = j * next_stride
                j_out1 = (j + length) * next_stride
                if j == 0:                                  # twiddle-free first butterfly
                    for k in range(next_stride):
                        a0 = A[k]
                        a1 = A[k + next_stride]
                        B[k] = a0 + a1
                        B[k + j_out1] = a0 - a1
                else:
                    w = W_M[j * next_stride]
                    j_in0 = 2 * j * next_stride
                    for k in range(next_stride):
                        a0 = A[k + j_in0]
                        a1 = A[k + j_in0 + next_stride] * w
                        B[k + j_out0] = a0 + a1
                        B[k + j_out1] = a0 - a1
        elif radix == 4:
            for j in range(length):
                tw1 = j * next_stride
                base_in = 4 * j * next_stride
                out0 = j * next_stride
                out1 = (j + length) * next_stride
                out2 = (j + 2 * length) * next_stride
                out3 = (j + 3 * length) * next_stride
                if j == 0:
                    for k in range(next_stride):
                        a0 = A[k]
                        a1 = A[k + next_stride]
                        a2 = A[k + 2 * next_stride]
                        a3 = A[k + 3 * next_stride]
                        t0 = a0 + a2
                        t1 = a0 - a2
                        t2 = a1 + a3
                        diff13 = a1 - a3
                        t3 = complex(diff13.imag, -diff13.real)   # (x + iy) * (-i) = y - ix
                        B[k + out0] = t0 + t2
                        B[k + out2] = t0 - t2
                        B[k + out1] = t1 + t3
                        B[k + out3] = t1 - t3
                else:
                    w1 = W_M[tw1]
                    w2 = W_M[2 * tw1]
                    w3 = W_M[3 * tw1]
                    for k in range(next_stride):
                        a0 = A[k + base_in]
                        a1 = A[k + base_in + next_stride] * w1
                        a2 = A[k + base_in + 2 * next_stride] * w2
                        a3 = A[k + base_in + 3 * next_stride] * w3
                        t0 = a0 + a2
                        t1 = a0 - a2
                        t2 = a1 + a3
                        diff13 = a1 - a3
                        t3 = complex(diff13.imag, -diff13.real)
                        B[k + out0] = t0 + t2
                        B[k + out2] = t0 - t2
                        B[k + out1] = t1 + t3
                        B[k + out3] = t1 - t3
        else:  # radix 5
            for j in range(length):
                tw1 = j * next_stride
                base_in = 5 * j * next_stride
                out0 = j * next_stride
                out1 = (j + length) * next_stride
                out2 = (j + 2 * length) * next_stride
                out3 = (j + 3 * length) * next_stride
                out4 = (j + 4 * length) * next_stride
                if j == 0:
                    for k in range(next_stride):
                        a0 = A[k]
                        a1 = A[k + next_stride]
                        a2 = A[k + 2 * next_stride]
                        a3 = A[k + 3 * next_stride]
                        a4 = A[k + 4 * next_stride]
                        s14 = a1 + a4
                        d14 = a1 - a4
                        s23 = a2 + a3
                        d23 = a2 - a3
                        B[k + out0] = a0 + s14 + s23
                        r1 = a0 + c1 * s14 + c2 * s23
                        r2 = a0 + c2 * s14 + c1 * s23
                        i1_raw = s1 * d14 + s2 * d23
                        i2_raw = s2 * d14 - s1 * d23
                        t_i1 = complex(i1_raw.imag, -i1_raw.real)
                        t_i2 = complex(i2_raw.imag, -i2_raw.real)
                        B[k + out1] = r1 + t_i1
                        B[k + out4] = r1 - t_i1
                        B[k + out2] = r2 + t_i2
                        B[k + out3] = r2 - t_i2
                else:
                    w1 = W_M[tw1]
                    w2 = W_M[2 * tw1]
                    w3 = W_M[3 * tw1]
                    w4 = W_M[4 * tw1]
                    for k in range(next_stride):
                        a0 = A[k + base_in]
                        a1 = A[k + base_in + next_stride] * w1
                        a2 = A[k + base_in + 2 * next_stride] * w2
                        a3 = A[k + base_in + 3 * next_stride] * w3
                        a4 = A[k + base_in + 4 * next_stride] * w4
                        s14 = a1 + a4
                        d14 = a1 - a4
                        s23 = a2 + a3
                        d23 = a2 - a3
                        B[k + out0] = a0 + s14 + s23
                        r1 = a0 + c1 * s14 + c2 * s23
                        r2 = a0 + c2 * s14 + c1 * s23
                        i1_raw = s1 * d14 + s2 * d23
                        i2_raw = s2 * d14 - s1 * d23
                        t_i1 = complex(i1_raw.imag, -i1_raw.real)
                        t_i2 = complex(i2_raw.imag, -i2_raw.real)
                        B[k + out1] = r1 + t_i1
                        B[k + out4] = r1 - t_i1
                        B[k + out2] = r2 + t_i2
                        B[k + out3] = r2 - t_i2


    @njit(fastmath=True)
    def _stage0_from_real(x_real, B, S, radix):
        """Stage 0 (length = 1, j = 0, twiddles = 1) fused with the pack.

        Reads x_real directly: a_m = x[2*(k + m*S)] + i*x[2*(k + m*S)+1], so the
        separate M-element pack pass (u[m] = x[2m] + i*x[2m+1]) disappears.
        """
        if radix == 2:
            for k in range(S):
                a0 = complex(float(x_real[2 * k]), float(x_real[2 * k + 1]))
                t1 = k + S
                a1 = complex(float(x_real[2 * t1]), float(x_real[2 * t1 + 1]))
                B[k] = a0 + a1
                B[k + S] = a0 - a1
        elif radix == 4:
            for k in range(S):
                a0 = complex(float(x_real[2 * k]), float(x_real[2 * k + 1]))
                t1 = k + S
                a1 = complex(float(x_real[2 * t1]), float(x_real[2 * t1 + 1]))
                t2 = k + 2 * S
                a2 = complex(float(x_real[2 * t2]), float(x_real[2 * t2 + 1]))
                t3 = k + 3 * S
                a3 = complex(float(x_real[2 * t3]), float(x_real[2 * t3 + 1]))
                t0 = a0 + a2
                t1s = a0 - a2
                t2s = a1 + a3
                diff13 = a1 - a3
                t3c = complex(diff13.imag, -diff13.real)
                B[k] = t0 + t2s
                B[k + 2 * S] = t0 - t2s
                B[k + S] = t1s + t3c
                B[k + 3 * S] = t1s - t3c
        else:  # radix 5
            c1 = 0.30901699437494745
            c2 = -0.8090169943749473
            s1 = 0.9510565162951535
            s2 = 0.5877852522924731
            for k in range(S):
                a0 = complex(float(x_real[2 * k]), float(x_real[2 * k + 1]))
                t1 = k + S
                a1 = complex(float(x_real[2 * t1]), float(x_real[2 * t1 + 1]))
                t2 = k + 2 * S
                a2 = complex(float(x_real[2 * t2]), float(x_real[2 * t2 + 1]))
                t3 = k + 3 * S
                a3 = complex(float(x_real[2 * t3]), float(x_real[2 * t3 + 1]))
                t4 = k + 4 * S
                a4 = complex(float(x_real[2 * t4]), float(x_real[2 * t4 + 1]))
                s14 = a1 + a4
                d14 = a1 - a4
                s23 = a2 + a3
                d23 = a2 - a3
                B[k] = a0 + s14 + s23
                r1 = a0 + c1 * s14 + c2 * s23
                r2 = a0 + c2 * s14 + c1 * s23
                i1_raw = s1 * d14 + s2 * d23
                i2_raw = s2 * d14 - s1 * d23
                t_i1 = complex(i1_raw.imag, -i1_raw.real)
                t_i2 = complex(i2_raw.imag, -i2_raw.real)
                B[k + S] = r1 + t_i1
                B[k + 4 * S] = r1 - t_i1
                B[k + 2 * S] = r2 + t_i2
                B[k + 3 * S] = r2 - t_i2


    @njit(fastmath=True)
    def _fft_mixed_radix(A, B, M, factors, W_M):
        """All Stockham stages on complex data A (used by the inverse path)."""
        stride = M
        length = 1
        for stage in range(len(factors)):
            radix = factors[stage]
            next_stride = stride // radix
            _stage_dispatch(A, B, M, radix, length, next_stride, W_M)
            A, B = B, A
            stride = next_stride
            length *= radix
        return A


    @njit(fastmath=True)
    def _fft_from_real(x_real, u_work, buf_work, M, factors, W_M):
        """Forward engine on a real vector: fused stage 0, then the remaining stages."""
        r0 = factors[0]
        S = M // r0
        _stage0_from_real(x_real, buf_work, S, r0)
        A = buf_work
        B = u_work
        stride = S
        length = r0
        for stage in range(1, len(factors)):
            radix = factors[stage]
            next_stride = stride // radix
            _stage_dispatch(A, B, M, radix, length, next_stride, W_M)
            A, B = B, A
            stride = next_stride
            length *= radix
        return A


    @njit(fastmath=True)
    def _dft_full(x_real, factors, W_M, W_unpack, u_work, buf_work):
        """Full N-point DFT of a real vector (N complex outputs)."""
        N = len(x_real)
        M = N // 2
        if len(factors) > 0:
            U = _fft_from_real(x_real, u_work, buf_work, M, factors, W_M)
        else:                                  # N = 2: M = 1, nothing to transform
            for m in range(M):
                u_work[m] = complex(float(x_real[2 * m]), float(x_real[2 * m + 1]))
            U = u_work
        Z = np.empty(N, dtype=np.complex128)
        u0 = U[0]
        Z[0] = complex(u0.real + u0.imag, 0.0)
        Z[M] = complex(u0.real - u0.imag, 0.0)
        half_M = M // 2
        for k in range(1, half_M + 1):
            uk = U[k]
            umk = U[M - k].conjugate()
            even_k = 0.5 * (uk + umk)
            diff_k = uk - umk
            odd_k = complex(0.5 * diff_k.imag, -0.5 * diff_k.real)
            tw = W_unpack[k] * odd_k
            zk = even_k + tw
            zmk = (even_k - tw).conjugate()
            Z[k] = zk
            Z[N - k] = zk.conjugate()
            Z[M - k] = zmk
            Z[M + k] = zmk.conjugate()
        return Z


    @njit(fastmath=True)
    def _dft_compact(x_real, factors, W_M, W_unpack, u_work, buf_work):
        """Compact DFT: the M+1 non-redundant coefficients Z[0..M] only."""
        N = len(x_real)
        M = N // 2
        if len(factors) > 0:
            U = _fft_from_real(x_real, u_work, buf_work, M, factors, W_M)
        else:
            for m in range(M):
                u_work[m] = complex(float(x_real[2 * m]), float(x_real[2 * m + 1]))
            U = u_work
        Z_half = np.empty(M + 1, dtype=np.complex128)
        u0 = U[0]
        Z_half[0] = complex(u0.real + u0.imag, 0.0)
        Z_half[M] = complex(u0.real - u0.imag, 0.0)
        half_M = M // 2
        for k in range(1, half_M + 1):
            uk = U[k]
            umk = U[M - k].conjugate()
            even_k = 0.5 * (uk + umk)
            diff_k = uk - umk
            odd_k = complex(0.5 * diff_k.imag, -0.5 * diff_k.real)
            tw = W_unpack[k] * odd_k
            Z_half[k] = even_k + tw
            Z_half[M - k] = (even_k - tw).conjugate()
        return Z_half


    @njit(fastmath=True)
    def _idft_from_compact(Z_half, N, factors, W_M, W_unpack, u_work, buf_work):
        """Exact inverse from the M+1 compact coefficients -> real N-vector."""
        M = N // 2
        z0_re = Z_half[0].real
        zm_re = Z_half[M].real
        u_work[0] = complex(0.5 * (z0_re + zm_re), -0.5 * (z0_re - zm_re))
        half_M = M // 2
        for k in range(1, half_M + 1):
            zk = Z_half[k]
            zmk_conj = Z_half[M - k].conjugate()
            even_k = 0.5 * (zk + zmk_conj)
            tw = 0.5 * (zk - zmk_conj)
            odd_k = tw * W_unpack[k].conjugate()
            i_odd_k = complex(-odd_k.imag, odd_k.real)
            uk = even_k + i_odd_k
            umk = (even_k - i_odd_k).conjugate()
            u_work[k] = uk.conjugate()
            u_work[M - k] = umk.conjugate()
        u_rec_conj = _fft_mixed_radix(u_work, buf_work, M, factors, W_M)
        x_rec = np.empty(N, dtype=np.float64)
        inv_M = 1.0 / M
        for m in range(M):
            val = u_rec_conj[m].conjugate() * inv_M
            x_rec[2 * m] = val.real
            x_rec[2 * m + 1] = val.imag
        return x_rec


    # --------------------------------------------------------------------------- #
    # Public class
    # --------------------------------------------------------------------------- #

    class CompactDFT:
        """Plan for the Compact DFT at length N = 2^(a+1) * 5^b.

        Parameters
        ----------
        n : int
            Transform length.  Even, M = n/2 must factor into 2s and 5s.
            The factor/twiddle tables are cached module-wide per length, so
            building a plan for the same N again is cheap.

        Methods
        -------
        compact(x)  -> (M+1,) complex128   Z[0..M]; alias rfft
        forward(x)  -> (N,)   complex128   full spectrum; alias fft
        inverse(z)  -> (N,)   float64      real signal; alias irfft

        Notes
        -----
        An instance keeps two M-element complex work buffers, so it is not
        thread-safe: create one CompactDFT per thread.  Calls on one instance
        are serialised by Python's GIL-free numba kernels only if you use
        separate instances.
        """

        __slots__ = ("n", "m", "_factors", "_w_m", "_w_unpack", "_u", "_buf")

        def __init__(self, n: int):
            n = int(n)
            factors, w_m, w_unpack = _tables_for(n)
            self.n = n
            self.m = n // 2
            self._factors = factors
            self._w_m = w_m
            self._w_unpack = w_unpack
            self._u = np.empty(self.m, dtype=np.complex128)
            self._buf = np.empty(self.m, dtype=np.complex128)

        def __repr__(self) -> str:
            return f"CompactDFT(n={self.n})"

        def __len__(self) -> int:
            return self.n

        # ---- input normalisation -------------------------------------------- #
        def _as_real(self, x):
            a = np.asarray(x)
            if a.ndim != 1 or a.shape[0] != self.n:
                raise ValueError(
                    f"CompactDFT({self.n}) expects a 1-D real array of length {self.n}; "
                    f"got shape {a.shape}")
            if a.dtype == np.float64 and a.flags.c_contiguous:
                return a                       # float64 is read directly
            if a.dtype == np.uint8 and a.flags.c_contiguous:
                return a                       # bytes are read directly by stage 0
            if a.dtype.kind == "c":
                raise TypeError("CompactDFT input must be real; got a complex array")
            return np.ascontiguousarray(a, dtype=np.float64)

        # ---- transforms ------------------------------------------------------ #
        def compact(self, x):
            """Compact spectrum Z[0..M] ((M+1,) complex128); same object as np.fft.rfft(x)."""
            x = self._as_real(x)
            return _dft_compact(x, self._factors, self._w_m, self._w_unpack,
                                self._u, self._buf)

        def forward(self, x):
            """Full N-point spectrum ((N,) complex128); same object as np.fft.fft(x)."""
            x = self._as_real(x)
            return _dft_full(x, self._factors, self._w_m, self._w_unpack,
                             self._u, self._buf)

        def inverse(self, z):
            """Real signal ((N,) float64) from M+1 compact coefficients (or a full N spectrum)."""
            a = np.asarray(z)
            if a.ndim != 1 or a.shape[0] not in (self.m + 1, self.n):
                raise ValueError(
                    f"CompactDFT({self.n}).inverse expects M+1={self.m + 1} compact "
                    f"coefficients or {self.n} full ones; got shape {a.shape}")
            if a.shape[0] == self.n:
                a = a[: self.m + 1]
            if not a.flags.c_contiguous or a.dtype != np.complex128:
                a = np.ascontiguousarray(a, dtype=np.complex128)
            return _idft_from_compact(a, self.n, self._factors, self._w_m,
                                      self._w_unpack, self._u, self._buf)

        # numpy-style aliases
        rfft = compact
        fft = forward
        irfft = inverse
        ifft = inverse

MAX_N = 1_048_576
QUICK_SIZES = (100, 1_000, 10_000, 100_000, 1_000_000, 1_048_576)


def _fmt(v: float) -> str:
    return "%.2e" % v


def _in_notebook() -> bool:
    """True when this file is executing inside a Jupyter / IPython kernel."""
    if "IPython" not in sys.modules:        # plain `python benchmark.py`
        return False
    try:
        from IPython import get_ipython
        shell = get_ipython()
    except Exception:
        return False
    if shell is None:
        return False
    return ("google.colab" in sys.modules or
            type(shell).__name__ in ("ZMQInteractiveShell", "Shell",
                                     "TerminalInteractiveShell"))


# --------------------------------------------------------------------------- #
# Correctness
# --------------------------------------------------------------------------- #

def check_correctness(sizes):
    """Compare CompactDFT against numpy.fft on the given lengths.

    Returns (ok, summary dict, list of failures).
    """
    rng = np.random.default_rng(20261217)
    worst = dict(rel_full=0.0, rel_compact=0.0, rel_rfft=0.0, rel_l2=0.0,
                 inv_rel=0.0, roundtrip_abs=0.0, symmetry=0.0, parseval=0.0)
    fails = []

    print("== Correctness vs numpy.fft: %d sizes ==" % len(sizes))
    for N in sizes:
        plan = CompactDFT(N)
        x = rng.integers(0, 256, N, dtype=np.uint8)        # bytes in, no conversion
        xf = x.astype(np.float64)
        Z = plan.forward(x)
        Zh = plan.compact(x)
        ref = np.fft.fft(xf)
        ref_half = ref[: N // 2 + 1]
        scale = float(np.max(np.abs(ref))) or 1.0

        rel_full = float(np.max(np.abs(Z - ref))) / scale
        rel_compact = float(np.max(np.abs(Zh - ref_half))) / scale
        rel_rfft = float(np.max(np.abs(Zh - np.fft.rfft(xf)))) / scale
        rel_l2 = float(np.linalg.norm(Zh - ref_half) / np.linalg.norm(ref_half))
        symmetry = float(np.max(np.abs(Z[1:] - np.conj(Z[N - 1: 0: -1]))))

        # inverse of the forward result: round-trip
        xr = plan.inverse(Zh)
        roundtrip_abs = float(np.max(np.abs(xr - xf)))

        # inverse of an arbitrary valid half-spectrum (real endpoints), vs numpy
        h = rng.standard_normal(N // 2 + 1) + 1j * rng.standard_normal(N // 2 + 1)
        h[0] = h[0].real
        h[-1] = h[-1].real
        xi = plan.inverse(h)
        xi_ref = np.fft.irfft(h, n=N)
        inv_rel = float(np.max(np.abs(xi - xi_ref)) /
                        (float(np.max(np.abs(xi_ref))) or 1.0))

        # Parseval over the compact spectrum: |Z0|^2 + |ZM|^2 + 2*sum_{k=1..M-1} |Zk|^2
        energy = float(abs(Zh[0]) ** 2 + abs(Zh[-1]) ** 2 +
                       2.0 * np.sum(np.abs(Zh[1:-1]) ** 2))
        parseval = abs(energy / N - float(np.sum(xf * xf))) / float(np.sum(xf * xf))

        ok = (rel_full < 1e-12 and rel_compact < 1e-12 and rel_l2 < 1e-12
              and inv_rel < 1e-12 and roundtrip_abs < 1e-8
              and symmetry == 0.0 and parseval < 1e-12)
        if not ok:
            fails.append(dict(N=N, rel_full=rel_full, rel_compact=rel_compact,
                              rel_l2=rel_l2, inv_rel=inv_rel,
                              roundtrip_abs=roundtrip_abs, symmetry=symmetry,
                              parseval=parseval))
        for key, val in (("rel_full", rel_full), ("rel_compact", rel_compact),
                         ("rel_rfft", rel_rfft), ("rel_l2", rel_l2),
                         ("inv_rel", inv_rel), ("roundtrip_abs", roundtrip_abs),
                         ("symmetry", symmetry), ("parseval", parseval)):
            worst[key] = max(worst[key], val)

    print("  worst rel error   full=%s  compact=%s  vs rfft=%s  relL2=%s"
          % (_fmt(worst["rel_full"]), _fmt(worst["rel_compact"]),
             _fmt(worst["rel_rfft"]), _fmt(worst["rel_l2"])))
    print("  worst inverse rel (arbitrary half-spectrum) = %s" % _fmt(worst["inv_rel"]))
    print("  worst round-trip abs = %s   worst Parseval = %s   conjugate symmetry = %s"
          % (_fmt(worst["roundtrip_abs"]), _fmt(worst["parseval"]),
             "exact (0.0)" if worst["symmetry"] == 0.0 else _fmt(worst["symmetry"])))
    print("  RESULT:", "PASS (%d/%d sizes)" % (len(sizes), len(sizes)) if not fails
          else "FAIL: %s" % fails[:3])
    return (not fails), worst, fails


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #

def time_us(fn, repeats=5, min_time=0.04):
    """Best-of-repeats mean per-call time in microseconds (adaptive batch size)."""
    fn()
    t0 = time.perf_counter()
    fn()
    dt = time.perf_counter() - t0
    iters = 1 if dt >= min_time else max(1, int(min_time / max(dt, 1e-9)) + 1)
    best = float("inf")
    for _ in range(repeats):
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        best = min(best, (time.perf_counter() - t0) / iters)
    return best * 1e6


def run_benchmark(sizes, repeats=5, min_time=0.04):
    """Time CompactDFT against numpy.fft; returns a list of rows."""
    rng = np.random.default_rng(1)
    rows = []
    print("\n== Head-to-head timing (us per call, best of %d, input in memory) ==" % repeats)
    print("ratios > 1 mean Compact DFT is faster; 'vs rfft' is the like-for-like comparison")
    for N in sizes:
        plan = CompactDFT(N)
        x = rng.integers(0, 256, N, dtype=np.uint8)
        xf = x.astype(np.float64)

        t_fft = time_us(lambda: np.fft.fft(xf), repeats, min_time)
        t_rfft = time_us(lambda: np.fft.rfft(xf), repeats, min_time)
        t_full = time_us(lambda: plan.forward(x), repeats, min_time)
        t_comp = time_us(lambda: plan.compact(x), repeats, min_time)

        row = dict(N=N, np_fft_us=t_fft, np_rfft_us=t_rfft,
                   full_us=t_full, compact_us=t_comp,
                   speedup_vs_fft=t_fft / t_full, speedup_vs_rfft=t_rfft / t_comp)
        rows.append(row)
        print("N = %-9d | np.fft.fft %11.2f us | np.fft.rfft %11.2f us | "
              "full %10.2f us | compact %10.2f us | %.2fx vs fft | %.2fx vs rfft"
              % (N, t_fft, t_rfft, t_full, t_comp,
                 row["speedup_vs_fft"], row["speedup_vs_rfft"]))

    g_fft = math.exp(sum(math.log(r["speedup_vs_fft"]) for r in rows) / len(rows))
    g_rfft = math.exp(sum(math.log(r["speedup_vs_rfft"]) for r in rows) / len(rows))
    wins_fft = sum(r["speedup_vs_fft"] > 1.0 for r in rows)
    wins_rfft = sum(r["speedup_vs_rfft"] > 1.0 for r in rows)
    summary = dict(geomean_vs_fft=g_fft, geomean_vs_rfft=g_rfft,
                   wins_vs_fft=wins_fft, wins_vs_rfft=wins_rfft, n_sizes=len(rows))
    if _in_notebook():
        _display_table(rows, summary)      # rendered Markdown table
    else:
        print("-" * 118)
        print("geometric mean speed-up: %.2fx vs np.fft.fft (%d/%d sizes faster) | "
              "%.2fx vs np.fft.rfft (%d/%d sizes faster)"
              % (g_fft, wins_fft, len(rows), g_rfft, wins_rfft, len(rows)))
    return rows, summary


# --------------------------------------------------------------------------- #
# Notebook rendering (IPython.display; used only when running in a notebook)
# --------------------------------------------------------------------------- #

def _display_table(rows, summary):
    """Render the timing rows as a Markdown table (with a plain-text fallback)."""
    try:
        from IPython.display import Markdown, display
    except Exception:                      # no IPython -> plain text
        print("geometric mean speed-up: %.2fx vs np.fft.fft | %.2fx vs np.fft.rfft"
              % (summary["geomean_vs_fft"], summary["geomean_vs_rfft"]))
        return

    def t(us):
        return "%.2f ms" % (us / 1000) if us >= 1000 else "%.2f µs" % us

    head = ("| N | np.fft.fft | np.fft.rfft | Compact full | Compact (M+1) | vs fft | vs rfft |\n"
            "|---:|---:|---:|---:|---:|---:|---:|")
    body = ["| %s | %s | %s | %s | %s | **%.2f×** | **%.2f×** |"
            % (format(r["N"], ","), t(r["np_fft_us"]), t(r["np_rfft_us"]),
               t(r["full_us"]), t(r["compact_us"]),
               r["speedup_vs_fft"], r["speedup_vs_rfft"]) for r in rows]
    cap = ("**geometric mean speed-up:** %.2f× vs `np.fft.fft` (%d/%d sizes faster) · "
           "%.2f× vs `np.fft.rfft` (%d/%d sizes faster) — ratios > 1 mean the Compact DFT is "
           "faster; `vs rfft` is the like-for-like comparison (both return M+1 complex coefficients)."
           % (summary["geomean_vs_fft"], summary["wins_vs_fft"], summary["n_sizes"],
              summary["geomean_vs_rfft"], summary["wins_vs_rfft"], summary["n_sizes"]))
    display(Markdown(head + "\n" + "\n".join(body) + "\n\n" + cap))


def _plot_speedups(rows, summary):
    """Speed-up bar chart for the notebook (silently skipped if matplotlib is missing)."""
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return

    pos = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8.2, 3.6))
    ax.bar(pos - 0.2, [r["speedup_vs_fft"] for r in rows], width=0.4,
           label="vs np.fft.fft  (N complex outputs)", color="#9fb3c8")
    ax.bar(pos + 0.2, [r["speedup_vs_rfft"] for r in rows], width=0.4,
           label="vs np.fft.rfft (M+1 outputs, like-for-like)", color="#2f6f9f")
    ax.axhline(1.0, color="black", linewidth=1, linestyle="--")
    ax.text(len(rows) - 0.45, 1.03, "parity", ha="right", fontsize=8)
    ax.set_xticks(pos)
    ax.set_xticklabels([format(r["N"], ",") for r in rows])
    ax.set_xlabel("N")
    ax.set_ylabel("speed-up  (numpy time ÷ Compact DFT time)")
    ax.set_title("Compact DFT vs numpy.fft — per-call speed-up (best-of-repeats)")
    ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    try:
        fig.savefig("benchmark_speedup.png", dpi=130)
    except Exception:
        pass
    plt.show()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def _parse_sizes(text):
    return [int(s) for s in text.replace(" ", "").split(",") if s]


def main(argv=None):
    if argv is None and _in_notebook():
        argv = []                          # kernel argv (ipykernel_launcher -f ...) is not ours
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sizes", type=str, default=None,
                    help="comma-separated lengths to time (default: %s)" % ",".join(map(str, QUICK_SIZES)))
    ap.add_argument("--all", action="store_true",
                    help="time every supported length up to %d" % MAX_N)
    ap.add_argument("--no-check", action="store_true", help="skip the correctness pass")
    ap.add_argument("--repeats", type=int, default=5, help="timed batches per size (default 5)")
    ap.add_argument("--min-time", type=float, default=0.04,
                    help="seconds per timed batch (default 0.04)")
    ap.add_argument("--json", type=str, default=None, help="write raw results to this JSON file")
    args = ap.parse_args(argv)

    all_sizes = supported_lengths(MAX_N)
    check_sizes = all_sizes

    if args.all:
        bench_sizes = all_sizes
    elif args.sizes:
        bench_sizes = _parse_sizes(args.sizes)
    else:
        bench_sizes = list(QUICK_SIZES)
    bad = [n for n in bench_sizes if n not in all_sizes]
    if bad:
        ap.error("unsupported length(s) %s — supported are N = 2^(a+1)*5^b, e.g. %s"
                 % (bad, all_sizes[:8]))

    print("Compact DFT benchmark | Python %s | numpy %s | %s | %d logical CPUs"
          % (platform.python_version(), np.__version__,
             platform.processor() or platform.machine(), os.cpu_count()))
    print("engine :", ENGINE_SOURCE)
    print("supported lengths up to %d: %d (%d ... %d)"
          % (MAX_N, len(all_sizes), all_sizes[0], all_sizes[-1]))

    ok, worst, fails = (True, {}, [])
    if not args.no_check:
        ok, worst, fails = check_correctness(check_sizes)

    rows, summary = run_benchmark(bench_sizes, repeats=args.repeats, min_time=args.min_time)

    print("\nOVERALL:", "ALL CHECKS PASSED" if ok else "CORRECTNESS FAILURES — see above")

    if args.json:
        with open(args.json, "w") as fh:
            json.dump(dict(
                environment=dict(python=platform.python_version(), numpy=np.__version__,
                                 machine=platform.machine()),
                correctness=dict(passed=ok, worst=worst, failures=fails,
                                 sizes_checked=len(check_sizes)),
                benchmark=rows, summary=summary), fh, indent=2)
        print("saved:", args.json)

    return 0 if ok else 1


def notebook_run():
    """What runs when this file is pasted into a Jupyter / IPython cell.

    Full correctness pass (all supported lengths) + the quick timing table,
    rendered as Markdown with a chart.  The results are left in the namespace as
    `ok`, `worst`, `fails`, `rows`, `summary` (just run the next cell to use them).
    """
    global ok, worst, fails, rows, summary
    print("Compact DFT benchmark — notebook run | Python %s | numpy %s | %d logical CPUs"
          % (platform.python_version(), np.__version__, os.cpu_count()))
    print("engine :", ENGINE_SOURCE)
    all_sizes = supported_lengths(MAX_N)
    print("supported lengths up to %d: %d (%d ... %d)"
          % (MAX_N, len(all_sizes), all_sizes[0], all_sizes[-1]))

    ok, worst, fails = check_correctness(all_sizes)
    print()
    rows, summary = run_benchmark(list(QUICK_SIZES), repeats=5, min_time=0.04)
    _plot_speedups(rows, summary)
    print()
    print("OVERALL:", "ALL CHECKS PASSED" if ok else "CORRECTNESS FAILURES — see above")
    print("Tip: `rows` / `summary` hold the timing numbers; "
          "run_benchmark(supported_lengths(MAX_N)) times all %d sizes." % len(all_sizes))


if __name__ == "__main__":
    if _in_notebook():
        notebook_run()                     # pasted into a notebook cell: no argparse, no sys.exit
    else:
        sys.exit(main())
