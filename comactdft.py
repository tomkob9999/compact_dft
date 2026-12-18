"""comactdft.py — Compact DFT: a real-input DFT in M+1 complex coefficients.

For a real signal of length N (M = N/2), the DFT is conjugate-symmetric, so only
M+1 complex numbers are non-redundant.  The Compact DFT computes exactly those
M+1 coefficients directly — it never forms the redundant half of the spectrum.

Quick start
-----------
    import numpy as np
    from comactdft import CompactDFT

    plan = CompactDFT(1_000_000)        # plan once per length
    x    = np.random.randint(0, 256, plan.n, dtype=np.uint8)

    Zh   = plan.compact(x)              # (M+1,) complex128 — same object as np.fft.rfft(x)
    Z    = plan.forward(x)              # (N,)   complex128 — same object as np.fft.fft(x)
    xr   = plan.inverse(Zh)             # (N,)   float64    — same object as np.fft.irfft(Zh, n=N)

`plan.rfft / plan.fft / plan.irfft` are aliases for `compact / forward / inverse`.
`x` may be uint8 (bytes are read directly by stage 0 — no conversion pass) or any
real numeric dtype (converted to float64).  `plan.inverse(z)` accepts either the
M+1 compact coefficients or the full N-point spectrum.

Algorithm
---------
    u[m] = x[2m] + i*x[2m+1]            pack: real N-vector -> complex M-vector
    U    = DFT_M(u)                     Stockham mixed-radix {5,4,2} engine on M points
    E[k] = ½ (U[k] + conj(U[M-k]))      even/odd split
    O[k] = -i/2 (U[k] - conj(U[M-k]))
    Z[k] = E[k] + W_N^k O[k]            mirror unpack -> Z[k], Z[N-k] = conj(Z[k])

Stage 0 of the Stockham pipeline is fused with the pack: the first butterfly reads
x[2t], x[2t+1] straight from the input array.  The twiddle table W_N is built once
per length by octant folding with exact IEEE anchors at 0°/45°/90°/180°/270°, and
keeps W[k] == conj(W[N-k]) bit-for-bit.

The inverse inverts the mirror algebra (recovering u from the M+1 coefficients),
runs the same forward engine on conj(u) and finishes with conj(.)/M.  No trig is
evaluated, no extra data beyond N is needed.

Supported lengths: N = 2^(a+1) * 5^b  (equivalently M = N/2 = 2^a * 5^b),
e.g. 2, 4, 8, 10, 16, 20, ..., 1000, 10000, 100000, 1000000, 1048576.
Use `supported_lengths(limit)` to enumerate them.

Threading: a CompactDFT instance owns mutable work buffers — use one instance
per thread.  The read-only factor / twiddle tables are shared through a cache.
"""
from __future__ import annotations

import threading

import numpy as np
from numba import njit

__all__ = ["CompactDFT", "supported_lengths"]

# --------------------------------------------------------------------------- #
# Twiddle table: exp(-2*pi*i*k/N), octant-folded, exact anchors
# --------------------------------------------------------------------------- #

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
