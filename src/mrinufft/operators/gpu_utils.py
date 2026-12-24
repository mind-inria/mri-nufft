"""Utils for GPU."""

import numpy as np
from collections.abc import Callable
from pathlib import Path
from hashlib import md5
from functools import lru_cache, wraps
from mrinufft._array_compat import CUPY_AVAILABLE

if CUPY_AVAILABLE:
    import cupy as cp

    # The kernels below merge the steps between two transforms in a single pass over
    # the memory, which bounds their speed. In particular the normalization comes
    # for free when merged, and costs a pass on its own.

    _coil_multiply_kernel = cp.ElementwiseKernel(
        "T img, T smaps, float64 scale",
        "T out",
        "out = img * smaps * typename T::value_type(scale);",
        "coil_multiply_kernel",
    )

    _residual_kernel = cp.ElementwiseKernel(
        "T obs, float64 scale",
        "T ksp",
        """
        typename T::value_type a = scale;
        ksp = (ksp * a - obs) * a;
        """,
        "residual_kernel",
    )

    _weighted_residual_kernel = cp.ElementwiseKernel(
        "T obs, W density, float64 scale",
        "T ksp",
        """
        typename T::value_type a = scale;
        ksp = (ksp * a - obs) * T(density) * a;
        """,
        "weighted_residual_kernel",
    )

    _coil_combine_kernel = cp.ElementwiseKernel(
        "raw T data, raw T smaps, int64 b, int32 n_t, int64 vol, float64 scale",
        "raw T img",
        """
        long long off = b * vol + i;
        typename T::value_type a = scale;
        for (int t = 0; t < n_t; t++) {
            T d = data[t * vol + i];
            T s = smaps[t * vol + i];
            img[off] += d * T(a * s.real(), -a * s.imag());
        }
        """,
        "coil_combine_kernel",
    )

    # Between the (n_t, n_xy, n) FFT along the last axis and the (n_t * n_k, n_xy)
    # planes sampled in it.
    _gather_planes_kernel = cp.ElementwiseKernel(
        "raw T data, raw int64 bins, raw T weights, int64 n_xy, int64 n_k, int64 n",
        "T planes",
        """
        ptrdiff_t xy = i % n_xy;
        ptrdiff_t k = (i / n_xy) % n_k;
        ptrdiff_t t = (i / n_xy) / n_k;
        planes = data[(t * n_xy + xy) * n + bins[k]] * weights[k];
        """,
        "gather_planes_kernel",
    )

    _scatter_planes_kernel = cp.ElementwiseKernel(
        "raw T planes, raw int64 index, raw T weights, int64 n_xy, int64 n_k, int64 n",
        "T data",
        """
        ptrdiff_t k = index[i % n];
        ptrdiff_t xy = (i / n) % n_xy;
        ptrdiff_t t = (i / n) / n_xy;
        data = k < 0 ? T(0) : planes[(t * n_k + k) * n_xy + xy] * conj(weights[k]);
        """,
        "scatter_planes_kernel",
    )

    # Around the FFTs of size N of the Toeplitz Gram operator, the phases are
    # broadcast along each axis.
    _toeplitz_modulate_kernel = cp.ElementwiseKernel(
        "T image, T phase0, T phase1, T phase2",
        "T modulated",
        "modulated = image * (phase0 * phase1 * phase2);",
        "toeplitz_modulate_kernel",
    )

    _toeplitz_accumulate_kernel = cp.ElementwiseKernel(
        "T modulated, T phase0, T phase1, T phase2, float64 scale",
        "T image",
        """
        image += modulated * conj(phase0 * phase1 * phase2)
                 * typename T::value_type(scale);
        """,
        "toeplitz_accumulate_kernel",
    )

    @lru_cache
    def _hermitian_product_kernel(rank: int):
        """Kernel of the product by a Hermitian matrix at every point, in place.

        Only the upper triangle of the matrix is stored, row by row. The rank has to
        be known at compile time.
        """
        return cp.ElementwiseKernel(
            "raw K upper, int64 size",
            "raw T vectors",
            f"""
            T in[{rank}];
            T out[{rank}];
            for (int row = 0; row < {rank}; row++) {{
                in[row] = vectors[row * size + i];
                out[row] = T(0);
            }}
            ptrdiff_t j = i;
            for (int row = 0; row < {rank}; row++) {{
                out[row] += upper[j] * in[row];
                j += size;
                for (int col = row + 1; col < {rank}; col++, j += size) {{
                    const K value = upper[j];
                    out[row] += value * in[col];
                    out[col] += conj(value * conj(in[row]));
                }}
            }}
            for (int row = 0; row < {rank}; row++)
                vectors[row * size + i] = out[row];
            """,
            f"hermitian_product_{rank}_kernel",
        )


# Load CSS4 colors
# List of CSS colors, as int, encoding #AARRGGBB
# fmt: off
CSS4_COLORS_CODE = [
    15792383, 16444375, 65535, 8388564, 15794175, 16119260, 16770244, 0,
    16772045, 255, 9055202, 10824234, 14596231, 6266528, 8388352, 13789470,
    16744272, 6591981, 16775388, 14423100, 65535, 139, 35723, 12092939,
    11119017, 25600, 11119017, 12433259, 9109643, 5597999, 16747520, 10040012,
    9109504, 15308410, 9419919, 4734347, 3100495, 3100495, 52945, 9699539,
    16716947, 49151, 6908265, 6908265, 2003199, 11674146, 16775920, 2263842,
    16711935, 14474460, 16316671, 16766720, 14329120, 8421504, 32768, 11403055,
    8421504, 15794160, 16738740, 13458524, 4915330, 16777200, 15787660,
    15132410, 16773365, 8190976, 16775885, 11393254, 15761536, 14745599,
    16448210, 13882323, 9498256, 13882323, 16758465, 16752762, 2142890, 8900346,
    7833753, 7833753, 11584734, 16777184, 65280, 3329330, 16445670, 16711935,
    8388608, 6737322, 205, 12211667, 9662683, 3978097, 8087790, 64154, 4772300,
    13047173, 1644912, 16121850, 16770273, 16770229, 16768685, 128, 16643558,
    8421376, 7048739, 16753920, 16729344, 14315734, 15657130, 10025880,
    11529966, 14381203, 16773077, 16767673, 13468991, 16761035, 14524637,
    11591910, 8388736, 6697881, 16711680, 12357519, 4286945, 9127187, 16416882,
    16032864, 3050327, 16774638, 10506797, 12632256, 8900331, 6970061, 7372944,
    7372944, 16775930, 65407, 4620980, 13808780, 32896, 14204888, 16737095,
    4251856, 15631086, 16113331, 16777215, 16119285, 16776960, 10145074,
]
# fmt: on
def nvtx_mark[**P, R](
    color: int = -1,
) -> Callable[[Callable[P, R]], Callable[P, R]]:
    """Decorate to annotate function for profiling."""

    def decorator(func):
        # get litteral arg names
        name = func.__name__
        id_col = md5(func.__name__.encode("utf-8")).hexdigest()
        id_col = int(id_col, 16) % len(CSS4_COLORS_CODE)

        @wraps(func)
        def new_func(*args, **kwargs):
            cp.cuda.nvtx.RangePush(  # ty: ignore[missing-union-attribute]
                name, id_color=CSS4_COLORS_CODE[id_col]
            )
            ret = func(*args, **kwargs)
            cp.cuda.nvtx.RangePop()  # ty: ignore[missing-union-attribute]
            return ret

        return new_func

    return decorator
