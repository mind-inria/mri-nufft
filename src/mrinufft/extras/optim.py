"""Implements Optimization algorithms.

.. autoregistry :: optimizer
"""

from __future__ import annotations
from typing import TYPE_CHECKING, Any, Protocol
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from tqdm.auto import tqdm

from mrinufft._array_compat import (
    CUPY_AVAILABLE,
    ArrayT,
    get_array_module,
    with_numpy_cupy,
)
from mrinufft._utils import MethodRegister, _progressbar

if TYPE_CHECKING:
    from mrinufft.operators.base import FourierOperatorBase

_optim_docs = dict(
    base_params=r"""
nufft: FourierOperatorBase
    The NUFFT operator representing the forward model.
kspace_data: NDArray
    The right-hand side vector. Shape is typically ``(n_batchs,
    n_coils, n_samples)``.
damp: float, optional
    Damping (regularization) parameter. Default is 0.0 (no regularization).
x0: NDArray or None, optional
    Damping vector. If None, uses zero. Shape is typically ``(n_batchs, n_coils or 1,
    *nufft.shape)``.
x_init: NDArray or None, optional
    Initial guess vector. If ommitted, default to x0. Must have same shape as x0.
callback: Callable, optional
    If provided, a callback function will be called at the end of each
    iteration with the current estimate. It should have the following signature
    ``callback(operator, kspace_data, damp, x0)``
max_iter: int, optional
    Maximum number of iterations. Default is 100.
progressbar: bool, optional
    If True (default) display a progress bar to track iterations.
""",
    returns="""
Returns
-------
NDArray:
    Solution vector with shape ``(n_batchs, n_coils or 1, *nufft.shape)``, dtype and
    device matching input.
""",
)


class OptimMethod(Protocol):
    """Signature shared by the least-squares solvers.

    The callback results are returned alongside the solution when there are any.
    """

    def __call__(
        self,
        operator: FourierOperatorBase,
        kspace_data: ArrayT,
        *args: Any,
        **kwargs: Any,
    ) -> ArrayT | tuple[ArrayT, list[Any]]:
        """Solve the least-squares problem ``operator(x) = kspace_data``."""
        ...


register_optim = MethodRegister[OptimMethod]("optimizer", _optim_docs)
get_optimizer = register_optim.make_getter()


def _norm_batched_np(x: NDArray) -> NDArray:
    return np.sqrt(np.sum(abs(x) ** 2, axis=tuple(range(1, x.ndim))))


if CUPY_AVAILABLE:
    import cupy as cp
    from cupy import cublas

    def _norm_batched_cp(x: NDArray) -> NDArray:
        # Not cp.linalg.norm(..., axis=-1): it reduces each batch with a single block
        # of threads, which is up to 30 times slower on large volumes.
        norms = cp.empty(x.shape[0], dtype=x.real.dtype)
        # cublas.nrm2 ignores the strides of its input.
        x = cp.ascontiguousarray(x.reshape(x.shape[0], -1))
        for i, batch in enumerate(x):
            cublas.nrm2(batch, out=norms[i])
        return norms


def _norm_batched_host(x: NDArray) -> NDArray:
    """Norm of each batch, in the host memory.

    The solvers do many operations on these few values. On the GPU, each would launch
    a kernel, and each test would wait for it.
    """
    if get_array_module(x).__name__ == "cupy":
        return cp.asnumpy(_norm_batched_cp(x))
    return _norm_batched_np(x)


def _bc_left(x, y, active=None):
    """Broadcast x to y shape and device, starting from first axis.

    Usefull for applying batch-wise scaling factors. as regular numpy
    broadcasting start from the last axis.

    Parameters
    ----------
    x : NDArray
        Array to broadcast.
    y : NDArray
        Target array.
    active : NDArray, optional
        Mask of the batches that x describes. The other batches of the scaled vector
        must be zero: their factor is arbitrary.

    Returns
    -------
    NDArray
        Broadcasted array.
    """
    if x.size == 1:
        return x.item()  # no transfer to the GPU
    if active is not None:
        factors = np.ones(active.shape, dtype=x.dtype)
        factors[active] = x
        x = factors
    return get_array_module(y).asarray(x.reshape(x.shape + (1,) * (y.ndim - x.ndim)))


@with_numpy_cupy
def loss_l2_reg(
    image: NDArray,
    operator: FourierOperatorBase,
    kspace_data: NDArray,
    damp: float = 0.0,
    x0: NDArray | None = None,
):
    r"""
    Compute the regularized least squares loss for MRI reconstruction.

    Computes the loss :math:`\|A x - y\|_2^2 + \gamma^2 \|x - x_0\|_2^2`

    where A is the measurement operator, x is the current image estimate, y is
    the acquired k-space data, damp (:math:`\gamma`) is a regularization
    parameter, and :math:`x_0` is an initial guess.

    Parameters
    ----------
    image : NDArray
        Current image estimate. Shape and dtype must be compatible with the operator.
    operator : FourierOperatorBase
        The NUFFT (non-uniform FFT) operator used for forward modeling.
    kspace_data : NDArray
        Measured k-space data. Shape must match the output of the operator.op(image).
    damp : float or None, optional
        Regularization parameter (default=None). If None, no regularization is applied.
    x0 : NDArray or None, optional
        Reference image for regularization (default=None).

    Returns
    -------
    norm_res : float or NDArray
        The computed L2 regularized least squares loss value(s).
        If batched, shape = (n_batchs,).

    Notes
    -----
    - Batch dimension is preserved if present.
    - This function can be used as a callback in cg or lsqr method to keep track
      of the convergence.
    """
    xp = get_array_module(image)
    norm_batched = _norm_batched_cp if xp.__name__ == "cupy" else _norm_batched_np
    residual = operator.op(image).reshape(operator.ksp_full_shape)
    residual -= kspace_data.reshape(operator.ksp_full_shape)
    residual.reshape(operator.n_batchs, -1)
    norm_res = norm_batched(residual).squeeze()

    if (isinstance(damp, int | float | np.generic | xp.generic) and damp != 0.0) or (
        isinstance(damp, xp.ndarray) and xp.any(damp)
    ):
        image_ = image.reshape(operator.img_full_shape)
        if x0 is not None:
            image_ = image_ - x0.reshape(operator.img_full_shape)
        norm_damp = (
            damp**2 * norm_batched(image_.reshape(operator.n_batchs, -1))
        ).squeeze()
        norm_res += norm_damp
    return norm_res


def _scaled_dcp(operator: FourierOperatorBase, kspace_data: NDArray):
    """
    Compute a scaled Density compensated adjoint.

    Parameters
    ----------
    operator : FourierOperatorBase
        The NUFFT (non-uniform FFT) operator used for forward modeling.
    kspace_data : NDArray
        Measured k-space data. Shape must match the output of the operator.op(image).
    """
    xp = get_array_module(kspace_data)
    x_init = operator.adj_op(kspace_data)
    y = operator.op(x_init)
    return x_init * xp.linalg.norm(kspace_data) / xp.linalg.norm(y)


@with_numpy_cupy
def loss_l2_AHreg(
    image: NDArray,
    operator: FourierOperatorBase,
    kspace_data: NDArray,
    *args,
    **kwargs,
):
    """
    Compute the norm of the residual in the image domain.

    Parameters
    ----------
    image : NDArray
        Current image estimate. Shape and dtype must be compatible with the operator.
    operator : FourierOperatorBase
        The NUFFT (non-uniform FFT) operator used for forward modeling.
    kspace_data : NDArray
        Measured k-space data. Shape must match the output of the operator.op(image).

    Returns
    -------
    norm_res : float or NDArray
        The computed L2 regularized least squares loss value(s).
        If batched, shape = (n_batchs,).

    Notes
    -----
    - Batch dimension is preserved if present.
    - This function can be used as a callback in cg or lsqr method to keep track
      of the convergence.

    """
    xp = get_array_module(image)
    norm_batched = _norm_batched_cp if xp.__name__ == "cupy" else _norm_batched_np

    residual = operator.op(image).reshape(operator.ksp_full_shape)
    residual -= kspace_data.reshape(operator.ksp_full_shape)
    img_residual = operator.adj_op(residual).reshape(operator.img_full_shape)
    img_residual.reshape(operator.n_batchs, -1)
    norm_res = norm_batched(img_residual).squeeze()

    return norm_res


def _sym_ortho(
    a: float | NDArray, b: float | NDArray
) -> tuple[float | NDArray, float | NDArray, float | NDArray]:
    """
    Stable implementation of Givens rotation.

    Notes
    -----
    The routine 'SymOrtho' was added for numerical stability. This is
    recommended by S.-C. Choi in [1]_.  It removes the unpleasant potential of
    ``1/eps`` in some important places (see, for example text following
    "Compute the next plane rotation Qk" in minres.py).

    References
    ----------
    .. [1] S.-C. Choi, "Iterative Methods for Singular Linear Equations
           and Least-Squares Problems", Dissertation,
           http://www.stanford.edu/group/SOL/dissertations/sou-cheng-choi-thesis.pdf

    """
    xp = get_array_module(a)
    if xp.any(b == 0):
        return xp.sign(a), 0, xp.abs(a)
    elif xp.any(a == 0):
        return 0, xp.sign(b), xp.abs(b)
    elif xp.any(xp.abs(b) > xp.abs(a)):
        tau = a / b
        s = xp.sign(b) / xp.sqrt(1 + tau * tau)
        c = s * tau
        r = b / s
    else:
        tau = b / a
        c = xp.sign(a) / xp.sqrt(1 + tau * tau)
        s = c * tau
        r = a / c
    return c, s, r


@register_optim
@with_numpy_cupy
def lsqr(
    operator: FourierOperatorBase,
    kspace_data: NDArray,
    damp: float = 0.0,
    atol: float = 1e-6,
    btol: float = 1e-6,
    conlim: float = 1e8,
    max_iter: int = 100,
    x0: NDArray | None = None,
    x_init: NDArray | None = None,
    callback: Callable | None = None,
    progressbar: bool | tqdm = True,
):
    r"""
    Solve a regularized linear least-squares problem with the LSQR algorithm [1]_.

    This implementation follows the numerically stable formulation described in
    [2]_ and is adapted from the SciPy implementation [3]_.

    Solves problems of the form

    .. math::

        \arg\min \|A x - b\|_2^2 + \gamma^2 \|x - x0\|_2^2

    Stop iterating if:

    - numerical convergence is reached:
      :math:`\|Ax-b\| \leq atol \|A\| * \|x\| + btol * \|b\|`
    - estimation of the conditioning of the problem diverge: ``cond(A)>=conlim``
    - Maximum number of iteration reached.

    Parameters
    ----------
    ${base_params}

    atol : float, optional
        Stopping tolerance on the absolute error. Default is 1e-6.
    btol : float, optional
        Stopping tolerance on the relative error. Default is 1e-6.
    conlim : float, optional
        Limit on condition number. Iteration stops if condition exceeds this
        value. Default is 1e8.

    ${returns}

    References
    ----------
    Paige, C. C., & Saunders, M. A. (1982). LSQR: An algorithm for sparse
    linear equations and sparse least squares. ACM Transactions on Mathematical
    Software, 8(1), 43-71.

    S.-C. Choi, "Iterative Methods for Singular Linear Equations and
    Least-Squares Problems", Dissertation,
    http://www.stanford.edu/group/SOL/dissertations/sou-cheng-choi-thesis.pdf

    https://github.com/scipy/scipy/blob/v1.16.2/scipy/sparse/linalg/_isolve/lsqr.py
    """
    xp = get_array_module(kspace_data)
    old_density = None
    if operator.uses_density:
        if x_init is None:
            x_init = _scaled_dcp(operator, kspace_data)
        old_density = operator.density
        operator.density = None
    norm_batched = _norm_batched_host
    ctol = 0
    if conlim > 0:
        ctol = 1 / conlim

    eps = np.finfo(kspace_data.dtype).eps

    kspace_data = kspace_data.reshape(operator.ksp_full_shape)
    if kspace_data.ndim > 1:
        kspace_data.squeeze()

    u = kspace_data.copy()
    bnorm = norm_batched(u)

    warm_start = x_init is not None or x0 is not None
    if x_init is None:
        if x0 is None:
            x_init = xp.zeros(operator.img_full_shape, dtype=operator.cpx_dtype)
        else:
            x0 = x0.reshape(operator.img_full_shape)
            x_init = xp.copy(x0).reshape(operator.img_full_shape)
    else:
        x_init = x_init.reshape(operator.img_full_shape).copy()
    x = x_init

    beta = bnorm.copy()

    if warm_start:
        # The iterations below accumulate on top of ``x_init``, so they must be
        # driven by the residual of the warm start rather than by ``b``.
        u -= operator.op(x).reshape(operator.ksp_full_shape)
        beta = norm_batched(u)

    u /= _bc_left(np.where(beta == 0, 1, beta), u)
    v = operator.adj_op(u).reshape(operator.img_full_shape)
    alpha = norm_batched(v)

    # The initial guess is already a solution for the other batches: their vectors stay
    # at zero, and the scalars below only describe the active ones.
    active = (alpha * beta) != 0
    if not np.any(active):
        if old_density is not None:
            operator.density = old_density
        return operator._safe_squeeze(x)
    if not np.all(active):
        u[xp.asarray(~active)] = 0
        v[xp.asarray(~active)] = 0
    alpha, beta, bnorm = alpha[active], beta[active], bnorm[active]
    v /= _bc_left(alpha, v, active)
    w = xp.copy(v)

    rhobar = alpha
    phibar = rnorm = beta
    arnorm = alpha * beta

    ddnorm = res2 = xnorm = xxnorm = z = anorm = acond = 0.0
    dampsq = damp**2

    cs2 = -1
    sn2 = 0.0
    istop = 0
    callback_returns = []
    progressbar = _progressbar(progressbar, max_iter)
    for _ in range(max_iter):
        u *= -_bc_left(alpha, u, active)
        u += operator.op(v).reshape(operator.ksp_full_shape)
        beta = norm_batched(u)[active]

        if np.all(beta) > 0:
            u /= _bc_left(beta, u, active)
            anorm = np.sqrt(anorm**2 + alpha**2 + beta**2 + dampsq)
            v *= -_bc_left(beta, v, active)
            v += operator.adj_op(u).reshape(operator.img_full_shape)
            alpha = norm_batched(v)[active]
            if np.all(alpha) > 0:
                v /= _bc_left(alpha, v, active)
        if damp:
            rhobar1 = np.sqrt(rhobar**2 + dampsq)
            cs1 = rhobar / rhobar1
            sn1 = damp / rhobar1
            psi = sn1 * phibar
            phibar = cs1 * phibar
        else:
            rhobar1 = rhobar
            psi = 0.0
        # use a plane rotation to eliminate the subdiagonal element (beta)
        # of the lower-bidiagonal matrix, giving an upper-bidiagonal matrix.
        cs, sn, rho = _sym_ortho(rhobar1, beta)

        theta = sn * alpha
        rhobar = -cs * alpha
        phi = cs * phibar
        phibar = sn * phibar
        tau = sn * phi
        t1 = phi / rho
        t2 = -theta / rho
        dk = w / _bc_left(rho, w, active)

        # update x and w
        x += _bc_left(t1, w, active) * w
        w *= _bc_left(t2, w, active)
        w += v

        ddnorm += norm_batched(dk)[active] ** 2

        # Use a plane rotation on the right to eliminate the
        # super-diagonal element (theta) of the upper-bidiagonal matrix.
        # Then use the result to estimate norm(x).
        delta = sn2 * rho
        gambar = -cs2 * rho
        rhs = phi - delta * z
        zbar = rhs / gambar
        xnorm = np.sqrt(xxnorm + zbar**2)
        gamma = np.sqrt(gambar**2 + theta**2)
        cs2 = gambar / gamma
        sn2 = theta / gamma
        z = rhs / gamma
        xxnorm += z**2

        # Test for convergence.
        # First, estimate the condition of the matrix  Abar,
        # and the norms of  rbar  and  Abar'rbar.
        acond = anorm * np.sqrt(ddnorm)
        res1 = phibar**2
        res2 += psi**2
        rnorm = np.sqrt(res1 + res2)
        arnorm = alpha * np.abs(tau)

        # Now use these norms to estimate certain other quantities,
        # some of which will be small near a solution.
        test1 = rnorm / bnorm
        test2 = arnorm / (anorm * rnorm + eps)
        test3 = 1 / (acond + eps)
        t1 = test1 / (1 + anorm * xnorm / bnorm)
        rtol = btol + atol * anorm * xnorm / bnorm

        # The following tests guard against extremely small values of
        # atol, btol  or  ctol.  (The user may have set any or all of
        # the parameters  atol, btol, conlim  to 0.)
        # The effect is equivalent to the normal tests using
        # atol = eps,  btol = eps,  conlim = 1/eps.

        if callback:
            callback_returns.append(
                callback(x, operator, kspace_data, damp=damp, x0=x0)
            )

        if np.all(1 + test3 <= 1):
            istop = 6
        elif np.all(1 + test2 <= 1):
            istop = 5
        elif np.all(1 + t1 <= 1):
            istop = 4
        # Allow for tolerances set by the user.
        elif np.all(test3 <= ctol):
            istop = 3
        elif np.all(test2 <= atol):
            istop = 2
        elif np.all(test1 <= rtol):
            istop = 1

        if istop:
            break
        progressbar.update()
    if operator.squeeze_dims:
        x = operator._safe_squeeze(x)
    if old_density is not None:
        operator.density = old_density
    if callback_returns:
        return x, callback_returns
    return x


@register_optim
@with_numpy_cupy
def lsmr(
    operator: FourierOperatorBase,
    kspace_data: NDArray,
    damp: float = 0.0,
    atol: float = 1e-6,
    btol: float = 1e-6,
    conlim: float = 1e8,
    max_iter: int = 100,
    x0: NDArray | None = None,
    x_init: NDArray | None = None,
    callback: Callable | None = None,
    progressbar: bool | tqdm = True,
):
    r"""
    Solve a regularized linear least-squares problem with the LSMR algorithm [1]_.

    See the reference LSMR software [2]_ for further details.

    Solves problems of the form

    .. math::

        \arg\min \|A x - b\|_2^2 + \gamma^2 \|x - x0\|_2^2

    Stop iterating if:

    - numerical convergence is reached:
      :math:`\|Ax-b\| \leq  atol \|A\| * \|x\| + btol * \|b\|`
    - estimation of the conditioning of the problem diverge: ``cond(A)>=conlim``
    - Maximum number of iteration reached.

    Parameters
    ----------
    ${base_params}

    atol : float, optional
        Stopping tolerance on the absolute error. Default is 1e-6.
    btol : float, optional
        Stopping tolerance on the relative error. Default is 1e-6.
    conlim : float, optional
        Limit on condition number. Iteration stops if condition exceeds this
        value. Default is 1e8.

    ${returns}

    Notes
    -----
    - LSMR is generally more stable than LSQR, notably in term of image residual
      norm :math:`\|A^H(Ax-b)\|`, and is similar to the MINRES algorithm for
      least squares problems.
    - It usually converges faster than LSQR and can stop in fewer iterations.

    References
    ----------
    D. C.-L. Fong and M. A. Saunders,
    "LSMR: An iterative algorithm for sparse least-squares problems",
    SIAM J. Sci. Comput., vol. 33, pp. 2950-2971, 2011.

    LSMR Software, https://web.stanford.edu/group/SOL/software/lsmr/

    """
    xp = get_array_module(kspace_data)
    old_density = None
    if operator.uses_density:
        if x_init is None:
            x_init = _scaled_dcp(operator, kspace_data)
        old_density = operator.density
        operator.density = None
    norm_batched = _norm_batched_host

    ctol = 0
    if conlim > 0:
        ctol = 1 / conlim

    #   eps = xp.finfo(kspace_data.dtype).eps

    IMG_COIL_DIM = operator.n_coils if not operator.uses_sense else 1

    def AT(y):
        return operator.adj_op(y).reshape(
            operator.n_batchs, IMG_COIL_DIM, *operator.shape
        )

    def A(x):
        return operator.op(x).reshape(
            operator.n_batchs, operator.n_coils, operator.n_samples
        )

    kspace_data = kspace_data.reshape(
        (operator.n_batchs, operator.n_coils, operator.n_samples)
    )
    if kspace_data.ndim > 1:
        kspace_data.squeeze()

    u = kspace_data.copy()

    normb = norm_batched(u)

    warm_start = x_init is not None or x0 is not None
    if x_init is None:
        if x0 is None:
            x_init = xp.zeros(operator.img_full_shape, dtype=operator.cpx_dtype)
        else:
            x0 = x0.reshape(operator.img_full_shape)
            x_init = xp.copy(x0).reshape(operator.img_full_shape)
    else:
        x_init = x_init.reshape(operator.img_full_shape).copy()
    x = x_init

    beta = normb.copy()

    if warm_start:
        # The iterations below accumulate on top of ``x_init``, so they must be
        # driven by the residual of the warm start rather than by ``b``.
        u -= A(x)
        beta = norm_batched(u)

    u /= _bc_left(np.where(beta == 0, 1, beta), u)
    v = AT(u)
    alpha = norm_batched(v)

    # The initial guess is already a solution for the other batches: their vectors stay
    # at zero, and the scalars below only describe the active ones.
    active = (alpha * beta) != 0
    if not np.any(active):
        if old_density is not None:
            operator.density = old_density
        return operator._safe_squeeze(x)
    if not np.all(active):
        u[xp.asarray(~active)] = 0
        v[xp.asarray(~active)] = 0
    alpha, beta, normb = alpha[active], beta[active], normb[active]
    v /= _bc_left(alpha, v, active)

    damp_ = np.full(operator.n_batchs, damp, np.float32)[active]

    # initialize variable for 1st iteration
    itn = 0
    zetabar = alpha * beta
    alphabar = alpha
    rho = 1
    rhobar = 1
    cbar = 1
    sbar = 0

    h = v.copy()
    hbar = xp.zeros(v.shape, operator.cpx_dtype)

    # Initialize variables for estimation of ||r||.

    betadd = beta
    betad = 0
    rhodold = 1
    tautildeold = 0
    thetatilde = 0
    zeta = 0
    d = 0

    # Initialize variables for estimation of ||A|| and cond(A)

    normA2 = alpha * alpha
    maxrbar = 0
    minrbar = np.inf
    normA = np.sqrt(normA2)
    condA = 1
    normx = 0

    # Items for use in stopping rules, normb set earlier
    istop = 0
    normr = beta

    callback_returns = []
    progressbar = _progressbar(progressbar, max_iter)
    for _ in range(max_iter):
        u *= -_bc_left(alpha, u, active)
        u += A(v)
        beta = norm_batched(u)[active]

        if np.all(beta) > 0:
            u /= _bc_left(beta, u, active)
            v *= -_bc_left(beta, v, active)
            v += AT(u)
            alpha = norm_batched(v)[active]
            if np.all(alpha) > 0:
                v /= _bc_left(alpha, v, active)

        chat, shat, alphahat = _sym_ortho(alphabar, damp_)

        rhoold = rho
        c, s, rho = _sym_ortho(alphahat, beta)
        thetanew = s * alpha
        alphabar = c * alpha

        # Use a plane rotation (Qbar_i) to turn R_i^T to R_i^bar

        rhobarold = rhobar
        zetaold = zeta
        thetabar = sbar * rho
        rhotemp = cbar * rho
        cbar, sbar, rhobar = _sym_ortho(cbar * rho, thetanew)
        zeta = cbar * zetabar
        zetabar = -sbar * zetabar

        # Update h, h_hat, x.

        hbar *= _bc_left(-(thetabar * rho / (rhoold * rhobarold)), hbar, active)
        hbar += h
        x += _bc_left((zeta / (rho * rhobar)), hbar, active) * hbar
        h *= _bc_left(-(thetanew / rho), h, active)
        h += v

        # Estimate of ||r||.

        # Apply rotation Qhat_{k,2k+1}.
        betaacute = chat * betadd
        betacheck = -shat * betadd

        # Apply rotation Q_{k,k+1}.
        betahat = c * betaacute
        betadd = -s * betaacute

        # Apply rotation Qtilde_{k-1}.
        # betad = betad_{k-1} here.

        thetatildeold = thetatilde
        ctildeold, stildeold, rhotildeold = _sym_ortho(rhodold, thetabar)
        thetatilde = stildeold * rhobar
        rhodold = ctildeold * rhobar
        betad = -stildeold * betad + ctildeold * betahat

        # betad   = betad_k here.
        # rhodold = rhod_k  here.

        tautildeold = (zetaold - thetatildeold * tautildeold) / rhotildeold
        taud = (zeta - thetatilde * tautildeold) / rhodold
        d = d + betacheck * betacheck
        normr = np.sqrt(d + (betad - taud) ** 2 + betadd * betadd)

        # Estimate ||A||.
        normA2 = normA2 + beta * beta
        normA = np.sqrt(normA2)
        normA2 = normA2 + alpha * alpha

        # Estimate cond(A).
        # We use the batch dimension for getting better estimates
        maxrbar = np.max(np.maximum(maxrbar, rhobarold))
        if itn > 1:
            minrbar = np.min(np.minimum(minrbar, rhobarold))
        condA = np.mean(np.maximum(maxrbar, rhotemp) / np.minimum(minrbar, rhotemp))

        # Test for convergence.

        # Compute norms for convergence testing.
        normar = abs(zetabar)
        normx = norm_batched(x)[active]

        # Now use these norms to estimate certain other quantities,
        # some of which will be small near a solution.

        test1 = normr / normb
        if np.all((normA * normr) != 0):
            test2 = normar / (normA * normr)
        else:
            test2 = np.inf
        test3 = 1 / condA
        t1 = test1 / (1 + normA * normx / normb)
        rtol = btol + atol * normA * normx / normb

        # The following tests guard against extremely small values of
        # atol, btol or ctol.  (The user may have set any or all of
        # the parameters atol, btol, conlim  to 0.)
        # The effect is equivalent to the normAl tests using
        # atol = eps,  btol = eps,  conlim = 1/eps.

        if callback:
            callback_returns.append(
                callback(x, operator, kspace_data, damp=damp, x0=x0)
            )

        if np.all(1 + test3 <= 1):
            istop = 6
        elif np.all(1 + test2 <= 1):
            istop = 5
        elif np.all(1 + t1 <= 1):
            istop = 4
        # Allow for tolerances set by the user.
        elif np.all(test3 <= ctol):
            istop = 3
        elif np.all(test2 <= atol):
            istop = 2
        elif np.all(test1 <= rtol):
            istop = 1

        if istop:
            break
        progressbar.update()

    if operator.squeeze_dims:
        x = operator._safe_squeeze(x)
    if old_density is not None:
        operator.density = old_density
    if callback_returns:
        return x, callback_returns
    return x


def _batched_vdot(a: NDArray, b: NDArray) -> NDArray:
    """Real part of the dot product of each batch and coil, broadcastable to them."""
    xp = get_array_module(a)
    n_images = a.shape[0] * a.shape[1]
    a_, b_ = a.reshape(n_images, -1), b.reshape(n_images, -1)
    dots = xp.stack([xp.vdot(a_[i], b_[i]).real for i in range(n_images)])
    return dots.reshape(a.shape[:2] + (1,) * (a.ndim - 2))


@register_optim
@with_numpy_cupy
def cg(
    operator: FourierOperatorBase,
    kspace_data: NDArray,
    damp: float = 0.0,
    x0: NDArray | None = None,
    x_init: NDArray | None = None,
    max_iter: int = 10,
    tol: float = 1e-4,
    progressbar: bool | tqdm = True,
    callback: Callable | None = None,
):
    r"""
    Solve a regularized linear least-squares problem with the conjugate gradient (CG).

    The algorithm is applied to the normal equations of

    .. math::

        \arg\min \|A x - b\|_2^2 + \gamma^2 \|x - x0\|_2^2

    with :math:`\gamma` the damping. Each batch, and each coil without sensitivity
    maps, is an independent problem with its own step sizes.

    Parameters
    ----------
    ${base_params}

    tol: float
        Tolerance on the norm of the gradient, relative to the one of the initial
        guess.

    ${returns}

    References
    ----------
    Hestenes, M. R., & Stiefel, E. (1952). Methods of conjugate gradients for solving
    linear systems. Journal of Research of the National Bureau of Standards, 49(6),
    409-436.
    """
    xp = get_array_module(kspace_data)
    old_density = None
    if operator.uses_density:
        if x_init is None:
            x_init = _scaled_dcp(operator, kspace_data)
        old_density = operator.density
        operator.density = None
    if x_init is None:
        x_init = x0
    if x_init is None:
        image = xp.zeros(operator.img_full_shape, dtype=kspace_data.dtype)
    else:
        image = x_init.reshape(operator.img_full_shape).copy()

    dampsq = damp**2
    # Opposite of the gradient, updated with the image.
    residual = -operator.data_consistency(image, kspace_data).reshape(image.shape)
    if damp:
        residual -= dampsq * image
        if x0 is not None:
            residual += dampsq * x0.reshape(image.shape)
    direction = residual.copy()
    energy = _batched_vdot(residual, residual)
    threshold = tol**2 * energy

    callbacks_results = []
    progressbar = _progressbar(progressbar, max_iter)
    for _ in range(max_iter):
        if xp.all(energy <= threshold):
            break
        gram = operator.adj_op(operator.op(direction)).reshape(image.shape)
        if damp:
            gram += dampsq * direction
        curvature = _batched_vdot(direction, gram)
        # Both are zero for a batch or a coil without signal.
        step = energy / xp.where(curvature == 0, 1, curvature)
        image += step * direction
        residual -= step * gram

        old_energy = energy
        energy = _batched_vdot(residual, residual)
        direction *= energy / xp.where(old_energy == 0, 1, old_energy)
        direction += residual
        if callback:
            callbacks_results.append(
                callback(
                    image,
                    operator,
                    kspace_data,
                    damp=damp,
                    x0=x0,
                )
            )
        progressbar.update()
    if operator.squeeze_dims:
        image = operator._safe_squeeze(image)

    if old_density is not None:
        operator.density = old_density

    if callbacks_results:
        return image, callbacks_results
    return image
