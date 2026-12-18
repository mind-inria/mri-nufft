:orphan:

.. include:: <isonum.txt>
.. _NUFFT:

   
====================
 The NUFFT Operator
====================


This document gives a general overview of the Non-Uniform Fast fourier transform (NUFFT), and its application to MRI.


The Non-Uniform Discrete Fourier Transform
==========================================

The Non-Uniform Discrete Fourier Transform (NUDFT) is a generalization of the Discrete Fourier Transform (DFT) to non-uniform sampling.

For a signal :math:`x` sampled at location :math:`p_0, p_1, \ldots, p_{N-1}` we want to get the frequency points (non uniformly spaced) at :math:`\nu_0, \nu_1, \ldots, \nu_{M-1}`

The 1D-NUDFT [1]_ is defined as:

.. math::

    X_k = \sum_{n=0}^{N-1} x(p_n) e^{ -2\imath \pi p_n \nu_k}

where :math:`X_k` is the frequency point at :math:`\nu_k`.

The multidimensional cases are derived by using vectorized location e.g :math:`\boldsymbol{p}_n` and  :math:`\boldsymbol{\nu_k}` as for the classical DFT.

There exist 3 types of NUDFT:

* Type 1: :math:`p_n = n/N` and :math:`\nu_k` are non-uniformly spaced
* Type 2: :math:`p_n` are non uniformly spaced and :math:`\nu_k = k/M`
* Type 3: :math:`p_n` and :math:`\nu_k` are non uniformly spaced
* If  :math:`p_n=n/N` and :math:`\nu_k=k/M` then the NUDFT is simply the Discrete Fourier Transform.

The naive implementation of the NUDFT is :math:`O(NM)`. This becomes problematic for large N and M. The NUFFT is a fast algorithm to compute the NUDFT. The NUFFT is a generalization of the Fast Fourier Transform (FFT) to non-uniform sampling. The underlying principles of the NUFFT algorithm are described briefly :ref:`down in the document <nufft-algo>`


Application in MRI
==================

In Magnetic Resonance Imaging (MRI) the raw data is acquired in the k-space, ideally corresponding to the Fourier domain.
Traditional sampling schemes of the k-space usually consist of acquired lines in a specific direction, in a Cartesian fashion.

In order to accelerate the acquisition of k-space data, one may use a non-Cartesian (i.e. non-uniformly distributed in *every* direction) sampling scheme as the latter offers increased sampling efficiency, i.e. broader k-space coverage in a given time period.

The acquisition model is usually described as:

.. math::

   y(\boldsymbol{\nu}_i) = \int_{\mathbb{R}^d} x(\boldsymbol{u}) e^{-2\imath\pi \boldsymbol{u} \cdot \boldsymbol{\nu_i}} d\boldsymbol{u} + n_i, \quad i=1,\dots,M

Where:

- :math:`x(\boldsymbol{u})` is the spatially varying image contrast acquired.
- :math:`y_1, \dots, y_M` are the sampled points at frequency locations :math:`\Omega=\lbrace \boldsymbol{\nu}_1, \dots, \boldsymbol{\nu}_M \in [-1/2, 1/2]^d\rbrace`.
  Typically images (:math:`d=2`) or volumes (:math:`d=3`) are acquired.
- :math:`n_i` is a zero-mean complex-valued Gaussian Noise, modeling the "thermal noise" of the scanner.


In practice the equation above is discretized, and the integral is replaced by a sum, using a finite number of samples :math:`N`:

.. math::
    y(\boldsymbol{\nu}_i) = \sum_{j=1}^N x(\boldsymbol{u}_j) e^{-2\imath\pi\boldsymbol{u}_j\cdot\boldsymbol{\nu_i}} + n_i, \quad i=1,\dots,M

Where :math:`\boldsymbol{u}_j` are the :math:`N` spatial locations of image voxels.
This is stated using the operator notation:

.. math::
    \boldsymbol{y} = \mathcal{F}_\Omega (\boldsymbol{x}) + \boldsymbol{n}

As the sampling locations :math:`\Omega` are non-uniform and the image locations :math:`\boldsymbol{u}_j` are uniform, :math:`\mathcal{F}_\Omega` is a NUDFT operator, and the equation above describe a Type 2 NUDFT. Similarly the adjoint operator is:



.. table:: Correspondance Table between NUFFT and MRI acquisition model.
    :widths: 25 25 25 25

    ==========  =========  ===================  ============================
    NUFFT Type  Operation  MRI Transform        Operator
    ==========  =========  ===================  ============================
    Type 1      Adjoint    Kspace |rarr| Image  :math:`\mathcal{F}_\Omega^*`
    Type 2      Forward    Image |rarr| Kspace  :math:`\mathcal{F}_\Omega`
    ==========  =========  ===================  ============================


.. attention::

   In order to reconstruct :math:`x` from :math:`y`, one has to solve the *inverse problem*, stated usually as

   .. math::
      \hat{x} = \arg\min_x \frac{1}{2} \|\mathcal{F}_\Omega(\boldsymbol{x}) - \boldsymbol{y}\|_2^2 + g(\boldsymbol{x}).

   This package focuses solely on computing :math:`\mathcal{F}_\Omega\boldsymbol{x}` or :math:`\mathcal{F}_\Omega^**\boldsymbol{y}`.
   solving this problem is **not** addressed here, but you can check `pysap-mri <https://github.com/CEA-COSMIC/pysap-mri>`_ for this purpose.

Extension of the Acquisition model
----------------------------------
The MRI acquisition model can be extended in two main ways. First by taking into account Parallel Imaging, where multiple coils are receiving data, each with a dedicated sensitivity profile.

.. tip::
   MRI-NUFFT provides the `FourierOperator` interface to implement all the physical model described below. See :ref:`mri-nufft-interface` for the standard, and :class:`FourierOperatorBase <mrinufft.operators.base.FourierOperatorBase>`


Parallel Imaging Model
~~~~~~~~~~~~~~~~~~~~~~

In MRI the acquired signal can be received by multiple antennas ("coils"). Each coil possesses a specific sensitivity profile (i.e. each sees the object differently due to its physical layout).

The acquisition model for parallel imaging with :math:`L` coils  is:

.. math::

   y_{i,\ell} = \int_{\mathbb{R}^d} S_\ell(\boldsymbol{u})x(\boldsymbol{u}) e^{-2i\pi \boldsymbol{u} \cdot \boldsymbol{\nu_i}} d\boldsymbol{u} + n_{i,\ell}

Or using the operator notation:

.. math::

   \tilde{\boldsymbol{y}} = \begin{bmatrix}
    \mathcal{F}_\Omega S_1 \\
    \vdots  \\
    \mathcal{F}_\Omega S_L \\
    \end{bmatrix}
    \boldsymbol{x} + \boldsymbol{n}_\ell  = \mathcal{F}_\Omega S \otimes \boldsymbol{x} + \tilde{\boldsymbol{n}}

Where :math:`S_1, \dots, S_L` are the sensitivity maps of each coil. Such sensitivity maps can be acquired separetely by acquiring low frequency of the kspace, or estimated from the data.

..
    TODO Add ref to SENSE and CG-Sense

.. _nufft-orc:

Off-resonance correction model
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The constant magnetic field applied in a MRI machine :math:`B0` (with a typical intensity 1.5, 3 or 7 Tesla) is inherently disturbed at tissue interfaces with owing to different magnetic susceptibilities (such as air-tissue interfaces in the nose and ear canals). Those field perturbations introduce a spatially varying phase shift in the frequencies acquired (noted :math:`\Delta\omega_0`), making the acquisition model deviating from the convenient Fourier model. Fortunately, this inhomogeneity map can be acquired separatly or estimated (but this goes beyond the scope of this package) and integrated in the model as:

.. math::

   y(t_m) = \int_{\mathbb{R}^d} x(\boldsymbol{u}) e^{-2\imath\pi \boldsymbol{u} \cdot\boldsymbol{\nu_m} + \Delta\omega(\boldsymbol{u}) t_m} d\boldsymbol{u}

where :math:`t_i` is the time at which the frequency :math:`\nu_m` is acquired. Similarly at the reconstruction we have

.. math::

   x(\boldsymbol{u_n}) = \sum_{m}^M y(t_m) e^{2\imath\pi \boldsymbol{u} \cdot \boldsymbol{\nu_m}} e^{i\Delta\omega(\boldsymbol{u_n}) t_m}

With these mixed-domain field pertubations, the Fourier model does not hold anymore and the (NU)FFT algorithm cannot be used any longer.
The main approach (initially proposed by Noll et al. [2]_) is to approximate the mixed-domain exponential term by splitting it into single-domain weights :math:`b_{m, \ell}` and :math:`c_{\ell, n}`:

.. math::

   e^{i\Delta\omega(\boldsymbol{u_n}) t_m} = \sum_{\ell=1}^L b_{m, \ell}\, c_{\ell, n}

Yielding the following model, where :math:`L \ll M, N` regular Fourier transforms are performed to approximate the non-Fourier transform.

.. math::

   x(\boldsymbol{u_n}) = \sum_{\ell=1}^L c_{\ell, n} \sum_{m}^M y(t_m) b_{m, \ell} e^{2\imath\pi \boldsymbol{u} \cdot \boldsymbol{\nu_i}}

The coefficients :math:`B=(b_{m, \ell}) \in \mathbb{C}^{M\times L}` and :math:`C=(c_\ell, n) \in \mathbb{C}^{L\times N}` can be (optimally) estimated for any given :math:`L` by solving the following matrix factorisation problem [4]_:

.. math::

   \hat{B}, \hat{C} = \arg\min_{B,C} \| E- BC\|_{fro}^2

Where :math:`E_{mn} = e^{i\Delta\omega_0(u_n)t_m}`.

.. note::
   
   The estimation of the B and C methods are provided in the :py:mod:`mrinufft.extras.field_map` module.
   Other methods like MTI [5]_ and MFI [6]_ are also available.

.. tip::

   You can use the method :func:`.with_off_resonance_correction <mrinufft.operators.base.FourierOperatorBase.with_off_resonance_correction>` to augment an existing operator with off-resonance correction capability.



.. TODO Add Reference to the Code doing this.
.. TODO Reference for SVI, MTI, MFI and pointers to pysap-mri for their estimation.


.. _nufft-subspace:

Subspace Projection Model
~~~~~~~~~~~~~~~~~~~~~~~~~
In several MRI applications, such as dynamic or quantitative MRI, a single acquisition provides a stack of two- or three-dimensional images, each representing a single time frame (for dynamic MRI) or a single contrast (for quantitative MRI).
To achieve a clinically feasible scan time, each frame or contrast is acquired with a different aggressively undersampled k-space trajectory. In this context, the single-coil acquisition model becomes:

.. math::

   \tilde{\boldsymbol{y}} = \begin{bmatrix}
      \mathcal{F}_{\Omega_1} & 0 & \cdots & 0 \\
      0 & \mathcal{F}_{\Omega_2} & \cdots & 0 \\
      \vdots & \vdots & \ddots & \vdots \\
      0 & 0 & \cdots & \mathcal{F}_{\Omega_T}
   \end{bmatrix}
   \boldsymbol{x} + \boldsymbol{n}

where :math:`\mathcal{F}_{\Omega_1}, \dots, \mathcal{F}_{\Omega_T}` are the Fourier operators corresponding to each individual frame. Some applications (e.g., MR Fingerprinting [3]_) may consists of 
thousands of total frames :math:`T`, leading to repeated Fourier Transform operations and high computational burden. However, the 1D signal series arising from similar voxels, e.g., with similar
relaxation properties, are typically highly correlated. For this reason, the image series can be represented as:

.. math::

   \boldsymbol{x} = \Phi\Phi^H \boldsymbol{x}

where :math:`\Phi` is an orthonormal basis spanning a low dimensional subspace whose rank :math:`K \ll T` which can be obtained performing a Singular Value Decomposition of a low resolution fully sampled
training dataset or an ensemble of simulated Bloch responses. The signal model can be then written as:

.. math::

   \tilde{\boldsymbol{y}} = \begin{bmatrix}
      \mathcal{F}_{\Omega_1} & 0 & \cdots & 0 \\
      0 & \mathcal{F}_{\Omega_2} & \cdots & 0 \\
      \vdots & \vdots & \ddots & \vdots \\
      0 & 0 & \cdots & \mathcal{F}_{\Omega_T}
   \end{bmatrix}
   \Phi \Phi^H \boldsymbol{x} + \boldsymbol{n} =
    \begin{bmatrix}
      \mathcal{F}_{\Omega_1} & 0 & \cdots & 0 \\
      0 & \mathcal{F}_{\Omega_2} & \cdots & 0 \\
      \vdots & \vdots & \ddots & \vdots \\
      0 & 0 & \cdots & \mathcal{F}_{\Omega_T}
   \end{bmatrix}
   \Phi \boldsymbol{\alpha} + \boldsymbol{n}

where :math:`\boldsymbol{\alpha} = \Phi^H \boldsymbol{x}` are the spatial coefficients representing the image series. Since the elements of :math:`\Phi^H` do not depend on the specific k-space frequency points,
the projection operator :math:`\boldsymbol{\Phi}` commutes with the Fourier transform, and the signal equation finally becomes:

.. math::

   \tilde{\boldsymbol{y}} = \Phi \mathcal{F}_\Omega(\boldsymbol{\alpha}) + \boldsymbol{n}

that is, computation now involves :math:`K \ll T` Fourier Transform operations, each with the same sampling trajectory, which can be computed by levaraging efficient NUFFT implementations for conventional static MRI.



Stacked NUFFT
~~~~~~~~~~~~~

If the k-space trajectory consists of a stacked of equally (or a subsampling of) spaced 2D planes of the 3D k-space, the NUFFT operator can be optimized by performing A 2D NUFFT on each plane, followed by a 1D FFT along the third dimension, resulting in a 2.5D NUFFT operator, lowering the computational cost and memory footprint.

.. note::

   You can use the stacked nufft operator by using a ``stacked-*`` backend, and provide a 3D stacked trajectory. See :py:mod:`mrinufft.operators.stacked` for more details.

.. _nufft-pooled:

Pooled NUFFT
~~~~~~~~~~~~

A long acquisition is often made of :math:`T` frames, each sampling the k-space along its own trajectory :math:`\Omega_t` (dynamic or time-resolved imaging).
Reconstructing one image from all the frames needs the operator of all the samples, whose plan (the sorted samples, the spreading buffers and the k-space of every coil) can outgrow the GPU memory.
That operator stacks the operators of the frames, so its adjoint is a sum over the frames:

.. math::

   \mathcal{F}_\Omega = \begin{bmatrix} \mathcal{F}_{\Omega_1} \\ \vdots \\ \mathcal{F}_{\Omega_T} \end{bmatrix},
   \qquad
   \mathcal{F}_\Omega^H \boldsymbol{y} = \sum_{t=1}^T \mathcal{F}_{\Omega_t}^H \boldsymbol{y}_t,
   \qquad
   \mathcal{F}_\Omega^H \mathcal{F}_\Omega = \sum_{t=1}^T \mathcal{F}_{\Omega_t}^H \mathcal{F}_{\Omega_t}

The pooled NUFFT computes it with a single operator planned for one frame: before each frame, the operator is moved to the samples of that frame with ``update_samples``.
The forward operator concatenates the k-space of the frames, the adjoint and the data-consistency gradient accumulate the images of the frames.
The memory is that of one frame, and only the (small) samples of all the frames are kept, at the cost of re-planning the samples :math:`T` times per call.

.. code-block:: python

   # samples: (n_frames, n_samples_per_frame, ndim)
   one_frame = get_operator("cufinufft")(samples[0], shape, n_coils=n_coils, smaps=smaps)
   nufft = one_frame.with_pooled(samples)  # the operator of all the samples
   image = nufft.adj_op(kspace)  # kspace: (n_coils, n_frames * n_samples_per_frame)

Any operator that supports ``update_samples`` can be pooled, including an operator with off-resonance correction, whose interpolators only depend on the readout, the same in all the frames.
Autodiff (:ref:`nufft-autodiff`) works with respect to the data and to the samples of all the frames.

The frames can also be computed in parallel, on one or several GPUs of a node:

.. code-block:: python

   # 2 frames at a time on each of 8 GPUs (as numbered by CUDA_VISIBLE_DEVICES)
   nufft = one_frame.with_pooled(samples, n_gpus=8, n_jobs_per_gpu=2)
   image = nufft.adj_op(kspace)  # same result, on the device of kspace

Each of the ``n_gpus * n_jobs_per_gpu`` workers is a thread that holds a copy of the operator on its GPU and CUDA stream, built again from the arguments the operator was constructed with.
The frames are dealt to the workers in turn, each worker sends back the k-space of its frames (forward) or the sum of their images (adjoint), and the result is gathered on the device of the input.
The copies between GPUs go through pinned host memory, as direct copies are slow without NVLink.
The memory is then that of one frame per worker.

.. note::

   All the frames must have the same number of samples, and density compensation is not supported, as the density of one frame is not the density of all the samples.
   Parallel frames need cupy, and a backend that releases the GIL during its transforms, as cufinufft and finufft do; gpuNUFFT does not, so its workers do not overlap.
   Several jobs per GPU help only when one frame does not fill the GPU.
   See :py:class:`~mrinufft.operators.pooled.MRIPooledNUFFT`.

.. _nufft-algo:

The Non Uniform Fast Fourier Transform in practice
==================================================

In order to lower the computational cost of the Non-Uniform Fourier Transform, the main idea is to move back to a regular grid where an FFT would be performed (going from a typical :math:`O(MN)` complexity to :math:`O(M\log(N))`).

The three steps of the type 1 NUFFT (non-uniform to uniform) are:

1. Spreading
------------

Each non-uniform source point :math:`x(p_n)` is convolved with a compactly supported *spreading kernel* :math:`\phi` and accumulated onto an oversampled Cartesian grid of size :math:`\sigma N` (with oversampling factor :math:`\sigma \approx 2`):

.. math::

   \hat{g}_k = \sum_{n=0}^{N-1} x(p_n)\, \phi\!\left(\frac{k}{\sigma} - p_n\right), \quad k = 0, \ldots, \sigma N - 1

The kernel :math:`\phi` must be concentrated in the spatial domain (to limit the width of the convolution, i.e. the number of grid points touched per source point) while having a well-behaved Fourier transform (for the deapodization step). Two common choices are:

**Kaiser-Bessel (KB)** kernel — used by libraries such as NFFT, MIRT, and BART:

.. math::

   \phi_{\mathrm{KB}}(z) = \frac{I_0\!\left(\beta\sqrt{1-z^2}\right)}{I_0(\beta)}\, \mathbf{1}_{|z| \leq 1}

where :math:`I_0` is the zeroth-order modified Bessel function and :math:`\beta` is a shape parameter. Its Fourier transform is known analytically, which makes the deapodization step cheap.

**Exponential-of-semicircle (ES)** kernel — used by FINUFFT [8]_:

.. math::

   \phi_{\mathrm{ES}}(z) = e^{\beta(\sqrt{1-z^2}-1)}\, \mathbf{1}_{|z| \leq 1}

The ES kernel is simpler and faster to evaluate than KB and achieves essentially the same error-convergence rate, but has no known analytic Fourier transform; its deapodization correction is therefore obtained by numerical quadrature (negligible extra cost).

In both cases :math:`\beta` and the half-width :math:`W` (number of grid cells touched per source point) govern the accuracy–cost tradeoff.

2. FFT
------

A standard FFT is applied to the oversampled grid :math:`\hat{g}`, yielding the oversampled frequency representation. The oversampled grid is then cropped (or subsampled for type 2) to obtain the :math:`N` desired output frequencies.

3. Deapodization
----------------

The spreading step is equivalent to a convolution with :math:`\phi`, which in the frequency domain corresponds to a multiplication by :math:`\hat{\phi}`. This introduces a systematic bias that is corrected by dividing each output by the Fourier transform of the kernel, evaluated at the output frequencies:

.. math::

   X_k = \frac{\hat{G}_k}{\hat{\phi}(k/N)}, \quad k = 0, \ldots, N-1

The accuracy of the NUFFT depends primarily on the kernel half-width :math:`W` (larger means fewer approximation errors but more work per point) and the oversampling factor :math:`\sigma`.

Type 2 transforms (uniform to non-uniform, i.e. the MRI forward model) perform these steps in reversed order: deapodization, IFFT, interpolation at the non-uniform locations.

This package exposes interfaces to the main NUFFT libraries available (See :mod:`mrinufft.operators.interfaces`). The choice of spreading kernel and correction are the main theoretical differences between backends.


Density Compensation
--------------------


In non-uniform sampling, such as radial or spiral MRI, the acquired k-space samples :math:`k_m` are not equally spaced. As a result, each sample does not contribute equally to the final image. To account for the non-uniform sampling density, a set of weights :math:`w_m`—called the density compensation function (DCF)—is applied to the measured data :math:`y_m`.

In the adjoint NUFFT (type 2), which maps from non-uniform k-space onto the image grid, the operation can be mathematically written as:

.. math::

    x_n = \sum_{m=1}^M y_m \, w_m \, e^{-i 2\pi \nu_m \cdot x_n}

where:

- :math:`x_n` is the reconstructed pixel value at position :math:`x_n`,
- :math:`y_m` are the measured non-uniform k-space data,
- :math:`w_m` is the density compensation weight for sample :math:`m`,
- :math:`\nu_m` is the k-space sampling location.

The choice of :math:`w_m` depends on the trajectory:

- **Analytical weights**: For simple trajectories (e.g., radial), :math:`w_m` may have closed forms.
- **Voronoi weights**: :math:`w_m` corresponds to the area/volume of Voronoi cells around each sample :math:`\nu_m`.
- **Iterative methods**: For arbitrary trajectories, :math:`w_m` can be estimated via iterative algorithms that minimize reconstruction artifacts.

The DCF is typically applied before the NNUFFT ensuring each k-space measurement contributes proportionally to its neighborhood. Proper density compensation is crucial for artifact-free, quantitatively accurate image reconstruction.

.. note::
   In ``mri-nufft``, density compensation can be specified when initializing the NUFFT operator (via the ``density`` argument) as either a precomputed array, a method name (e.g., ``'voronoi'``, ``'pipe'``), or by providing your own function.
   See :class:`FourierOperatorBase <mrinufft.operators.base.FourierOperatorBase>` and the ``compute_density`` API for more details. Several geometry-based and NUFFT-based DCF methods are available in the :mod:`mrinufft.density` module.

.. tip::
   For consistent scaling, density compensation weights should be normalized, so that the total signal energy is preserved across different trajectories and density choices. If you supply your own weights (See the for instance the normalization done for the :func:`pipe <mrinufft.operators.interfaces.cufinufft.MRICufinufft.pipe>` method)


Toeplitz NUFFT
--------------

In most application of the NUFFT operator, we will frequently need to apply the Gram Operator :math:`T=A^HWA` where :math:`A` is the discretized NUFFT operator, and :math:`W` is a diagonal matrix of weights :math:`\boldsymbol{w}` (e.g density compensation weights). Direct application of this operator is computationally expensive as it requires two NUFFT operations.

However, the operator :math:`T` is a Toeplitz operator, and can be efficiently applied using only one NUFFT operation and one inverse NUFFT operation, by precomputing the convolution kernel :math:`K`  associated to :math:`T`. For a given image :math:`x`, the operation is:

.. math::
   
   (\boldsymbol{T}\boldsymbol{x})_n &= (\boldsymbol{A^HWAx})_n = \sum_{m=1}^M w_m e^{2i\pi \boldsymbol{\nu}_m \cdot \boldsymbol{u}_n} (\boldsymbol{Ax})_m\\
            &= \sum_{m=1}^M w_m e^{2i\pi \boldsymbol{\nu}_m \cdot \boldsymbol{u}_n}  \sum_{n'=1}^N e^{-2i\pi \boldsymbol{\nu}_m \cdot \boldsymbol{u}_{n'}} \boldsymbol{x}_{n'}\\
            &= \sum_{n'=1}^N \sum_{m=1}^M w_m e^{2i\pi \boldsymbol{\nu}_m \cdot (\boldsymbol{u}_n-\boldsymbol{u}_{n'})} x_{n'} \\
            &= \sum_{n'=1}^N K[n-n'] x_{n'} \\
            &= K \ast x_n


A few things can be said about this formulation:

- :math:`K` is the point-spread-function (PSF) associated to a given k-space sampling trajectory.

- To capture all possible correlation (lags) between voxel in a grid of size :math:`N` the resulting convolution kernel must have a size of :math:`2N`.

- for real-valued :math:`\boldsymbol{W}` the Kernel should have hermitian symetry, since :math:`\boldsymbol{A^HWA}` is an hermitian operator.

- :math:`T`  has Toeplitz structure in 1D and a BTTB (Block Toeplitz with Toeplitz Block) in 2D and 3D.

- :math:`T`  is not directly diagonalizable by a Fourier Transform, but Circulant matrix are, so to apply the Toeplitz kernel efficiently, we will zero-pad the image into a 2N grid, and we have:

.. math::

    Tx = \operatorname{iFFT}( \hat{K} \cdot  FFT(x))    

With :math:`\hat{K}` the Fourier transform of the kernel. 

.. note::

    - Multi-coil operators (e.g with coil sensitivities) wraps around the Gram Operator easily,but don’t have a global Toeplitz structure, however they have a “toeplitz-like structure” that can be used [9]_. It is not clear yet if this is more efficient than the classic SENSE operator, and is not implemented in MRI-NUFFT yet.

    - For off-resonance correction, see [3]_, this is not implemented as well.

      
Computing the Toeplitz Kernel
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The Toeplitz Kernel can be written as:

.. math::

    K[n] = \sum_{m=1}^{M} w_m e^{2i\pi \boldsymbol{\nu}_m r_n} \quad\text{with } n \in [-N,N]

This is the Adjoint NUFFT (type-1) of the input weights :math:`\boldsymbol{w}`, but evaluated on the extended lag grid :math:`n \in [-N, N]` of size :math:`2N`. Computing this adjoint directly would require an oversized NUFFT plan (twice the resolution *per dimension*, i.e. :math:`2^d` more memory: :math:`2^3=8\times` in 3D, on top of the NUFFT's own internal gridding oversampling). We avoid this entirely: the kernel is assembled from adjoint NUFFTs computed on the **native** :math:`N`-sized grid, so the memory footprint is that of a single adjoint.

Two observations make this possible:

**Fourier-shift modulation.** A single adjoint NUFFT on the :math:`N`-grid yields the kernel only on the *inner* lags :math:`n \in [-N/2, N/2)`. Modulating the weights by a linear phase before the adjoint shifts the window of computed lags: by the shift theorem,

.. math::

   \sum_{m=1}^{M} \big(w_m e^{i \boldsymbol{\omega}_m \cdot \boldsymbol{s}}\big)\, e^{i \boldsymbol{\omega}_m r_n}
   = \sum_{m=1}^{M} w_m\, e^{i \boldsymbol{\omega}_m (r_n + \boldsymbol{s})} = K[n + \boldsymbol{s}]

where :math:`\boldsymbol{\omega}_m = 2\pi\boldsymbol{\nu}_m` are the sampling locations in radians. Choosing the integer shift :math:`\boldsymbol{s} = \pm N/2` along each axis slides the window onto the *outer* lags, recovering the full :math:`2N` support at :math:`N`-resolution.

**Hermitian symmetry.** For real-valued weights :math:`\boldsymbol{w}`, the operator :math:`\boldsymbol{A^HWA}` is Hermitian, so :math:`K[-n] = K[n]^*`. This halves the work: only the half-space :math:`n_0 \geq 0` of the first axis is computed by modulation (the remaining sign combinations of the other axes), and the opposite half is filled by conjugate symmetry.

The kernel is therefore built from :math:`2^{d-1}` adjoint NUFFTs (2 in 2D, 4 in 3D), each on the native :math:`N`-grid, covering every combination of inner/outer lags. Because the shifts land the zero lag at index :math:`[0, \dots, 0]` by construction, no post-hoc re-centering is needed. This scheme is exact for **any** trajectory but requires even grid sizes. See the detail of the implementation in :py:mod:`mrinufft.operators.toeplitz` module.



Autodifferentiation
-------------------

TBA
   
   
.. _nufft-autodiff:

Autodifferentiation
===================

Several MRI applications require differentiating through the NUFFT operator, most notably:

- **Trajectory optimisation**: learning the k-space sampling locations :math:`\boldsymbol{\nu}_m` to minimise a reconstruction metric.
- **Deep-learning reconstruction**: end-to-end training of networks whose forward model includes the NUFFT.
- **Field-map estimation**: jointly estimating the image and the off-resonance map :math:`\Delta\omega`.

NUFFT backends (finufft, cufinufft, …) do not expose native autograd, so ``mri-nufft`` implements custom :class:`torch.autograd.Function <torch.autograd.Function>` wrappers in :mod:`mrinufft.operators.autodiff`. Three gradient modes are supported.

Gradient with respect to data
-----------------------------

Because :math:`\mathcal{F}_\Omega` is a *linear* operator, the vector-Jacobian product (VJP) needed by reverse-mode autodiff reduces to the adjoint (or forward) operator:

.. math::

   \frac{\partial L}{\partial \boldsymbol{x}} = \mathcal{F}_\Omega^*\!\left(\frac{\partial L}{\partial \boldsymbol{y}}\right), \qquad
   \frac{\partial L}{\partial \boldsymbol{y}} = \mathcal{F}_\Omega\!\left(\frac{\partial L}{\partial \boldsymbol{x}}\right)

No additional computation beyond the paired operator is needed.

Gradient with respect to the trajectory
---------------------------------------

The partial derivative of a single k-space sample :math:`y_m` with respect to a trajectory coordinate :math:`\nu_{m,d}` is:

.. math::

   \frac{\partial y_m}{\partial \nu_{m,d}}
   = \sum_{n=1}^N (-2i\pi\, u_{n,d})\, x_n\, e^{-2i\pi\, \boldsymbol{u}_n \cdot \boldsymbol{\nu}_m}
   = -2i\pi\, \bigl[\mathcal{F}_\Omega(\boldsymbol{x} \odot \boldsymbol{r}_d)\bigr]_m

where :math:`\boldsymbol{r}_d = (u_{1,d}, \ldots, u_{N,d})^T` is the vector of pixel coordinates along dimension :math:`d`. The VJP with respect to the full trajectory is then:

.. math::

   \frac{\partial L}{\partial \nu_{m,d}}
   = -i\, \overline{\delta y_m}\cdot\bigl[\mathcal{F}_\Omega(\boldsymbol{x} \odot \boldsymbol{r}_d)\bigr]_m

where :math:`\delta \boldsymbol{y} = \partial L / \partial \boldsymbol{y}` is the upstream gradient. Computing this requires :math:`d` additional forward NUFFT evaluations — one per spatial dimension — applied to the image weighted by the pixel coordinates. This efficient approximation is described in [7]_.

Similarly, for the adjoint operator :math:`x_n = [\mathcal{F}_\Omega^* \boldsymbol{y}]_n`, the VJP is:

.. math::

   \frac{\partial L}{\partial \nu_{m,d}}
   = i\, y_m\cdot\bigl[\mathcal{F}_\Omega(\overline{\delta \boldsymbol{x}} \odot \boldsymbol{r}_d)\bigr]_m

Gradient with respect to the field map
--------------------------------------

For the off-resonance corrected model (see :ref:`nufft-orc`), with:

.. math::

   y_m = \int x(\boldsymbol{u})\,e^{-2i\pi\boldsymbol{u}\cdot\boldsymbol{\nu}_m + \Delta\omega(\boldsymbol{u})\,t_m}\,d\boldsymbol{u}

the gradient of a real loss :math:`L` with respect to the (real-valued) field map :math:`\Delta\omega(\boldsymbol{u}_n)` is:

.. math::

   \frac{\partial L}{\partial \Delta\omega(\boldsymbol{u}_n)}
   = x_n \,\bigl[\mathcal{F}_{\Omega,t}^*(\delta\boldsymbol{y})\bigr]_n

where :math:`\mathcal{F}_{\Omega,t}^*` is the corrected adjoint operator with the readout time :math:`t_m` absorbed into the weights.

.. tip::

   Use :class:`MRINufftAutoGrad <mrinufft.operators.autodiff.MRINufftAutoGrad>` to wrap any existing NUFFT operator for PyTorch autodiff. The flags ``wrt_data``, ``wrt_traj``, and ``wrt_field_map`` individually enable each gradient mode.

.. code-block:: python

   from mrinufft import get_operator
   from mrinufft.operators.autodiff import MRINufftAutoGrad

   nufft = get_operator("finufft")(samples, shape)
   # gradient w.r.t. image data only (default)
   autograd_nufft = MRINufftAutoGrad(nufft, wrt_data=True)
   # gradient w.r.t. k-space trajectory
   autograd_nufft = MRINufftAutoGrad(nufft, wrt_data=True, wrt_traj=True)


Other Application
=================
Apart from MRI, The NUFFT operator is also used for:

 - Electron tomography
 - Probability Density Function estimation
 - Astronomical Imaging
 - ...

These applications are not covered by this package, do it yourself!

References
==========

.. [1] https://en.m.wikipedia.org/wiki/Non-uniform_discrete_Fourier_transform

.. [2] Noll, D. C., Meyer, C. H., Pauly, J. M., Nishimura, D. G., Macovski, A., "A homogeneity correction method for magnetic resonance imaging with time-varying gradients", IEEE Transaction on Medical Imaging (1991), pp. 629-637.

.. [3] Fessler, J. A., Lee, S., Olafsson, V. T., Shi, H. R., Noll, D. C., "Toeplitz-based iterative image reconstruction for MRI with correction for magnetic field inhomogeneity",  IEEE Transactions on Signal Processing 53.9 (2005), pp. 3393–3402.

.. [4] D.F. McGivney et al., "SVD Compression for Magnetic Resonance Fingerprinting in the Time Domain," IEEE Transactions on Medical Imaging (2014), pp. 2311-2322.

.. [5] D.C. Noll, C. H. Meyer, J. M. Pauly, D. G. Nishimura and A. Macovski, "A homogeneity correction method for magnetic resonance imaging with time-varying gradients," in IEEE Transactions on Medical Imaging, vol. 10, no. 4, pp. 629-637, Dec. 1991, doi: 10.1109/42.108599
       
.. [6] Man, L.-C., Pauly, J.M. and Macovski, A. (1997), Multifrequency interpolation for fast off-resonance correction. Magn. Reson. Med., 37: 785-792. https://doi.org/10.1002/mrm.1910370523
 
.. [7] Wang, G., Fessler, J. A., "Efficient approximation of Jacobian matrices involving a non-uniform fast Fourier transform (NUFFT)." IEEE Transactions on Computational Imaging 9 (2023), pp. 43–54.
       
.. [8] Barnett, A. H., Magland, J., af Klinteberg, L., "A parallel non-uniform fast Fourier transform library based on an exponential of semicircle kernel." SIAM Journal on Scientific Computing 41.5 (2019), pp. C479–C504.

.. [9] Chen, J., Christodoulou, A.G., Fan, Z. (2026). Direct Inversion Formula of the Multi-coil MR Operator Under Arbitrary Trajectories. In: Gee, J.C., et al. Medical Image Computing and Computer Assisted Intervention – MICCAI 2025. MICCAI 2025. Lecture Notes in Computer Science, vol 15963. Springer, Cham. https://doi.org/10.1007/978-3-032-04965-0_14 
