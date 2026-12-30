Choosing a NUFFT Backend
========================

In order to perform Non-Uniform fast Fourier transform for MRI you need to install a computation library backend.


Supported Libraries
-------------------

These libraries need to be installed separately from this package.

.. Don't touch the spacing ! ..

==================== ============ =================== ===============  =================
Backend              Hardward     Batch computation   Precision        Array Interface
==================== ============ =================== ===============  =================
cufinufft_           GPU (CUDA)   ✔                   single           cupy/torch/numpy
finufft_             CPU          ✔                   single/double    numpy/torch
gpunufft_            GPU          ✔                   single/double    numpy/torch/cupy
grog_                CPU/GPU      ✔                   single           numpy/torch/cupy
tensorflow-nufft_    GPU (CUDA)   ✘                   single           tensorflow
pynufft-cpu_         CPU          ✘                   single/double    numpy
pynfft_              CPU          ✘                   single/double    numpy
bart_                CPU/GPU      ✔                   single           numpy
sigpy_               CPU          ✔                   single           numpy
ducc0_               CPU          ✘                   single/double    numpy
mlx-nufft_           GPU (Metal)  ✔                   single*          numpy/torch
stacked (*)          CPU/GPU      ✔                   single/double    numpy
==================== ============ =================== ===============  =================


.. _cufinufft: https://github.com/flatironinstitute/finufft
.. _finufft: https://github.com/flatironinstitute/finufft
.. _tensorflow-nufft: https://github.com/flatironinstitute/pynufft
.. _gpunufft: https://github.com/chaithyagr/gpuNUFFT
.. _pynufft-cpu: https://github.com/jyhmiinlin/pynufft
.. _pynfft: https://github.com/pynfft/pynfft
.. _bart: https://github.com/mrirecon/bart
.. _sigpy: https://github.com/sigpy/sigpy
.. _ducc0: https://github.com/mreineck/ducc
.. _mlx-nufft: https://github.com/martinlachaine/mlx-nufft
.. _grog: https://github.com/FiRMLAB-Pisa/pygrog

* mlx-nufft accepts double-precision inputs but computes at single-precision
  accuracy.

- (*) stacked-nufft allows one to use any supported backend to perform a stack of 2D NUFFT and adds a z-axis FFT (using scipy or cupy)


**The NUFFT operation is often not enough to provide decent image quality by itself (even with density compensation)**.
For improved image quality, use a Compressed Sensing recon. For doing so, you can check the pysap-mri_ for MRI dedicated solutions and deepinv_ for Deep Learning based solutions.

.. _pysap-mri: https://github.com/CEA-COSMIC/pysap-mri/
.. _Modopt: https://github.com/CEA-COSMIC/ModOpt/
.. _deepinv: https:/github.com/deepinv/deepinv/

Backend Installations
---------------------

To benefit the most from certain backends we recommend to use the following instructions

finufft / cufinufft
~~~~~~~~~~~~~~~~~~~

Those are developed by the `flatiron-institute <https://github.com/flatironinstitute/finufft>`_ and are installable with `pip install finufft` and `pip install cufinufft`.

.. warning::

    for cufinufft, a working installation of CUDA and cupy is required.

mlx-nufft
~~~~~~~~~

mlx-nufft requires an Apple-silicon Mac. Install the optional backend with
``pip install "mri-nufft[mlx-nufft]"`` and select it with
``get_operator("mlx-nufft")``. It supports autodiff with respect to the data
and the trajectory.

gpuNUFFT
~~~~~~~~

an active gpuNUFFT fork is maintained by `chaithyagr <https://github.com/chaithyagr/gpunufft/>`_.


To install it use `pip install gpuNUFFT` or for local development, use the following: 

.. code-block:: sh

    git clone https://github.com/chaythiagr/gpuNUFFT
    cd gpuNUFFT
    python setup.py install

.. warning::

   If you are using ``uv`` as your package installer you will need to do ::

    .. code-block:: sh
    
         uv pip install wheel pip pybind11
         uv pip install mri-nufft[gpunufft] --no-build-isolation
    
BART
~~~~

BART has to be installed separately and `bart` command needs to be runnable from your `PATH`.
See `installation instructions <https://mrirecon.github.io/bart/installation.html>`_


PyNFFT
~~~~~~

PyNFFT requires Cython<3.0.0 to work.  and can be installed using

.. code-block:: sh

    pip install cython<3.0.0 pynfft2


Ducc0
~~~~~

For best performance it is strongly recommended to compile the package
from source instead of using binary wheels:

.. code-block:: sh

    pip install --no-binary ducc0 ducc0


GROG
~~~~

Unlike a classical NUFFT, which evaluates the Fourier transform at each
requested trajectory location, PyGROG's geometric GROG backend maps each
trajectory point to nearby Cartesian grid locations and applies a Cartesian
FFT. Its output therefore contains neighbor-expanded grid coefficients rather
than Fourier samples at the original locations; it is a distinct gridding
approximation, not a drop-in NUFFT replacement. This interface does not apply
calibration-derived GRAPPA interpolation, which is a separate PyGROG workflow.
Install the backend with ``pip install "mri-nufft[grog]"``:

.. code-block:: python

    grog = get_operator("grog")(
        samples,
        shape,
        n_coils=1,
    )


Which backend to use
--------------------

We provided an extensive benchmark on computation and memory usage on https://github.com/mind-inria/mri-nufft-benchmark/

.. tip::

   Overall, we recommend to use ``finufft`` for CPU, and ``cufinufft`` or ``gpunufft`` when CUDA GPU are available.
