"""
Geometric GROG and NUFFT
========================

Compare the geometric sparse Fourier operator provided by PyGROG with a
conventional NUFFT backend. GROG maps trajectory points to nearby Cartesian
grid points, so its k-space representation contains neighbor-expanded samples
and is not interchangeable with Fourier samples evaluated directly at the
original trajectory locations. The displayed adjoint images each come from
their own operator's forward data; visual differences illustrate that the
operators use different sampling representations, not a difference in
reconstruction quality under a shared measurement model.
"""

import matplotlib.pyplot as plt
import numpy as np

from mrinufft import get_operator
from mrinufft.trajectories import initialize_2D_radial

shape = (128, 128)
coords = np.linspace(-1, 1, shape[0], dtype=np.float32)
x, y = np.meshgrid(coords, coords, indexing="ij")
image = (
    np.exp(-((x / 0.55) ** 2 + (y / 0.3) ** 2) * 4)
    + 0.6 * np.exp(-(((x - 0.25) / 0.12) ** 2 + ((y + 0.1) / 0.2) ** 2) * 4)
).astype(np.complex64)
samples = initialize_2D_radial(Nc=48, Ns=128).astype(np.float32)

nufft = get_operator("finufft")(samples, shape)
grog = get_operator("grog")(samples, shape)

nufft_kspace = nufft.op(image)
grog_kspace = grog.op(image)
nufft_adjoint = nufft.adj_op(nufft_kspace)
grog_adjoint = grog.adj_op(grog_kspace)

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, data, title in [
    (axes[0], image, "Input image"),
    (axes[1], nufft_adjoint, "NUFFT adjoint"),
    (axes[2], grog_adjoint, "Geometric GROG adjoint"),
]:
    ax.imshow(np.abs(data), cmap="gray")
    ax.set_title(title)
    ax.axis("off")

axes[3].text(
    0.05,
    0.8,
    f"Original trajectory points: {len(samples.reshape(-1, 2))}\n"
    f"NUFFT output samples: {nufft_kspace.size}\n"
    f"GROG neighbor-expanded samples: {grog_kspace.size}",
    va="top",
)
axes[3].set_title("Different k-space representations")
axes[3].axis("off")
fig.tight_layout()
plt.show()
