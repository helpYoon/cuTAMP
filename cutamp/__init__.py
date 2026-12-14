import torch

from cutamp._curobo_internals import install_curobo_patches

install_curobo_patches()

# Batched LU solves go to cuSOLVER instead of MAGMA, which a recorded CUDA graph cannot hold.
torch.backends.cuda.preferred_linalg_library("cusolver")
