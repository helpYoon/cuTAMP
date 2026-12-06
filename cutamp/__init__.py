import torch

from cutamp._curobo_internals import install_curobo_patches

install_curobo_patches()

# A stepped plan's constraint projection solves batched 18 by 18 systems inside a recorded GPU graph
# (cutamp/optimization/ik/pose_constraints.py). By default this torch (2.9.1) hands batched LU factorizations above 16
# by 16 to MAGMA, which a recording cannot hold; with this preference they take cuBLAS's batched routine, as the smaller
# ones already do. Set here, for the whole process and whether or not graphs are on, so that every run solves with the
# same routine.
torch.backends.cuda.preferred_linalg_library("cusolver")
