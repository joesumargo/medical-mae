"""
Readers for the two cube formats of HeiPorSPECTRAL (https://spectralverse-heidelberg.org/HeiPorSPECTRAL/):

  <root>/data/subjects/PXXX/<timestamp>/<timestamp>_SpecCube.dat   raw cube
  <root>/intermediates/preprocessing/L1/PXXX#<timestamp>.blosc     L1-normalised float16 cube

Every cube is (height, width, channels) = (480, 640, 100), 500-1000 nm.
"""

import pickle

import numpy as np


class _BloscHeaderUnpickler(pickle.Unpickler):
    """The .blosc header is a pickled (shape, dtype) tuple; allow nothing but numpy dtypes."""

    def find_class(self, module, name):
        if (module, name) == ("numpy", "dtype"):
            return np.dtype
        raise pickle.UnpicklingError(f"unexpected global {module}.{name} in blosc header")


def read_blosc_array(path):
    """Reads a single-array .blosc file as written by htc's `compress_file`."""
    import blosc

    with open(path, "rb") as f:
        meta = _BloscHeaderUnpickler(f).load()
        if not isinstance(meta, tuple):
            raise ValueError(f"{path} holds a dict of arrays, expected a single array")
        shape, dtype = meta
        data = blosc.decompress(f.read())
    return np.frombuffer(data, dtype=dtype).reshape(shape)


def read_spec_cube(path):
    """
    Reads a Tivita `*_SpecCube.dat` file as a (480, 640, 100) array.

    The file starts with three big-endian int32 values (the stored shape, (640, 480, 100)),
    followed by big-endian float32 reflectance values. Same layout handling as htc's `read_tivita_hsi`.
    """
    shape = np.fromfile(path, dtype=">i4", count=3)
    cube = np.fromfile(path, dtype=">f4", offset=12).reshape(*shape)
    cube = np.flip(cube, axis=1)  # match RGB image coordinates
    return np.swapaxes(cube, 0, 1)  # (height, width, channels)
