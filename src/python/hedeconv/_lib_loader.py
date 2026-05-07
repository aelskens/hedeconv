"""
Shared-library discovery and loading for the ``hedeconv`` C/CUDA backend.

This module is an internal helper; end users should interact with the public API exposed by
:mod:`hedeconv` rather than importing from here directly.  Two functions are provided:

* :func:`find_lib`: searches a prioritised list of candidate paths for the compiled shared library.
* :func:`load_lib`: loads the library with :mod:`ctypes` and attaches type signatures to every
  exported symbol consumed by this package.

The search order used by :func:`find_lib` is:

1. The path given by the ``HEDECONV_LIB`` environment variable (if set).
2. The package directory (the location of this file), covering ``pip install`` and manual-copy layouts.
3. A ``build/`` directory at the repository root, covering in-tree CMake builds.
"""

import ctypes
import os
import pathlib


def find_lib() -> pathlib.Path:
    """Search for the ``libhedeconv`` shared library in a prioritised list of candidate locations.

    The following locations are checked in order:

    1. The path given by the ``HEDECONV_LIB`` environment variable (highest priority; checked only when
       the variable is set).
    2. The package directory (the directory containing this file), covers ``pip install`` and
       manual-copy layouts.  Both Unix (``.so``, ``.dylib``) and Windows (``.dll``) filenames are
       tried.
    3. A ``build/`` directory three levels above the package directory, covers an in-tree CMake build
       at the repository root.  The Windows variant additionally checks the ``build/Release/``
       sub-directory produced by multi-config generators.

    :raises FileNotFoundError: If no candidate path exists.  The error message includes the CMake
        build command and the name of the environment variable that can be used to override the search.
    :return: Path to the first existing shared-library file found.
    :rtype: pathlib.Path
    """

    candidates = [
        # Alongside this file (after `pip install` or manual copy)
        pathlib.Path(__file__).parent / "libhedeconv.so",
        pathlib.Path(__file__).parent / "libhedeconv.dylib",
        pathlib.Path(__file__).parent / "hedeconv.dll",
        # Build tree at repo root (convenient during development)
        pathlib.Path(__file__).parents[3] / "build" / "libhedeconv.so",
        pathlib.Path(__file__).parents[3] / "build" / "libhedeconv.dylib",
        pathlib.Path(__file__).parents[3] / "build" / "Release" / "hedeconv.dll",
    ]
    env_path = os.environ.get("HEDECONV_LIB")
    if env_path:
        candidates.insert(0, pathlib.Path(env_path))

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "libhedeconv shared library not found.\n"
        "Build it first:  cmake -B build && cmake --build build\n"
        "Or set the HEDECONV_LIB environment variable to its path."
    )


def load_lib(path: pathlib.Path) -> ctypes.CDLL:
    """Load the ``hedeconv`` shared library and bind :mod:`ctypes` type signatures to its exports.

    The following C symbols are bound:

    ``he_deconvolve(rgb_in, stainc_out, stain_out, H, W, white, alpha, beta, use_gpu) -> int``
        Full colour-deconvolution pipeline.  Returns ``0`` on success, non-zero on failure.

    ``he_cuda_available(void) -> int``
        Returns ``1`` if a CUDA-capable device is present, ``0`` otherwise.

    ``he_estimate_white(rgb_in, H, W, percentile, white_out) -> void``
        Estimates the background (white-point) colour from a float32 RGB buffer.

    :param path: Filesystem path to the shared library (``.so``, ``.dylib``, or ``.dll``).
    :type path: pathlib.Path
    :raises OSError: If :func:`ctypes.CDLL` cannot open the library (e.g. missing system
        dependencies or ABI mismatch).
    :return: Loaded library object with fully annotated exported symbols.
    :rtype: ctypes.CDLL
    """

    lib = ctypes.CDLL(str(path))

    # int he_deconvolve(rgb_in, stainc_out, stain_out, H, W, white, alpha, beta, use_gpu)
    lib.he_deconvolve.restype = ctypes.c_int
    lib.he_deconvolve.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # rgb_in
        ctypes.POINTER(ctypes.c_float),  # stainc_out
        ctypes.POINTER(ctypes.c_float),  # stain_out
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.POINTER(ctypes.c_float),  # white (nullable)
        ctypes.c_float,  # alpha
        ctypes.c_float,  # beta
        ctypes.c_int,  # use_gpu
    ]

    # int he_cuda_available(void)
    lib.he_cuda_available.restype = ctypes.c_int
    lib.he_cuda_available.argtypes = []

    # void he_estimate_white(rgb_in, H, W, percentile, white_out)
    lib.he_estimate_white.restype = None
    lib.he_estimate_white.argtypes = [
        ctypes.POINTER(ctypes.c_float),  # rgb_in
        ctypes.c_int,  # H
        ctypes.c_int,  # W
        ctypes.c_int,  # percentile
        ctypes.POINTER(ctypes.c_float),  # white_out
    ]

    return lib
