"""
Colour deconvolution for H&E (and H-DAB) histology images.

This module exposes a high-level :class:`HEDeconv` class backed by a C/CUDA shared library. A plain dataclass
:class:`DeconvResult` carries the outputs of the deconvolution pipeline.

Typical usage::

    from hedeconv import HEDeconv

    deconv = HEDeconv(use_gpu=None, alpha=1.0, beta=0.15)
    result = deconv(img)                      # img: uint8 RGB ndarray [H x W x 3]
    h_channel = result.haematoxylin           # uint8 [H x W]
    e_channel = result.eosin_dab              # uint8 [H x W]
"""

from __future__ import annotations

import ctypes
import pathlib
from dataclasses import dataclass

import numpy as np

from ._lib_loader import find_lib, load_lib


@dataclass
class DeconvResult:
    """Output of :class:`HEDeconv`.

    :param stainc: Raw stain concentrations produced by the deconvolution.
    :type stainc: numpy.ndarray, float32, shape (H, W, 3)
    :param stain_image: Stain concentrations linearly rescaled to the range ``[0, 255]``.
    :type stain_image: numpy.ndarray, float32, shape (H, W, 3)
    """

    stainc: np.ndarray  # float32 [H x W x 3]: raw stain concentrations
    stain_image: np.ndarray  # float32 [H x W x 3]: concentrations rescaled to [0, 255]

    @property
    def haematoxylin(self) -> np.ndarray:
        """Haematoxylin channel as a greyscale image.

        :return: Haematoxylin stain intensity, cast to unsigned 8-bit integers.
        :rtype: numpy.ndarray, uint8, shape (H, W)
        """

        return self.stain_image[..., 0].astype(np.uint8)

    @property
    def eosin_dab(self) -> np.ndarray:
        """Eosin/DAB channel as a greyscale image.

        :return: Eosin/DAB stain intensity, cast to unsigned 8-bit integers.
        :rtype: numpy.ndarray, uint8, shape (H, W)
        """

        return self.stain_image[..., 1].astype(np.uint8)

    @property
    def residual(self) -> np.ndarray:
        """Residual channel as a greyscale image.

        :return: Residual stain intensity, cast to unsigned 8-bit integers.
        :rtype: numpy.ndarray, uint8, shape (H, W)
        """

        return self.stain_image[..., 2].astype(np.uint8)

    def invert(self, im: np.ndarray) -> np.ndarray:
        """Invert the image.

        :param im: The image to invert.
        :type im: np.ndarray, uint8, shape (H, W)
        :return: The inverted image.
        :rtype: numpy.ndarray, uint8, shape (H, W)
        """

        return 255 - im


class HEDeconv:
    """H&E/H-DAB colour deconvolution backed by a C/CUDA shared library.

    Instantiating this class locates and loads the shared library, queries CUDA availability, and stores
    algorithm hyper-parameters.  The deconvolution itself is triggered by calling the instance as a callable
    (see :meth:`__call__`).

    :param use_gpu: GPU usage policy.  ``True`` requires a CUDA device and raises :exc:`RuntimeError` if none
        is found.  ``False`` forces the CPU path.  ``None`` (default) selects the GPU when available and
        falls back to CPU otherwise.
    :type use_gpu: bool | None
    :param alpha: Percentile used for robust stain-vector estimation. Defaults to ``1.0``.
    :type alpha: float
    :param beta: Optical-density transparency threshold; pixels with OD below this value are excluded from
        stain-vector estimation. Defaults to ``0.15``.
    :type beta: float
    :param lib_path: Explicit filesystem path to the shared library.  When *None* the library is located
        automatically via :func:`._lib_loader.find_lib`.
    :type lib_path: str | None

    :raises RuntimeError: If ``use_gpu=True`` and no CUDA-capable device is found.
    """

    def __init__(
        self,
        use_gpu: bool | None = None,
        alpha: float = 1.0,
        beta: float = 0.15,
        lib_path: str | None = None,
    ):
        path = pathlib.Path(lib_path) if lib_path else find_lib()
        self._lib = load_lib(path)
        self.alpha = float(alpha)
        self.beta = float(beta)

        cuda_ok = bool(self._lib.he_cuda_available())
        if use_gpu is True and not cuda_ok:
            raise RuntimeError("GPU requested but no CUDA device found")
        if use_gpu is None:
            self._use_gpu = 1 if cuda_ok else 0
        else:
            self._use_gpu = int(use_gpu)

    @property
    def cuda_available(self) -> bool:
        """Whether a CUDA-capable device was detected by the shared library.

        :return: ``True`` if the library reports at least one usable CUDA device.
        :rtype: bool
        """

        return bool(self._lib.he_cuda_available())

    def estimate_white(
        self,
        img: np.ndarray,
        percentile: int = 99,
    ) -> np.ndarray:
        """Estimate the background (white) colour from an RGB image.

        The brightest pixels (those above *percentile* in luminance) are averaged to produce a robust
        white-point estimate that can be passed to :meth:`__call__` to override automatic estimation.

        :param img: Input RGB image in unsigned 8-bit format.
        :type img: numpy.ndarray, uint8, shape (H, W, 3)
        :param percentile: Brightness percentile used as the lower bound for selecting background pixels.
            Defaults to ``99``.
        :type percentile: int

        :return: Estimated white-point colour vector.
        :rtype: numpy.ndarray, float32, shape (3,)
        """

        rgb_f32 = _to_float32(img)
        h, w = img.shape[:2]
        white = np.zeros(3, dtype=np.float32)
        self._lib.he_estimate_white(
            rgb_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            percentile,
            white.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )

        return white

    def __call__(
        self,
        img: np.ndarray,
        white: np.ndarray | None = None,
    ) -> DeconvResult:
        """Run the full colour-deconvolution pipeline on an H&E or H-DAB image.

        :param img: Input RGB image.  Accepted dtypes are ``uint8`` and ``float32``; float images are assumed
            to have values in ``[0, 255]`` (images in ``[0, 1]`` are automatically rescaled).
        :type img: numpy.ndarray, shape (H, W, 3)
        :param white: Background colour vector used to normalise optical densities.  When *None* the white
            point is estimated automatically from *img* via :meth:`estimate_white`.
        :type white: numpy.ndarray, float32, shape (3,), or None
        :raises ValueError: If *img* is not a three-channel array of shape ``(H, W, 3)``.
        :raises RuntimeError: If the underlying C library returns a non-zero error code.
        :return: Dataclass containing raw stain concentrations and their ``[0, 255]``-rescaled counterparts.
        :rtype: DeconvResult
        """

        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError(f"Expected [H x W x 3] image, got {img.shape}")

        h, w = img.shape[:2]
        rgb_f32 = _to_float32(img)

        stainc = np.zeros((h, w, 3), dtype=np.float32)
        stain = np.zeros((h, w, 3), dtype=np.float32)

        white_ptr: ctypes.POINTER = None  # type: ignore
        white_arr: np.ndarray | None = None
        if white is not None:
            white_arr = np.ascontiguousarray(white, dtype=np.float32)
            white_ptr = white_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))

        ret = self._lib.he_deconvolve(
            rgb_f32.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            stainc.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            stain.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            h,
            w,
            white_ptr,
            ctypes.c_float(self.alpha),
            ctypes.c_float(self.beta),
            ctypes.c_int(self._use_gpu),
        )
        if ret != 0:
            raise RuntimeError(f"he_deconvolve returned error code {ret}")

        return DeconvResult(stainc=stainc, stain_image=stain)


def _to_float32(img: np.ndarray) -> np.ndarray:
    """Convert an image array to a contiguous ``float32`` array with values in ``[0, 255]``.

    The conversion rules are:

    * ``uint8``: cast directly to ``float32``.
    * floating-point with max <= 1.0: scaled by ``255``.
    * any other floating-point: cast to ``float32`` without rescaling.
    * any other integer dtype: cast to ``float32`` without rescaling.

    :param img: Input image array of any numeric dtype.
    :type img: numpy.ndarray

    :return: C-contiguous ``float32`` image with pixel values in ``[0, 255]``.
    :rtype: numpy.ndarray, float32
    """
    if img.dtype == np.uint8:
        out = img.astype(np.float32)
    elif np.issubdtype(img.dtype, np.floating):
        out = img.astype(np.float32)
        if out.max() <= 1.0:
            out = out * 255.0
    else:
        out = img.astype(np.float32)

    return np.ascontiguousarray(out)
