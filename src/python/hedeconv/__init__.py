"""
hedeconv: Python wrapper around the libhedeconv shared library.

Usage
-----
>>> import numpy as np
>>> from hedeconv import HEDeconv
>>>
>>> deconv = HEDeconv()          # auto-selects GPU if available
>>> img = np.random.randint(0, 255, (512, 512, 3), dtype=np.uint8)
>>>
>>> result = deconv(img)
>>> hem = result.haematoxylin    # uint8 grayscale  [H x W]
>>> eos = result.eosin_dab       # uint8 grayscale  [H x W]
>>> stainc = result.stainc       # float32 [H x W x 3]  (raw concentrations)
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("hedeconv")
except PackageNotFoundError:
    __version__ = "dev"

from .core import DeconvResult, HEDeconv
