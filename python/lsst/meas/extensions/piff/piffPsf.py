# This file is part of meas_extensions_piff.
#
# Developed for the LSST Data Management System.
# This product includes software developed by the LSST Project
# (https://www.lsst.org).
# See the COPYRIGHT file at the top-level directory of this distribution
# for details of code ownership.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

__all__ = ["PiffPsf", "isPixelNativeModel", "makePixelFrameImage"]

import pickle
import galsim
import piff
from packaging.version import Version
import numpy as np
from lsst.afw.typehandling import StorableHelperFactory
from lsst.meas.algorithms import ImagePsf
from lsst.afw.image import Image, Color
from lsst.geom import Box2I, Point2I, Extent2I, Point2D
import logging


def isPixelNativeModel(model):
    """Whether a Piff model renders its PSF in the pixel frame of the star,
    independently of the star WCS.

    This is the case of the AIPSF model, whose network encodes and decodes raw
    pixel stamps.  Images of such a model must be drawn in a pixel-scale
    frame rather than through the (possibly rotated or distorted) WCS used
    for the interpolation coordinates.

    Parameters
    ----------
    model : `piff.Model`
        The Piff model.

    Returns
    -------
    pixelNative : `bool`
        Whether the model is pixel-native.
    """
    return hasattr(piff, "AIPSF") and isinstance(model, piff.AIPSF)


def makePixelFrameImage(piffResult, x, y, stampSize):
    """Make the GalSim image on which to draw a pixel-native Piff PSF.

    The image has a plain pixel-scale WCS (the model pixel scale) and is
    centered on the nearest pixel to (x, y), following the Piff convention
    for the automatically created images of `piff.PSF.draw`.

    Parameters
    ----------
    piffResult : `piff.PSF`
        The fitted Piff PSF.
    x, y : `float`
        The position of the PSF in the original image coordinates.
    stampSize : `int`
        The size of the image.

    Returns
    -------
    image : `galsim.Image` or `None`
        The image to pass to `piff.PSF.draw`, or `None` if the model is not
        pixel-native (in which case Piff builds the image itself, with the
        chip WCS).
    """
    if not isPixelNativeModel(piffResult.model):
        return None
    image = galsim.Image(stampSize, stampSize, dtype=float,
                         wcs=galsim.PixelScale(piffResult.model.scale))
    xcen = int(np.ceil(x - (0.5 if stampSize % 2 == 1 else 0)))
    ycen = int(np.ceil(y - (0.5 if stampSize % 2 == 1 else 0)))
    image.setCenter(xcen, ycen)
    return image


class PiffPsf(ImagePsf):
    """A PSF backed by a fitted Piff PSF.

    Parameters
    ----------
    width, height : `int`
        The size of the PSF images (must be equal).
    piffResult : `piff.PSF`
        The fitted Piff PSF.  Its ``wcs`` dict must have a single entry, unless
        ``chipnum`` is given.
    log : `logging.Logger`, optional
        Logger.
    chipnum : `int`, optional
        The chipnum (key of ``piffResult.wcs``) of the detector this PSF
        belongs to, for a Piff result that knows several detectors.
    """
    _factory = StorableHelperFactory(
        "lsst.meas.extensions.piff.piffPsf",
        "PiffPsf"
    )

    def __init__(self, width, height, piffResult, log=None, chipnum=None):
        assert width == height
        ImagePsf.__init__(self)
        self.width = width
        self.height = height
        self.dimensions = Extent2I(width, height)
        self._piffResult = piffResult
        self._chipnum = chipnum
        self._averagePosition = None
        self._averageColor = None
        self.log = log or logging.getLogger(__name__)

        try:
            color_type = [s.data.properties['colorType'] for s in self._piffResult.stars
                          if not s.is_flagged and not s.is_reserve]
            color_type = list(set(color_type))
            if len(color_type) > 1:
                self.log.warning(f"More than one color type was given during training: {color_type}")
                self._color_type = None
            else:
                self._color_type = color_type[0]
        except Exception:
            self._color_type = None

    @property
    def piffResult(self):
        return self._piffResult

    @property
    def chipnum(self):
        return self._chipnum

    # Storable overrides

    def isPersistable(self):
        return True

    def _getPersistenceName(self):
        return "PiffPsf"

    def _getPythonModule(self):
        return "lsst.meas.extensions.piff.piffPsf"

    def _write(self):
        if self._chipnum is None:
            return pickle.dumps((self.width, self.height, self._piffResult))
        return pickle.dumps((self.width, self.height, self._piffResult, self._chipnum))

    @staticmethod
    def _read(pkl):
        unpickled = pickle.loads(pkl)
        width, height, piffResult = unpickled[:3]
        chipnum = unpickled[3] if len(unpickled) > 3 else None
        # We need to do surgery on pickles created with earlier versions of
        # piff when using piff version 1.4 or later.
        if Version(piff.version) >= Version("1.4"):
            if not hasattr(piffResult, "_num"):
                piffResult._num = None
                piffResult.model._num = None
                piffResult.model._fit_flux = None
                piffResult.interp._num = None
        if not hasattr(piffResult.model, "_maxk"):
            piffResult.model._maxk = 0
        if not hasattr(piffResult.model, "_stepk"):
            piffResult.model._stepk = 0
        return PiffPsf(width, height, piffResult, chipnum=chipnum)

    # ImagePsf overrides

    def __deepcopy__(self, meta=None):
        return PiffPsf(self.width, self.height, self._piffResult, chipnum=self._chipnum)

    def resized(self, width, height):
        assert width == height
        return PiffPsf(width, height, self._piffResult, chipnum=self._chipnum)

    def _doComputeImage(self, position, color):
        return self._doImage(position, center=None, color=color)

    def _doComputeKernelImage(self, position, color):
        return self._doImage(position, center=True, color=color)

    def _doComputeBBox(self, position, color):
        return self._doBBox(Point2I(0, 0), center=True)

    def getAveragePosition(self):
        if self._averagePosition is None:
            usedStars = [s for s in self._piffResult.stars
                         if not s.is_flagged and not s.is_reserve]
            if len(usedStars) > 0:
                x = np.mean([s.image_pos.x for s in usedStars])
                y = np.mean([s.image_pos.y for s in usedStars])
            else:
                # A detector of a multi-detector fit may have no star of its
                # own; the PSF is still defined there, so use the center of
                # the frozen interpolation grid if there is one.
                center = getattr(self._piffResult.interp, "center", None)
                if center is not None:
                    x, y = center
                else:
                    x, y = np.nan, np.nan
            self._averagePosition = Point2D(x, y)
        return self._averagePosition

    def getAverageColor(self):
        if self._averageColor is None:
            if 'colorValue' in self._piffResult.interp_property_names:
                c = np.nanmean([s.data.properties['colorValue'] for s in self._piffResult.stars
                                if not s.is_flagged and not s.is_reserve])
                self._averageColor = Color(colorValue=c, colorType=self._color_type)
            else:
                self._averageColor = Color()  # set value to nan.
        return self._averageColor

    # Internal private methods

    def _doImage(self, position, center, color=None):
        # Follow Piff conventions for center.
        # None => draw as if star at position
        # True => draw in center of image
        if 'colorValue' in self._piffResult.interp_property_names:
            if color is None or color.isIndeterminate():
                meanColor = np.nan
                if self._averageColor is None:
                    meanColor = self.getAverageColor().getColorValue()
                else:
                    meanColor = self._averageColor.getColorValue()
                kwargs = {'colorValue': meanColor}
                # PSF model need a color information.
                # Set to mean color from PSF fit right now.
            else:
                ctype = color.getColorType()
                if self._color_type != color.getColorType():
                    raise ValueError(f"Invalid Color type. Need {self._color_type} but {ctype} is provided")
                kwargs = {'colorValue': color.getColorValue()}
        else:
            kwargs = {}
        # Pixel-native models (AIPSF) are drawn in the pixel frame: the chip
        # WCS is only used by Piff for the interpolation coordinates.
        image = makePixelFrameImage(self._piffResult, position.x, position.y, self.width)
        gsimg = self._piffResult.draw(
            position.x, position.y, stamp_size=self.width, center=center,
            chipnum=self._chipnum, image=image, **kwargs,
        )
        bbox = self._doBBox(position, center)
        img = Image(bbox, dtype=np.float64)
        img.array[:] = gsimg.array
        img.array /= np.sum(img.array)
        return img

    def _doBBox(self, position, center):
        origin = -(self.dimensions//2)
        if center is None:
            origin = Point2I(position) + origin
        return Box2I(Point2I(origin), self.dimensions)
