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

__all__ = ["PiffPsf"]

import pickle
import galsim
import piff
from packaging.version import Version
import numpy as np
from lsst.afw.typehandling import StorableHelperFactory
from lsst.meas.algorithms import ImagePsf
from lsst.afw.image import Image, Color
from lsst.afw.detection import InvalidPsfError
from lsst.geom import Box2I, Point2I, Extent2I, Point2D
import logging


class PiffPsf(ImagePsf):
    _factory = StorableHelperFactory(
        "lsst.meas.extensions.piff.piffPsf",
        "PiffPsf"
    )

    def __init__(self, width, height, piffResult, log=None):
        assert width == height
        for name, value in (("width", width), ("height", height)):
            if value <= 0 or value % 2 != 1:
                raise ValueError(f"{name} must be a positive odd integer; got {value}.")
        ImagePsf.__init__(self)
        self.width = width
        self.height = height
        self.dimensions = Extent2I(width, height)
        self._piffResult = piffResult
        self._averagePosition = None
        self._averageColor = None
        self.log = log or logging.getLogger(__name__)

        self._color_type = None
        if self.hasColor:
            # PiffPsfDeterminerTask enforces a single colorType on all stars.
            self._color_type = self._piffResult.stars[0].data.properties['colorType']

    @property
    def piffResult(self):
        return self._piffResult

    @property
    def hasColor(self):
        """Whether this PSF model includes a color dependence (`bool`).

        True if ``colorValue`` was one of the interpolation keys of the Piff
        fit, i.e. the chromatic fit was actually done. When False, any color
        passed to the ``compute*`` methods is ignored.
        """
        return 'colorValue' in self._piffResult.interp_property_names

    # Storable overrides

    def isPersistable(self):
        return True

    def _getPersistenceName(self):
        return "PiffPsf"

    def _getPythonModule(self):
        return "lsst.meas.extensions.piff.piffPsf"

    def _write(self):
        return pickle.dumps((self.width, self.height, self._piffResult))

    @staticmethod
    def _read(pkl):
        width, height, piffResult = pickle.loads(pkl)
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
        return PiffPsf(width, height, piffResult)

    # ImagePsf overrides

    def __deepcopy__(self, meta=None):
        return PiffPsf(self.width, self.height, self._piffResult)

    def resized(self, width, height):
        assert width == height
        return PiffPsf(width, height, self._piffResult)

    def _doComputeBBox(self, position, color):
        return Box2I(Point2I(-(self.dimensions // 2)), self.dimensions)

    def _doComputeKernelImage(self, position, color):
        bbox = self.computeKernelBBox(position, color)
        # For center=True, Piff's bbox matches ours, so we let it allocate
        # the image.
        gsimg = self._piffResult.draw(position.x, position.y,
                                      stamp_size=self.width, center=True,
                                      **self._color_kwargs(color))
        return self._finish_galsim_image(gsimg, bbox, position)

    def _doComputeImage(self, position, color):
        bbox = self.computeImageBBox(position, color)
        # We supply the bounds and an image to fill to make sure we don't
        # assume Piff's rounding behavior.
        gsimg = galsim.Image(self.width, self.height, dtype=np.float64,
                             xmin=bbox.x.min, ymin=bbox.y.min)
        gsimg = self._piffResult.draw(position.x, position.y,
                                      stamp_size=self.width,
                                      center=(position.x, position.y),
                                      image=gsimg, **self._color_kwargs(color))
        return self._finish_galsim_image(gsimg, bbox, position)

    def getAveragePosition(self):
        if self._averagePosition is None:
            x = np.mean([s.image_pos.x for s in self._piffResult.stars
                         if not s.is_flagged and not s.is_reserve])
            y = np.mean([s.image_pos.y for s in self._piffResult.stars
                         if not s.is_flagged and not s.is_reserve])
            self._averagePosition = Point2D(x, y)
        return self._averagePosition

    def getAverageColor(self):
        if self._averageColor is None:
            if self.hasColor:
                c = np.nanmean([s.data.properties['colorValue'] for s in self._piffResult.stars
                                if not s.is_flagged and not s.is_reserve])
                self._averageColor = Color(colorValue=c, colorType=self._color_type)
            else:
                self._averageColor = Color()  # set value to nan.
        return self._averageColor

    def _color_kwargs(self, color):
        """The color keywords for ``piff.PSF.draw``, or empty if the model has
        no color dependence.
        """
        if not self.hasColor:
            return {}
        if color is None or color.isIndeterminate():
            # The PSF model needs color information; use the mean from the fit.
            if self._averageColor is None:
                meanColor = self.getAverageColor().getColorValue()
            else:
                meanColor = self._averageColor.getColorValue()
            return {"colorValue": meanColor}
        ctype = color.getColorType()
        if self._color_type != ctype:
            raise ValueError(f"Invalid Color type. Need {self._color_type} but {ctype} is provided")
        return {"colorValue": color.getColorValue()}

    @staticmethod
    def _finish_galsim_image(gsimg, bbox, position):
        """Flux-normalize a GalSim image and convert it to an lsst.afw one."""
        flux = np.sum(gsimg.array)
        if not (0.0 < flux < np.inf):
            raise InvalidPsfError(
                f"Invalid PSF rendered at ({position.x}, {position.y}) with total flux {flux}."
            )
        gsimg.array[...] /= flux
        result = Image(gsimg.array, xy0=bbox.getMin(), dtype=np.float64)
        assert result.getBBox() == bbox, "Should be guaranteed by caller."
        return result
