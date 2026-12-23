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

__all__ = ["PiffPsfDeterminerConfig", "PiffPsfDeterminerTask"]

import numpy as np
import piff
import galsim
import re
import logging
import yaml

import lsst.utils.logging
from lsst.afw.cameraGeom import PIXELS, FIELD_ANGLE
import lsst.pex.config as pexConfig
import lsst.pipe.base as pipeBase
import lsst.meas.algorithms as measAlg
from lsst.meas.algorithms.psfDeterminer import BasePsfDeterminerTask
from lsst.pipe.base import AlgorithmError
from .piffPsf import PiffPsf, isPixelNativeModel
from .piffTrainingSample import PiffTrainingSampleTask
from .wcs_wrapper import CelestialWcsWrapper, UVWcsWrapper


def _validateGalsimInterpolant(name: str) -> bool:
    """A helper function to validate the GalSim interpolant at config time.

    Parameters
    ----------
    name : str
        The name of the interpolant to use from GalSim.  Valid options are:
            galsim.Lanczos(N) or Lancsos(N), where N is a positive integer
            galsim.Linear
            galsim.Cubic
            galsim.Quintic
            galsim.Delta
            galsim.Nearest
            galsim.SincInterpolant

    Returns
    -------
    is_valid : bool
        Whether the provided interpolant name is valid.
    """
    # First, check if ``name`` is a valid Lanczos interpolant.
    for pattern in (re.compile(r"Lanczos\(\d+\)"), re.compile(r"galsim.Lanczos\(\d+\)"),):
        match = re.match(pattern, name)  # Search from the start of the string.
        if match is not None:
            # Check that the pattern is also the end of the string.
            return match.end() == len(name)

    # If not, check if ``name`` is any other valid GalSim interpolant.
    names = {f"galsim.{interp}" for interp in
             ("Cubic", "Delta", "Linear", "Nearest", "Quintic", "SincInterpolant")
             }
    return name in names


class PiffTooFewGoodStarsError(AlgorithmError):
    """Raised if too few good stars are available for PSF determination.

    Parameters
    ----------
    num_good_stars : `int`
        Number of good stars used for PSF determination.
    poly_ndim : `int`
        Number of dependency parameters (dimensions) used in
        polynomial fitting (0 for a non-polynomial interpolation).
    minimum_dof : `int`
        Minimum number of degree of freedom to do the fit.
    """

    def __init__(
        self,
        num_good_stars,
        minimum_dof,
        poly_ndim,
    ):
        self._num_good_stars = num_good_stars
        self._poly_ndim = poly_ndim
        self._minimum_dof = minimum_dof
        super().__init__(
            f"Failed to determine piff psf: too few good stars ({num_good_stars}) and minimum dof to fit "
            f"a {poly_ndim} order polynomial is {minimum_dof}."
        )

    @property
    def metadata(self):
        return {
            "num_good_stars": self._num_good_stars,
            "poly_ndim": self._poly_ndim,
            "minimum_dof": self._minimum_dof,
        }


class PiffPsfDeterminerConfig(BasePsfDeterminerTask.ConfigClass):
    modelType = pexConfig.ChoiceField[str](
        doc="Piff model to use to describe the PSF at a single position. "
        "Ignored if piffPsfConfigYaml is set.",
        allowed=dict(
            pixelGrid="Piff PixelGrid model.",
            aipsf="Piff AIPSF model: a pre-trained convolutional autoencoder whose "
                  "latent space is interpolated across the field. Requires "
                  "aipsfModelFile to be set.",
        ),
        default="pixelGrid",
    )
    aipsfModelFile = pexConfig.Field[str](
        doc="Path to the trained AIPSF checkpoint file (.pth), as written by the "
        "Piff trainify executable. Required if modelType is 'aipsf'; ignored "
        "otherwise.",
        default=None,
        optional=True,
    )
    aipsfBackgroundFitMode = pexConfig.ChoiceField[str](
        doc="Mode of the per-star amplitude+background diagnostic fit stored by "
        "the AIPSF model in the star properties ('aipsf_a'/'aipsf_b'). Should "
        "match the fit_background_mode used at training. Only used if modelType "
        "is 'aipsf'.",
        allowed=dict(
            free="Fit the amplitude and the background as two free parameters.",
            normalized="One-parameter fit with the amplitude tied to the "
                       "background by the stamp sum (a = sum(data) - Npix*b).",
        ),
        default="free",
    )
    aipsfLatentErrors = pexConfig.ChoiceField[str](
        doc="How the AIPSF model estimates the uncertainties of the latent "
        "parameters, which the Gaussian process latent interpolation uses as "
        "per-star errors. Only used if modelType is 'aipsf'.",
        allowed=dict(
            jacobian="Propagate the pixel noise of the stamp (from its weight map) "
                     "through the encoder to first order.",
            none="Do not estimate them; gpWhiteNoise is then the only noise term "
                 "of the Gaussian process.",
        ),
        default="jacobian",
    )
    latentInterp = pexConfig.ChoiceField[str](
        doc="Spatial interpolation of the AIPSF latent space. Only used if "
        "modelType is 'aipsf'; ignored if piffPsfConfigYaml is set.",
        allowed=dict(
            polynomial="Piff Polynomial interpolation of order spatialOrder "
                       "(regresses against the star (u, v) positions).",
            gp="Piff Gaussian process interpolation (GPInterp) of the latent "
               "space, configured by the gp* fields. With "
               "useCoordinates='field' this can be fit over the full focal "
               "plane at once (see PiffPsfDeterminerTask.fitPiffStars).",
        ),
        default="polynomial",
    )
    gpOptimizer = pexConfig.ChoiceField[str](
        doc="Kernel determination method of the Gaussian process latent "
        "interpolation. Only used if latentInterp is 'gp'.",
        allowed={
            "empirical-2pcf": "Use the measured 2-point correlation function "
                              "directly as the kernel, with no hyperparameter "
                              "fit (TURBO-GP, RTN-129). Needs enough stars to "
                              "measure a 2-point correlation function (a full "
                              "focal plane rather than a single detector).",
            "anisotropic": "Fit the hyperparameters of gpKernel on the measured "
                           "anisotropic 2-point correlation function.",
            "isotropic": "Fit the hyperparameters of gpKernel on the measured "
                         "isotropic 2-point correlation function.",
            "likelihood": "Fit the hyperparameters of gpKernel by maximum "
                          "likelihood.",
            "none": "Use gpKernel as is, without any hyperparameter fit.",
        },
        default="empirical-2pcf",
    )
    gpKernel = pexConfig.Field[str](
        doc="Kernel of the Gaussian process latent interpolation, as a string "
        "evaluated by treegp (e.g. 'RBF(600.)', with the correlation length in "
        "the units of the interpolation coordinates). Only used if latentInterp "
        "is 'gp' and gpOptimizer is not 'empirical-2pcf' (which builds its own "
        "kernel); the Piff default (RBF(1)) is used if not set.",
        default=None,
        optional=True,
    )
    gpWhiteNoise = pexConfig.Field[float](
        doc="Additional uncorrelated noise (sigma, in latent units) added in "
        "quadrature to the latent uncertainties in the Gaussian process latent "
        "interpolation. It is the only noise term if aipsfLatentErrors is "
        "'none', and otherwise a floor for the model error of the encoder. "
        "Only used if latentInterp is 'gp'.",
        default=0.0,
    )
    gpMaxSep = pexConfig.Field[float](
        doc="Maximum separation between pairs in the 2-point correlation "
        "function of the latent parameters, in the units of the interpolation "
        "coordinates (pixels for useCoordinates='pixel', arcsec otherwise). For "
        "gpOptimizer='empirical-2pcf' this is also the half width of the "
        "2-point correlation function grid used as the kernel. If not set, "
        "treegp picks it from the extent of the stars. Only used if "
        "latentInterp is 'gp'.",
        default=None,
        optional=True,
    )
    gpPixelSize = pexConfig.Field[float](
        doc="Pixel size of the 2-point correlation function grid used as the "
        "kernel, in the units of the interpolation coordinates. If not set, "
        "treegp picks it from the star density. Only used if latentInterp is "
        "'gp' and gpOptimizer is 'empirical-2pcf'.",
        default=None,
        optional=True,
    )
    gpPowerThreshold = pexConfig.Field[float](
        doc="Signal-to-noise threshold below which Fourier modes of the measured "
        "2-point correlation function are set to zero. Only used if latentInterp "
        "is 'gp' and gpOptimizer is 'empirical-2pcf'.",
        default=2.5,
    )
    gpApodize = pexConfig.Field[bool](
        doc="Whether to apodize the measured 2-point correlation function before "
        "taking its Fourier transform. Only used if latentInterp is 'gp' and "
        "gpOptimizer is 'empirical-2pcf'.",
        default=True,
    )
    gpApodWindow = pexConfig.ChoiceField[str](
        doc="Apodization window function. Only used if latentInterp is 'gp' and "
        "gpOptimizer is 'empirical-2pcf'.",
        allowed={
            "hann": "Hann window; gentler taper at the price of more spectral leakage.",
            "blackman-harris": "Blackman-Harris window, as used in Gomes et al. 2025.",
        },
        default="hann",
    )
    gpApodRadius = pexConfig.Field[float](
        doc="Separation where the apodization window reaches zero, in the units "
        "of the interpolation coordinates. If not set, the window reaches zero "
        "at gpMaxSep. Only used if latentInterp is 'gp' and gpOptimizer is "
        "'empirical-2pcf'.",
        default=None,
        optional=True,
    )
    gpApodAnisotropy = pexConfig.ChoiceField[str](
        doc="Anisotropy of the apodization window. Only used if latentInterp is "
        "'gp' and gpOptimizer is 'empirical-2pcf'.",
        allowed={
            "auto": "Measure the anisotropy of the 2-point correlation function "
                    "with adaptive weighted second moments and use a matched "
                    "elliptical window.",
            "none": "Isotropic apodization window.",
        },
        default="auto",
    )
    gpApodGScale = pexConfig.Field[float](
        doc="Factor multiplying the measured anisotropy of the apodization window "
        "when gpApodAnisotropy is 'auto'. Only used if latentInterp is 'gp' and "
        "gpOptimizer is 'empirical-2pcf'.",
        default=1.0,
    )
    gpMinStars = pexConfig.Field[int](
        doc="Minimum number of good stars required for the Gaussian process "
        "latent interpolation (there is no lower-order fallback for it). Only "
        "used if latentInterp is 'gp'.",
        default=20,
    )
    detectorGridSpacing = pexConfig.Field[int](
        doc="Spacing in pixels of the grid on which a multi-detector PSF fit is "
        "frozen to build the PSF object of each detector (see "
        "PiffPsfDeterminerTask.makePiffPsf). The PSF parameters are "
        "interpolated bilinearly between the grid nodes.",
        default=256,
    )
    detectorGridMargin = pexConfig.Field[int](
        doc="Margin in pixels by which the frozen per-detector grid extends "
        "beyond the detector bounding box.",
        default=256,
    )
    spatialOrderPerBand = pexConfig.DictField(
        doc="Per-band spatial order for PSF kernel creation. "
        "Ignored if piffPsfConfigYaml is set.",
        keytype=str,
        itemtype=int,
        default={},
    )
    spatialOrder = pexConfig.Field[int](
        doc="Spatial order for PSF kernel creation. "
        "Ignored if piffPsfConfigYaml is set or if the current "
        "band is in the spatialOrderPerBand dict config.",
        default=2,
    )
    piffBasisPolynomialSolver = pexConfig.ChoiceField[str](
        doc="Solver to solve linear algebra for "
        "the spatial interpolation of the PSF. "
        "Ignore if piffPsfConfigYaml is not None.",
        allowed=dict(
            scipy="Default solver using scipy.",
            cpp="C++ solver using eigen.",
            jax="JAX solver.",
            qr="QR decomposition using scipy/numpy.",
        ),
        default="scipy",
    )
    piffPixelGridFitCenter = pexConfig.Field[bool](
        doc="PixelGrid can re-estimate center if this option is True. "
        "Will use provided centroid if set to False. Default in Piff "
        "is set to True. Depends on how input centroids can be trust. "
        "Ignore if piffPsfConfigYaml is not None.",
        default=True
    )
    samplingSize = pexConfig.Field[float](
        doc="Resolution of the internal PSF model relative to the pixel size; "
        "e.g. 0.5 is equal to 2x oversampling. This affects only the size of "
        "the PSF model stamp if piffPsfConfigYaml is set.",
        default=1,
    )
    modelSize = pexConfig.Field[int](
        doc="Internal model size for PIFF (typically odd, but not enforced). "
        "Partially ignored if piffPsfConfigYaml is set.",
        default=25,
    )
    outlierNSigma = pexConfig.Field[float](
        doc="n sigma for chisq outlier rejection. "
        "Ignored if piffPsfConfigYaml is set.",
        default=4.0
    )
    outlierMaxRemove = pexConfig.Field[float](
        doc="Max fraction of stars to remove as outliers each iteration. "
        "Ignored if piffPsfConfigYaml is set.",
        default=0.05
    )
    maxSNR = pexConfig.Field[float](
        doc="Rescale the weight of bright stars such that their SNR is less "
            "than this value.",
        default=200.0
    )
    zeroWeightMaskBits = pexConfig.ListField[str](
        doc="List of mask bits for which to set pixel weights to zero.",
        default=['BAD', 'CR', 'INTRP', 'SAT', 'SUSPECT', 'NO_DATA']
    )
    minimumUnmaskedFraction = pexConfig.Field[float](
        doc="Minimum fraction of unmasked pixels required to use star.",
        default=0.5
    )
    useColor = pexConfig.Field[bool](
        doc="Use color information to correct for amtospheric turbulences and "
            "differential chromatic refraction."
            "Ignored if piffPsfConfigYaml is set.",
        default=False,
    )
    color = pexConfig.DictField(
        doc="The bands to use for calculating color."
        "Ignored if piffPsfConfigYaml is set.",
        default={},
        keytype=str,
        itemtype=str,
    )
    colorOrder = pexConfig.Field[int](
        doc="Color order for PSF kernel creation. "
        "Ignored if piffPsfConfigYaml is set.",
        default=1,
    )
    interpolant = pexConfig.Field[str](
        doc="GalSim interpolant name for Piff to use. "
            "Options include 'Lanczos(N)', where N is an integer, along with "
            "galsim.Cubic, galsim.Delta, galsim.Linear, galsim.Nearest, "
            "galsim.Quintic, and galsim.SincInterpolant. Ignored if "
            "piffPsfConfigYaml is set.",
        check=_validateGalsimInterpolant,
        default="Lanczos(11)",
    )
    zerothOrderInterpNotEnoughStars = pexConfig.Field[bool](
        doc="If True, use zeroth order interpolation if not enough stars are found.",
        default=False
    )
    debugStarData = pexConfig.Field[bool](
        doc="Include star images used for fitting in PSF model object.",
        default=False
    )
    useCoordinates = pexConfig.ChoiceField[str](
        doc="Which spatial coordinates to regress against in PSF modeling. "
        "'field' is the only choice usable for a multi-detector (full focal "
        "plane) fit, since the field angles of all detectors share one frame.",
        allowed=dict(
            pixel='Regress against pixel coordinates',
            field='Regress against field angles',
            sky='Regress against RA/Dec'
        ),
        default='pixel'
    )
    piffMaxIter = pexConfig.Field[int](
        doc="Maximum iteration while doing outlier rejection."
        "Might be overwrite if zerothOrderInterpNotEnoughStars is True and "
        "ignore if piffPsfConfigYaml is not None.",
        default=15
    )
    piffLoggingLevel = pexConfig.RangeField[int](
        doc="PIFF-specific logging level, from 0 (least chatty) to 3 (very verbose); "
            "note that logs will come out with unrelated notations (e.g. WARNING does "
            "not imply a warning.)",
        default=0,
        min=0,
        max=3,
    )
    piffPsfConfigYaml = pexConfig.Field[str](
        doc="Configuration file for PIFF in YAML format. This overrides many "
        "other settings in this config and is not validated ahead of runtime.",
        default=None,
        optional=True,
    )
    writeTrainingSet = pexConfig.Field[bool](
        doc="Write a PSF training sample (star stamps, PSF model predictions, and "
        "positions) via the trainingSample subtask after the PSF fit.",
        default=False,
    )
    trainingSample = pexConfig.ConfigurableField(
        target=PiffTrainingSampleTask,
        doc="Subtask that writes the PSF training sample. Only used if "
        "writeTrainingSet is True.",
    )

    def setDefaults(self):
        super().setDefaults()
        # stampSize should be at least 25 so that
        # i) aperture flux with 12 pixel radius can be compared to PSF flux.
        # ii) fake sources injected to match the 12 pixel aperture flux get
        #     measured correctly
        # stampSize should also be at least sqrt(2)*modelSize/samplingSize so
        # that rotated images have support in the model

        self.stampSize = 27
        # Resize the stamp to accommodate the model, but only if necessary.
        if self.useCoordinates == "sky":
            self.stampSize = max(25, 2*int(0.5*self.modelSize*np.sqrt(2)/self.samplingSize) + 1)

    def validate(self):
        super().validate()

        if (stamp_size := self.stampSize) is not None:
            model_size = self.modelSize
            sampling_size = self.samplingSize
            if self.useCoordinates == 'sky':
                min_stamp_size = int(np.sqrt(2) * model_size / sampling_size)
            else:
                min_stamp_size = int(model_size / sampling_size)

            if stamp_size < min_stamp_size:
                msg = (f"PIFF model size of {model_size} is too large for stamp size {stamp_size}. "
                       f"Set stampSize >= {min_stamp_size}"
                       )
                raise pexConfig.FieldValidationError(self.__class__.modelSize, self, msg)

        if self.piffPsfConfigYaml is None:
            if self.latentInterp == "gp" and self.modelType != "aipsf":
                raise pexConfig.FieldValidationError(
                    self.__class__.latentInterp, self,
                    "latentInterp 'gp' is only available with modelType 'aipsf' (the PixelGrid "
                    "model uses the BasisPolynomial interpolation).")
            if (self.latentInterp == "gp" and self.gpOptimizer == "empirical-2pcf"
                    and self.gpKernel is not None):
                raise pexConfig.FieldValidationError(
                    self.__class__.gpKernel, self,
                    "gpKernel must not be set with gpOptimizer 'empirical-2pcf', which builds "
                    "its own kernel from the measured 2-point correlation function.")

        if self.modelType == "aipsf" and self.piffPsfConfigYaml is None:
            if not self.aipsfModelFile:
                raise pexConfig.FieldValidationError(
                    self.__class__.aipsfModelFile, self,
                    "aipsfModelFile must be set when modelType is 'aipsf'.")
            if self.samplingSize != 1:
                raise pexConfig.FieldValidationError(
                    self.__class__.samplingSize, self,
                    "The AIPSF model has no internal resampling; samplingSize must be 1 "
                    "when modelType is 'aipsf'.")
            if self.stampSize != self.modelSize:
                raise pexConfig.FieldValidationError(
                    self.__class__.stampSize, self,
                    "The AIPSF encoder requires stamps of exactly the model size; set "
                    "stampSize == modelSize (the network grid_size, an odd integer) when "
                    "modelType is 'aipsf'.")
            if self.useColor:
                raise pexConfig.FieldValidationError(
                    self.__class__.useColor, self,
                    "useColor is not supported with modelType 'aipsf': color enters the "
                    "PSF model as an extra interpolation axis, but the Polynomial and GP "
                    "interpolations used for the AIPSF latent space only regress "
                    "against (u, v).  (BasisPolynomial, which supports extra keys, "
                    "requires the basis-model chisq machinery that AIPSF does not "
                    "have.)  Latent interpolators that regress against color (e.g. "
                    "KNN/GP with color keys) are future work.")
            if self.useCoordinates == "sky":
                raise pexConfig.FieldValidationError(
                    self.__class__.useCoordinates, self,
                    "useCoordinates 'sky' is not supported with modelType 'aipsf': the "
                    "autoencoder encodes and decodes raw pixel stamps, and the PSF images "
                    "are drawn in the pixel frame.  Use 'pixel' (single detector) or "
                    "'field' (single or multiple detectors) for the interpolation "
                    "coordinates.")


def getGoodPixels(maskedImage, zeroWeightMaskBits):
    """Compute an index array indicating good pixels to use.

    Parameters
    ----------
    maskedImage : `afw.image.MaskedImage`
        PSF candidate postage stamp
    zeroWeightMaskBits : `List[str]`
        List of mask bits for which to set pixel weights to zero.

    Returns
    -------
    good : `ndarray`
        Index array indicating good pixels.
    """
    imArr = maskedImage.image.array
    varArr = maskedImage.variance.array
    bitmask = maskedImage.mask.getPlaneBitMask(zeroWeightMaskBits)
    good = (
        (varArr != 0)
        & (np.isfinite(varArr))
        & (np.isfinite(imArr))
        & ((maskedImage.mask.array & bitmask) == 0)
    )
    return good


def computeWeight(maskedImage, maxSNR, good):
    """Derive a weight map without Poisson variance component due to signal.

    Parameters
    ----------
    maskedImage : `afw.image.MaskedImage`
        PSF candidate postage stamp
    maxSNR : `float`
        Maximum SNR applying variance floor.
    good : `ndarray`
        Index array indicating good pixels.

    Returns
    -------
    weightArr : `ndarry`
        Array to use for weight.

    See Also
    --------
    `lsst.meas.algorithms.variance_plance.remove_signal_from_variance` :
        Remove the Poisson contribution from sources in the variance plane of
        an Exposure.
    """
    imArr = maskedImage.image.array
    varArr = maskedImage.variance.array

    # Fit a straight line to variance vs (sky-subtracted) signal.
    # The evaluate that line at zero signal to get an estimate of the
    # signal-free variance.
    fit = np.polyfit(imArr[good], varArr[good], deg=1)
    # fit is [1/gain, sky_var]
    weightArr = np.zeros_like(imArr, dtype=float)
    weightArr[good] = 1./fit[1]

    applyMaxSNR(imArr, weightArr, good, maxSNR)
    return weightArr


def applyMaxSNR(imArr, weightArr, good, maxSNR):
    """Rescale weight of bright stars to cap the computed SNR.

    Parameters
    ----------
    imArr : `ndarray`
        Signal (image) array of stamp.
    weightArr : `ndarray`
        Weight map array.  May be rescaled in place.
    good : `ndarray`
        Index array of pixels to use when computing SNR.
    maxSNR : `float`
        Threshold for adjusting variance plane implementing maximum SNR.
    """
    # We define the SNR value following Piff.  Here's the comment from that
    # code base explaining the calculation.
    #
    # The S/N value that we use will be the weighted total flux where the
    # weight function is the star's profile itself.  This is the maximum S/N
    # value that any flux measurement can possibly produce, which will be
    # closer to an in-practice S/N than using all the pixels equally.
    #
    # F = Sum_i w_i I_i^2
    # var(F) = Sum_i w_i^2 I_i^2 var(I_i)
    #        = Sum_i w_i I_i^2             <--- Assumes var(I_i) = 1/w_i
    #
    # S/N = F / sqrt(var(F))
    #
    # Note that if the image is pure noise, this will produce a "signal" of
    #
    # F_noise = Sum_i w_i 1/w_i = Npix
    #
    # So for a more accurate estimate of the S/N of the actual star itself, one
    # should subtract off Npix from the measured F.
    #
    # The final formula then is:
    #
    # F = Sum_i w_i I_i^2
    # S/N = (F-Npix) / sqrt(F)
    F = np.sum(weightArr[good]*imArr[good]**2, dtype=float)
    Npix = np.sum(good)
    SNR = 0.0 if F < Npix else (F-Npix)/np.sqrt(F)
    # rescale weight of bright stars.  Essentially makes an error floor.
    if SNR > maxSNR:
        factor = (maxSNR / SNR)**2
        weightArr[good] *= factor


def _computeWeightAlternative(maskedImage, maxSNR):
    """Alternative algorithm for creating weight map.

    This version is equivalent to that used by Piff internally.  The weight map
    it produces tends to leave a residual when removing the Poisson component
    due to the signal.  We leave it here as a reference, but without intending
    that it be used (or be maintained).
    """
    imArr = maskedImage.image.array
    varArr = maskedImage.variance.array
    good = (varArr != 0) & np.isfinite(varArr) & np.isfinite(imArr)

    fit = np.polyfit(imArr[good], varArr[good], deg=1)
    # fit is [1/gain, sky_var]
    gain = 1./fit[0]
    varArr[good] -= imArr[good] / gain
    weightArr = np.zeros_like(imArr, dtype=float)
    weightArr[good] = 1./varArr[good]

    applyMaxSNR(imArr, weightArr, good, maxSNR)
    return weightArr


class PiffPsfDeterminerTask(BasePsfDeterminerTask):
    """A measurePsfTask PSF estimator using Piff as the implementation.

    Besides the standard single-exposure `determinePsf` entry point, the fit
    is available in three steps so that a single Piff model can be fit over
    several detectors of a visit at once (full focal plane fit, with
    ``useCoordinates='field'``): `makePiffStars` builds the Piff stars of each
    detector, `fitPiffStars` fits one model to all of them, and `makePiffPsf`
    builds the PSF object of each detector from the fit.
    """
    ConfigClass = PiffPsfDeterminerConfig
    _DefaultName = "psfDeterminer.Piff"

    def __init__(self, config, schema=None, **kwds):
        BasePsfDeterminerTask.__init__(self, config, schema=schema, **kwds)

        piffLoggingLevels = {
            0: logging.CRITICAL,
            1: logging.WARNING,
            2: logging.INFO,
            3: logging.DEBUG,
        }
        self.piffLogger = lsst.utils.logging.getLogger(f"{self.log.name}.piff")
        self.piffLogger.setLevel(piffLoggingLevels[self.config.piffLoggingLevel])

        if self.config.writeTrainingSet:
            self.makeSubtask("trainingSample")

    def determinePsf(
        self, exposure, psfCandidateList, metadata=None, flagKey=None,
    ):
        """Determine a Piff PSF model for an exposure given a list of PSF
        candidates.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
           Exposure containing the PSF candidates.
        psfCandidateList : `list` of `lsst.meas.algorithms.PsfCandidate`
           A sequence of PSF candidates typically obtained by detecting sources
           and then running them through a star selector.
        metadata : `lsst.daf.base import PropertyList` or `None`, optional
           A home for interesting tidbits of information.
        flagKey : `str` or `None`, optional
           Schema key used to mark sources actually used in PSF determination.

        Returns
        -------
        psf : `lsst.meas.extensions.piff.PiffPsf`
           The measured PSF model.
        psfCellSet : `None`
           Unused by this PsfDeterminer.
        """
        starStruct = self.makePiffStars(exposure, psfCandidateList)

        # The following is mostly accommodating unittests that don't have
        # the filter attribute set on the mock exposure.
        if hasattr(exposure.filter, "bandLabel"):
            band = exposure.filter.bandLabel
        else:
            band = None

        piffResult = self.fitPiffStars(
            starStruct.stars, {0: starStruct.wcs}, starStruct.pointing, starStruct.scale,
            band=band, metadata=metadata,
        )

        if flagKey:
            usedStarIds = self.getUsedStarIds(piffResult)
            for candidate in psfCandidateList:
                source = candidate.getSource()
                starId = source.getId()
                if starId in usedStarIds:
                    source.set(flagKey, True)

        psf = self.makePiffPsf(piffResult, starStruct.drawSize, exposure=exposure)

        return psf, None

    @staticmethod
    def getUsedStarIds(piffResult):
        """Return the source ids of the stars used in a Piff fit (neither
        flagged nor reserved).

        Parameters
        ----------
        piffResult : `piff.PSF`
            The fitted Piff PSF.

        Returns
        -------
        usedStarIds : `set` [`int`]
            The 'starId' property of the used stars.
        """
        usedStars = [s for s in piffResult.stars if not s.is_flagged and not s.is_reserve]
        usedStarIds = {s.data.properties['starId'] for s in usedStars}
        assert len(usedStarIds) == len(usedStars), "Star IDs are not unique"
        return usedStarIds

    def makePiffStars(self, exposure, psfCandidateList, chipnum=None):
        """Build the Piff stars of one exposure from its PSF candidates.

        Parameters
        ----------
        exposure : `lsst.afw.image.Exposure`
           Exposure containing the PSF candidates.
        psfCandidateList : `list` of `lsst.meas.algorithms.PsfCandidate`
           A sequence of PSF candidates typically obtained by detecting sources
           and then running them through a star selector.
        chipnum : `int`, optional
            Identifier of this exposure (typically the detector id) in a
            multi-detector fit, stored as the 'chipnum' property of the stars.
            Leave unset for a single-exposure fit.

        Returns
        -------
        result : `lsst.pipe.base.Struct`
            Struct with components:

            ``stars`` : `list` [`piff.Star`]
                The Piff stars (with their stamps, weights, and the
                'starId'/'colorValue'/'colorType' properties).
            ``wcs`` : `galsim.BaseWCS`
                The GalSim WCS of the exposure in the configured
                ``useCoordinates`` frame.
            ``pointing`` : `galsim.CelestialCoord` or `None`
                The pointing (only for ``useCoordinates='sky'``).
            ``scale`` : `float`
                The pixel scale of the exposure in arcsec.
            ``stampSize`` : `int`
                The stamp size used.
            ``drawSize`` : `int`
                The size of the PSF images drawn from the model.
        """
        psfCandidateList = self.downsampleCandidates(psfCandidateList)

        if self.config.stampSize:
            stampSize = self.config.stampSize
            if stampSize > psfCandidateList[0].getWidth():
                self.log.warning("stampSize is larger than the PSF candidate size.  Using candidate size.")
                stampSize = psfCandidateList[0].getWidth()
        else:  # TODO: Only the if block should stay after DM-36311
            self.log.debug("stampSize not set.  Using candidate size.")
            stampSize = psfCandidateList[0].getWidth()

        scale = exposure.getWcs().getPixelScale(exposure.getBBox().getCenter()).asArcseconds()

        match self.config.useCoordinates:
            case 'field':
                detector = exposure.getDetector()
                pix_to_field = detector.getTransform(PIXELS, FIELD_ANGLE)
                gswcs = UVWcsWrapper(pix_to_field)
                pointing = None

            case 'sky':
                gswcs = CelestialWcsWrapper(exposure.getWcs())
                skyOrigin = exposure.getWcs().getSkyOrigin()
                ra = skyOrigin.getLongitude().asDegrees()
                dec = skyOrigin.getLatitude().asDegrees()
                pointing = galsim.CelestialCoord(
                    ra*galsim.degrees,
                    dec*galsim.degrees
                )

            case 'pixel':
                gswcs = galsim.PixelScale(scale)
                pointing = None

        stars = []
        for candidate in psfCandidateList:
            cmi = candidate.getMaskedImage(stampSize, stampSize)
            good = getGoodPixels(cmi, self.config.zeroWeightMaskBits)
            fracGood = np.sum(good)/good.size
            if fracGood < self.config.minimumUnmaskedFraction:
                continue
            weight = computeWeight(cmi, self.config.maxSNR, good)

            bbox = cmi.getBBox()
            bds = galsim.BoundsI(
                galsim.PositionI(*bbox.getMin()),
                galsim.PositionI(*bbox.getMax())
            )
            gsImage = galsim.Image(bds, wcs=gswcs, dtype=float)
            gsImage.array[:] = cmi.image.array
            gsWeight = galsim.Image(bds, wcs=gswcs, dtype=float)
            gsWeight.array[:] = weight

            source = candidate.getSource()
            starId = source.getId()
            image_pos = galsim.PositionD(source.getX(), source.getY())

            properties = {}
            property_types = {}
            if chipnum is not None:
                properties['chipnum'] = int(chipnum)
                property_types['chipnum'] = int
            data = piff.StarData(
                gsImage,
                image_pos,
                weight=gsWeight,
                pointing=pointing,
                properties=properties,
                property_types=property_types,
            )
            star = piff.Star(data, None)
            star.data.properties['starId'] = starId
            star.data.properties['colorValue'] = candidate.getPsfColorValue()
            star.data.properties['colorType'] = candidate.getPsfColorType()
            stars.append(star)

        if self.config.modelType == "aipsf":
            # The AIPSF decoder always produces stamps of the network grid size,
            # which validate() constrains to equal the stamp size.
            drawSize = stampSize
        else:
            drawSize = 2*np.floor(0.5*stampSize/self.config.samplingSize) + 1

        return pipeBase.Struct(
            stars=stars,
            wcs=gswcs,
            pointing=pointing,
            scale=scale,
            stampSize=stampSize,
            drawSize=drawSize,
        )

    def _makeGpInterpConfig(self):
        """Build the Piff config dict of the Gaussian process latent
        interpolation from the gp* config fields.

        Returns
        -------
        interp : `dict`
            The Piff ``interp`` config dict.
        """
        interp = {
            'type': 'GP',
            'keys': ['u', 'v'],
            'optimizer': self.config.gpOptimizer,
            'white_noise': self.config.gpWhiteNoise,
            'normalize': True,
        }
        if self.config.gpMaxSep is not None:
            interp['max_sep'] = self.config.gpMaxSep
        if self.config.gpOptimizer == 'empirical-2pcf':
            interp.update({
                'power_threshold': self.config.gpPowerThreshold,
                'apodize': self.config.gpApodize,
                'apod_window': self.config.gpApodWindow,
                'apod_anisotropy': self.config.gpApodAnisotropy,
                'apod_g_scale': self.config.gpApodGScale,
            })
            if self.config.gpPixelSize is not None:
                interp['pixel_size'] = self.config.gpPixelSize
            if self.config.gpApodRadius is not None:
                interp['apod_radius'] = self.config.gpApodRadius
        elif self.config.gpKernel is not None:
            interp['kernel'] = self.config.gpKernel
        return interp

    def fitPiffStars(self, stars, wcs, pointing, scale, band=None, metadata=None):
        """Fit the Piff PSF model to a list of stars, possibly from several
        detectors.

        Parameters
        ----------
        stars : `list` [`piff.Star`]
            The Piff stars, as built by `makePiffStars` (from one or several
            exposures; in the latter case each star carries a 'chipnum'
            property and ``wcs`` has one entry per chipnum).
        wcs : `dict` [`int`, `galsim.BaseWCS`]
            The GalSim WCS of each chipnum.
        pointing : `galsim.CelestialCoord` or `None`
            The pointing (only for ``useCoordinates='sky'``).
        scale : `float`
            The pixel scale in arcsec used by the PSF model.
        band : `str`, optional
            The band, used to select the spatial order.
        metadata : `lsst.daf.base import PropertyList` or `None`, optional
           A home for interesting tidbits of information.

        Returns
        -------
        piffResult : `piff.PSF`
            The fitted Piff PSF, with its stars still holding their data (see
            `makePiffPsf` for the cleanup).
        """
        if self.config.useCoordinates == 'pixel':
            keys = ['x', 'y']
        else:
            keys = ['u', 'v']

        spatialOrder = self.config.spatialOrderPerBand.get(band, self.config.spatialOrder)
        orders = [spatialOrder] * len(keys)

        if self.config.useColor:
            colors = [s.data.properties['colorValue'] for s in stars
                      if np.isfinite(s.data.properties['colorValue'])]
            colorTypes = [s.data.properties['colorType'] for s in stars
                          if np.isfinite(s.data.properties['colorValue'])]
            if len(colors) == 0:
                self.log.warning("No color informations for PSF candidates, Set PSF colors to 0s.")
                meanColors = 0.
                colorTypes = [stars[0].data.properties['colorType']]
            else:
                meanColors = np.mean(colors)
            colorType = list(set(colorTypes))
            if len(colorType) > 1:
                raise ValueError(f"More than one colorType was provided:{colorType}")
            colorType = colorType[0]
            for s in stars:
                if not np.isfinite(s.data.properties['colorValue']):
                    s.data.properties['colorValue'] = meanColors
                    s.data.properties['colorType'] = colorType
            keys.append('colorValue')
            orders.append(self.config.colorOrder)

        if self.config.piffPsfConfigYaml is None:
            if self.config.modelType == "pixelGrid":
                model = {
                    'type': 'PixelGrid',
                    'scale': scale * self.config.samplingSize,
                    'size': self.config.modelSize,
                    'interp': self.config.interpolant,
                    'centered': self.config.piffPixelGridFitCenter,
                }
                interp = {
                    'type': 'BasisPolynomial',
                    'order': orders,
                    'keys': keys,
                    'solver': self.config.piffBasisPolynomialSolver,
                }
            else:  # aipsf
                # No device is passed: inference runs on CPU (the AIPSF default).
                model = {
                    'type': 'AIPSF',
                    'scale': scale,
                    'model_file': self.config.aipsfModelFile,
                    'background_fit_mode': self.config.aipsfBackgroundFitMode,
                    'latent_errors': self.config.aipsfLatentErrors,
                }
                if self.config.latentInterp == 'gp':
                    interp = self._makeGpInterpConfig()
                else:
                    # The AIPSF latent parameters are interpolated with Piff's
                    # Polynomial interpolation, which always regresses against the
                    # star (u, v) positions; it does not support the keys/solver
                    # machinery of BasisPolynomial.
                    interp = {
                        'type': 'Polynomial',
                        'order': spatialOrder,
                    }
            piffConfig = {
                'type': 'Simple',
                'model': model,
                'interp': interp,
                'outliers': {
                    'type': 'Chisq',
                    'nsigma': self.config.outlierNSigma,
                    'max_remove': self.config.outlierMaxRemove,
                },
                'max_iter': self.config.piffMaxIter
            }
        else:
            piffConfig = yaml.safe_load(self.config.piffPsfConfigYaml)

        def _get_threshold(interpConfig):
            interpType = interpConfig['type']
            if interpType in ['BasisPolynomial', 'Polynomial']:
                nth_order = interpConfig['order']
                if isinstance(nth_order, list):
                    # right now, nth_order[0] and nth_order[1] are the same.
                    freeParameters = ((nth_order[0] + 1) * (nth_order[0] + 2)) // 2
                    if len(nth_order) == 3:  # when color correction
                        freeParameters += nth_order[2]
                else:
                    # number of free parameter in the polynomial interpolation
                    freeParameters = ((nth_order + 1) * (nth_order + 2)) // 2
                return freeParameters
            elif interpType in ['GP', 'GaussianProcess']:
                return self.config.gpMinStars
            else:
                return 0

        def _zeroth_order(interp_type):
            # BasisPolynomial takes one order per interpolation key;
            # Polynomial takes a single scalar order.
            return [0] * len(keys) if interp_type == 'BasisPolynomial' else 0

        def _poly_ndim(interpConfig):
            return interpConfig.get('order', 0)

        isPolynomial = piffConfig['interp']['type'] in ['BasisPolynomial', 'Polynomial']
        threshold = _get_threshold(piffConfig['interp'])
        if len(stars) < threshold:
            if isPolynomial and self.config.zerothOrderInterpNotEnoughStars:
                self.log.warning(
                    "Only %d stars found, "
                    "but %d required. Using zeroth order interpolation."%((len(stars), threshold))
                )
                piffConfig['interp']['order'] = _zeroth_order(piffConfig['interp']['type'])
                # No need to do any outlier rejection assume
                # PSF to be average of few stars.
                piffConfig['max_iter'] = 1
            else:
                raise PiffTooFewGoodStarsError(
                    num_good_stars=len(stars),
                    minimum_dof=threshold,
                    poly_ndim=_poly_ndim(piffConfig['interp']),
                )
        self._piffConfig = piffConfig
        piffResult = piff.PSF.process(piffConfig)
        piffResult.set_context(wcs, pointing)

        piffResult.fit(stars, logger=self.piffLogger)

        nUsedStars = len([s for s in piffResult.stars if not s.is_flagged and not s.is_reserve])

        threshold = _get_threshold(piffConfig['interp'])
        if nUsedStars < threshold:
            if isPolynomial and self.config.zerothOrderInterpNotEnoughStars:
                self.log.warning(
                    "Only %d after outlier rejection, "
                    "but %d required. Using zeroth order interpolation."%((nUsedStars, threshold))
                )
                piffConfig['interp']['order'] = _zeroth_order(piffConfig['interp']['type'])
                # No need to do any outlier rejection assume
                # PSF to be average of few stars.
                piffConfig['max_iter'] = 1
                piffResult = piff.PSF.process(piffConfig)
                piffResult.set_context(wcs, pointing)
                piffResult.fit(stars, logger=self.piffLogger)
                nUsedStars = len(stars)
            else:
                raise PiffTooFewGoodStarsError(
                    num_good_stars=nUsedStars,
                    minimum_dof=threshold,
                    poly_ndim=_poly_ndim(piffConfig['interp']),
                )

        if metadata is not None:
            usedStars = [s for s in piffResult.stars if not s.is_flagged and not s.is_reserve]
            metadata["spatialFitChi2"] = piffResult.chisq
            metadata["numAvailStars"] = len(stars)
            metadata["numGoodStars"] = nUsedStars
            metadata["numChips"] = len(wcs)
            if len(wcs) == 1:
                metadata["avgX"] = np.mean([s.x for s in usedStars])
                metadata["avgY"] = np.mean([s.y for s in usedStars])
            else:
                # Pixel positions of different detectors cannot be averaged;
                # report the average position in the common (u, v) frame.
                metadata["avgU"] = np.mean([s.data['u'] for s in usedStars])
                metadata["avgV"] = np.mean([s.data['v'] for s in usedStars])

        return piffResult

    def _freezeDetector(self, piffResult, chipnum, bbox):
        """Freeze a (multi-detector) Piff fit into a self-contained Piff PSF
        for one detector.

        The spatial interpolation of the fit is evaluated on a regular grid of
        pixel positions covering the detector (plus a margin) and installed in
        a `piff.GridInterp` keyed on the pixel coordinates, so the per-detector
        PSF object neither carries the full-field interpolation (e.g. a
        Gaussian process over all the stars of the visit) nor the detector
        transform, and draws exactly like a single-detector fit.

        Parameters
        ----------
        piffResult : `piff.PSF`
            The fitted Piff PSF (a `piff.SimplePSF`).
        chipnum : `int`
            The chipnum of the detector (a key of ``piffResult.wcs``).
        bbox : `lsst.geom.Box2I`
            The bounding box of the detector image.

        Returns
        -------
        result : `piff.SimplePSF`
            The per-detector Piff PSF, sharing the model of ``piffResult`` and
            holding only the stars of this detector.
        """
        spacing = self.config.detectorGridSpacing
        margin = self.config.detectorGridMargin
        xmin = bbox.getMinX() - margin
        xmax = bbox.getMaxX() + margin
        ymin = bbox.getMinY() - margin
        ymax = bbox.getMaxY() + margin
        nx = int(np.ceil((xmax - xmin) / spacing)) + 1
        ny = int(np.ceil((ymax - ymin) / spacing)) + 1
        xs = np.linspace(xmin, xmax, nx)
        ys = np.linspace(ymin, ymax, ny)

        chipWcs = piffResult.wcs[chipnum]
        targets = [
            piff.Star.makeTarget(
                x=float(x), y=float(y), wcs=chipWcs, properties={'chipnum': chipnum},
                pointing=piffResult.pointing, stamp_size=1,
            )
            for y in ys for x in xs
        ]
        targets = piffResult.interp.interpolateList(targets)
        values = np.array([t.fit.get_params(piffResult._num) for t in targets])
        values = values.reshape(ny, nx, -1)

        grid = piff.GridInterp(keys=('x', 'y'), bounds=(xmin, xmax, ymin, ymax), nx=nx, ny=ny)
        grid.set_node_values(values)

        model = piffResult.model
        result = piff.SimplePSF(
            model, grid, outliers=None,
            chisq_thresh=piffResult.chisq_thresh,
            min_iter=piffResult.min_iter,
            max_iter=piffResult.max_iter,
        )
        if isPixelNativeModel(model):
            # The model draws in the pixel frame whatever the WCS, and the
            # grid is keyed on pixel coordinates, so no detector transform is
            # needed (nor pickled) in the per-detector PSF.
            detectorWcs = galsim.PixelScale(model.scale)
        else:
            detectorWcs = chipWcs
        result.set_context({chipnum: detectorWcs})
        result.pointing = piffResult.pointing
        for attr in ('chisq', 'last_delta_chisq', 'dof', 'nremoved', 'niter'):
            setattr(result, attr, getattr(piffResult, attr))
        result.stars = [s for s in piffResult.stars
                        if s.data.properties.get('chipnum') == chipnum]
        return result

    def makePiffPsf(self, piffResult, drawSize, chipnum=None, bbox=None, exposure=None):
        """Build the PSF object of one detector from a Piff fit.

        For a single-detector fit (``chipnum`` not set) the fit is wrapped as
        is.  For a multi-detector fit, the fit is frozen for the detector
        ``chipnum`` (see `_freezeDetector`).  In both cases the large data
        objects (star images, weights, ...) are removed from the stars of the
        returned PSF unless ``debugStarData`` is set, so this must be the last
        use of the star data of this detector.

        Parameters
        ----------
        piffResult : `piff.PSF`
            The fitted Piff PSF, from `fitPiffStars`.
        drawSize : `int`
            The size of the PSF images drawn from the model (from
            `makePiffStars`).
        chipnum : `int`, optional
            The chipnum of the detector in a multi-detector fit.
        bbox : `lsst.geom.Box2I`, optional
            The bounding box of the detector image; required with ``chipnum``.
        exposure : `lsst.afw.image.Exposure`, optional
            The exposure of this detector; required to write the training
            sample (``writeTrainingSet``).

        Returns
        -------
        psf : `lsst.meas.extensions.piff.PiffPsf`
            The PSF of the detector.
        """
        # This must run before the star data cleanup below, since it needs the
        # star images.
        if self.config.writeTrainingSet:
            if exposure is None:
                raise ValueError("The exposure is required to write the training sample.")
            self.trainingSample.run(piffResult, exposure, drawSize, chipnum=chipnum)

        if chipnum is None:
            result = piffResult
        else:
            if bbox is None:
                raise ValueError("bbox is required to build the PSF of one detector of a "
                                 "multi-detector fit.")
            result = self._freezeDetector(piffResult, chipnum, bbox)

        if not self.config.debugStarData:
            # For the AIPSF model, fit.params are the latent-space encodings:
            # the model product itself (a few hundred bytes per star), kept for
            # downstream tasks (e.g. finalizeCharacterization writes them to
            # the output table).
            keepParams = self.config.modelType == "aipsf"
            for star in result.stars:
                # Remove large data objects from the stars
                if not keepParams:
                    del star.fit.params
                del star.fit.params_var
                del star.fit.A
                del star.fit.b
                del star.data.image
                del star.data.weight
                del star.data.orig_weight

        return PiffPsf(drawSize, drawSize, result, chipnum=chipnum)


measAlg.psfDeterminerRegistry.register("piff", PiffPsfDeterminerTask)
