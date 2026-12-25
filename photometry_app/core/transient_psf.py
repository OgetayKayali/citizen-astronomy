"""Empirical stellar profiles with smooth spatial variation on the anchor grid."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve


def _polynomial(x, y, shape, degree):
    h, w = shape
    u = 2*x/(w-1) - 1
    v = 2*y/(h-1) - 1
    terms = [np.ones_like(u), u, v]
    if degree == 2:
        terms.extend((u*u, u*v, v*v))
    return np.stack(terms, axis=-1)


@dataclass(slots=True)
class PSFField:
    """Each PSF pixel is a polynomial in position, fitted to star stamps."""

    coefficients: np.ndarray
    shape: tuple[int, int]
    degree: int

    def weights(self, x, y):
        terms = _polynomial(x, y, self.shape, self.degree)
        norm = terms @ self.coefficients.sum(axis=(1, 2))
        return terms / norm[..., None]

    def height(self, positions):
        mid = self.coefficients.shape[-1]//2
        return self.weights(*positions.T) @ self.coefficients[:, mid, mid]

    def on_tile(self, x0, y0, shape):
        y, x = np.indices(shape, dtype="f4")
        return KernelMap(self.coefficients, self.weights(x+x0, y+y0))


@dataclass(slots=True)
class KernelMap:
    kernels: np.ndarray
    weights: np.ndarray

    def convolve(self, image):
        # Evaluate the fitted PSF at every output pixel. No cell boundaries.
        output = np.zeros_like(image)
        for i, kernel in enumerate(self.kernels):
            output += self.weights[..., i] * fftconvolve(image, kernel, mode="same")
        return output

    def inner(self, other, fixed):
        a = self.kernels.reshape(len(self.kernels), -1)
        if other is None:
            return self.weights @ (a @ fixed.ravel())
        b = other.kernels.reshape(len(other.kernels), -1)
        return np.einsum("...i,...i->...", self.weights @ (a @ b.T), other.weights)


def fit_field(stamps, positions, shape, width, radius):
    """Reject blended stars, fit a robust trend and test predictive improvement.

    Stamps are centered and divided by stellar core height. The fitted shape
    is normalized by its integral *after* interpolation. A nearly constant
    field, insufficient coverage or a poorly constrained fit keeps one PSF.
    """
    if len(stamps) < 24 or not np.isfinite(positions).all():
        return None
    symmetric = .5*(stamps + stamps[:, ::-1, ::-1])
    initial = np.median(symmetric, axis=0)
    core = radius <= 1.15*width
    disagreement = np.median(abs(symmetric[:, core]-initial[core]), axis=1)
    keep = disagreement < max(.055, 2.8*np.median(disagreement))
    if keep.sum() < 24:
        return None
    stars = symmetric[keep].astype(float)
    points = positions[keep]
    degree = 2 if len(points) >= 70 else 1
    design = _polynomial(*points.T, shape, degree)
    if np.linalg.cond(design) > 14:
        return None
    median = np.median(stars, axis=0)
    mad = 1.4826*np.median(abs(stars-median), axis=0)
    # Limit outlying companions in the wings, keeping coherent width changes.
    bound = 3.5*np.maximum(mad, .003)
    values = np.clip(stars, median-bound, median+bound).reshape(len(points), -1)
    weights = np.ones(len(points))
    for _ in range(3):
        lhs = design.T * weights
        transform = np.linalg.solve(lhs @ design, lhs)
        coefficients = transform @ values
        residuals = (values - design @ coefficients)[:, core.ravel()]
        scatter = np.sqrt(np.mean(residuals**2, axis=1))
        weights = np.minimum(1., 1.35*np.median(scatter) / np.maximum(1e-6, scatter))**2
    # PRESS residuals approximate a leave-one-star-out check for this fit.
    leverage = np.einsum("ij,ji->i", design, transform)
    score = np.median(scatter / np.maximum(.1, 1-leverage))
    baseline = np.median(np.sqrt(np.mean((stars[:, core]-median[core])**2, axis=1)))
    if score >= .93*baseline:
        return None
    taper = np.clip((2.25*width-radius)/(.7*width), 0, 1)
    taper *= np.clip((median-.001)/.004, 0, 1)
    basis = coefficients.reshape(-1, *radius.shape) * taper
    # Check interpolation and edge extrapolation on a grid. A failed fit is
    # less useful than the robust constant kernel already available.
    yy, xx = np.mgrid[0:shape[0]:7j, 0:shape[1]:7j]
    predicted = _polynomial(xx, yy, shape, degree) @ basis.reshape(len(basis), -1)
    area = predicted.sum(axis=-1)
    if (not np.isfinite(predicted).all() or predicted.min() < -.075 or
            area.min() < .4*width**2 or area.max() > 4.5*width**2):
        return None
    return PSFField(basis.astype("f4"), shape, degree)
