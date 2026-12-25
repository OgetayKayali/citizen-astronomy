"""Short-range warp covariance and sufficient statistics for a temporal stack.

Operate on small aligned patches. A stationary noise spectrum approximates the
pixel covariance in each visit. The shared reference is profiled only once
per temporal hypothesis, even when the seeing varies between visits.
"""
from __future__ import annotations

import numpy as np


def sky_correlation(data, sky, noise):
    """Estimate a compact 2-D covariance kernel from quiet, well-sampled sky.

    Sample at most 100 distributed blocks. Exclude stars and very structured
    patches before averaging their autocorrelations, with a pair-count
    correction so gaps don't appear as zero-noise pixels. Return None if
    there is insufficient sky for a stable estimate.
    """
    size = 32
    h, w = data.shape
    if min(h, w) < size or not np.isfinite(noise) or noise <= 0:
        return None
    rows = np.linspace(0, h-size, min(10, h//size), dtype=int)
    cols = np.linspace(0, w-size, min(10, w//size), dtype=int)
    sample = np.stack([data[i:i+size, j:j+size] for i in rows for j in cols]).astype(float)
    sample = (sample-sky)/noise
    good = np.isfinite(sample) & (np.abs(sample) < 3.5)
    n = good.sum(axis=(1, 2))
    sample[~good] = 0.
    mean = sample.sum(axis=(1, 2))/np.maximum(n, 1)
    sample -= mean[:, None, None]*good
    rms = np.sqrt((sample**2).sum(axis=(1, 2))/np.maximum(n, 1))
    use = (n >= .98*size**2) & (abs(mean) < .55) & (rms > .65) & (rms < 1.25)
    if use.sum() < 4:
        return None
    # Faint galaxy wings in otherwise quiet blocks produce a spurious
    # low-frequency noise floor. Remove a local plane before measuring lags.
    v, u = np.mgrid[:size, :size] - (size-1)/2
    for grid in (u, v):
        slope = (sample*grid).sum(axis=(1, 2))/np.maximum((good*grid**2).sum(axis=(1, 2)), 1.)
        sample -= slope[:, None, None]*grid*good

    def correlation(v):
        # Partial padding prevents opposite edges contributing at measured lags.
        ft = np.fft.rfft2(v[use], s=(40, 40), axes=(-2, -1))
        corr = np.fft.irfft2(np.sum(np.abs(ft)**2, axis=0), s=(40, 40), axes=(-2, -1))
        return np.fft.fftshift(corr)[16:25, 16:25]

    lag = correlation(sample)/np.maximum(correlation(good), 1)
    y, x = np.mgrid[-4:5, -4:5]
    # Long off-axis lags estimate the remaining smooth pedestal, including
    # the small negative bias introduced by subtracting the block mean.
    floor = np.median(lag[(abs(x) >= 2) & (abs(y) >= 2)])
    lag -= floor
    if lag[4, 4] <= 0:
        return None
    lag /= lag[4, 4]
    # Taper noisy distant lags and shrink very small sample estimates.
    lag *= np.exp(-(x*x+y*y)/18.) * use.sum()/(use.sum()+2.)
    lag[4, 4] = 1.
    return lag


def noise_spectrum(lag, shape, jacobian):
    """Rotate native correlations onto the analysis grid and bound whitening.

    jacobian maps row vectors of (x,y) grid offsets to detector offsets.
    Evaluate the cosine series on the dual grid, without interpolating the
    noisy data a second time. The common, unrotated case is just an FFT.
    """
    if lag is None:
        return None
    if np.allclose(jacobian, np.eye(2), atol=.005):
        c = np.zeros(shape)
        y, x = np.mgrid[-4:5, -4:5]
        c[y, x] = lag
        power = np.fft.rfft2(c).real
    else:
        native = np.linalg.inv(jacobian)
        kx = 2*np.pi*np.fft.rfftfreq(shape[1])[None, :]
        ky = 2*np.pi*np.fft.fftfreq(shape[0])[:, None]
        power = np.ones((shape[0], shape[1]//2+1))
        for i, j in np.argwhere(np.abs(lag) > .003):
            if i < 4 or (i == 4 and j <= 4):
                continue
            dx, dy = np.array([j-4, i-4]) @ native
            power += 2*lag[i, j]*np.cos(kx*dx+ky*dy)
    return np.clip(power, .18, 5.)


def proper_stack(precision, rhs, sigma):
    """Return whitened image and point response of independent science visits.

    For A = sum |P|²/N, B = sum conj(P) D/N, B/sqrt(A) has unit noise
    variance and PSF sqrt(A). A common scale sigma keeps subsequent fits in
    the same count units as one exposure. Unsupported modes carry no weight.
    """
    root = np.sqrt(np.maximum(precision, 0))
    image = np.divide(rhs, root, where=root > 0, out=np.zeros_like(rhs))
    return sigma*image, sigma*root


def reference_correlation(reference, visits):
    """Matched-filter correlation due to a common noisy galaxy estimate.

    At frequency k the flux information for visit i is
    I_i = A_ref * A_i / (A_ref + A_i). Its shared noise component has
    spectral amplitude I_i / sqrt(A_ref). The inner products give the
    cross-visit covariance after normalization. This is exact for a stationary
    unmasked matched filter. Local nuisance fits make it an approximation.
    """
    valid = reference > 1e-6*reference[0, 0]
    valid[0, 0] = False
    info = np.divide(reference*visits, reference+visits, out=np.zeros_like(visits), where=valid)
    # Real FFT on an odd-sized stamp. Count conjugate modes twice.
    mult = np.ones(reference.shape[1])*2
    mult[0] = 1
    norm = np.maximum(np.sum(info*mult, axis=(1, 2)), 1.e-30)
    shared = info*np.sqrt(np.divide(mult, reference, out=np.zeros_like(reference), where=valid))
    shared = shared.reshape(len(visits), -1)/np.sqrt(norm[:, None])
    corr = shared @ shared.T
    np.fill_diagonal(corr, 1.)
    return corr


def constant_score(flux, errors, correlation):
    """GLS score for a constant flux on a grid of trial sky positions."""
    inv_error = 1/errors
    weights = np.linalg.solve(correlation, inv_error)
    information = np.sum(inv_error*weights, axis=0)
    return np.sum((flux*inv_error)*weights, axis=0)/np.sqrt(np.maximum(1.e-30, information))


def temporal_stack(flux, errors, correlation, whole_score):
    """Fit a persistent source and a bounded set of shorter time windows.

    GLS uses one scale-corrected flux per PSF fit. The full stack needs a
    supporting signal in the independently computed image-domain fit (same
    data, no extra significance). Penalize shorter windows by the number
    searched. Keep both bounds so the reviewer sees exactly which visits
    contributed. Rows are in chronological order after quality masking.
    """
    n = len(flux)
    snr = flux/errors
    pooled = constant_score(flux, errors, correlation)
    pooled[(whole_score < 2.) | (np.sum(snr >= 2., axis=0) < 2)] = 0.
    bounds = np.tile([0, n], (len(pooled), 1))
    lengths = [k for k in (2, 3, 4, 8, 16, 32) if k < n]
    windows = []
    for length in lengths:
        step = max(1, length//2)
        starts = sorted(set(range(0, n-length+1, step)) | {n-length})
        windows.extend((i, i+length) for i in starts)
    for start, end in windows:
        sl = slice(start, end)
        supported = np.sum(snr[sl] >= 2., axis=0) >= 2
        if not supported.any():
            continue
        score = constant_score(flux[sl], errors[sl], correlation[sl, sl])
        # Penalized log likelihood, not an independent Gaussian significance.
        adjusted = np.sqrt(np.maximum(0., np.maximum(0., score)**2-2*np.log(len(windows))))
        # Match the single-visit detection floor for the additional search.
        take = supported & (adjusted >= 5.5) & (adjusted > pooled)
        pooled[take] = adjusted[take]
        bounds[take] = start, end
    return pooled, bounds
