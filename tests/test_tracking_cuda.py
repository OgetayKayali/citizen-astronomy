"""GPU tests use explicit CUDA. No silent CPU fallback is allowed."""
import os

import numpy as np
import pytest

from photometry_app.core import tracking_cuda, tracking_cuda_driver
from photometry_app.core.tracking_search import _filter, _sweep, search_tracks, _refine

cuda = pytest.mark.skipif(os.getenv('NEA3_GPU_TEST') != '1', reason='Set NEA3_GPU_TEST=1 for CUDA')


def test_auto_and_strict_backends(monkeypatch):
    def missing(_):
        raise RuntimeError("Device unavailable")

    monkeypatch.setattr(tracking_cuda_driver, 'Driver', missing)
    args = np.random.default_rng(11).normal(size=(5, 36, 39)), np.arange(5), [[1., 0.]]
    with pytest.raises(ValueError, match='backend|cpu'):
        search_tracks(*args, backend='unknown')
    with pytest.raises(RuntimeError, match='Device unavailable'):
        search_tracks(*args, backend='cuda')
    with pytest.warns(RuntimeWarning, match='retrying on CPU'):
        assert search_tracks(*args, backend='auto') == search_tracks(*args, backend='cpu')


@cuda
def test_cuda_filter_wide_psf_impulses_and_mask():
    data = np.random.default_rng(123).normal(size=(5, 91, 83)).astype('f')
    data[0, 2, 2] = 1000
    data[1, 31:34, 41:44] += 150
    data[2, 5:8, 40] = np.nan
    widths = np.array([1.5, 2., 3., 6., 20.])
    expected, weights = _filter(data, widths)
    with tracking_cuda_driver.Driver(tracking_cuda._SOURCE).active() as driver:
        model = tracking_cuda.CudaSweep(driver, data.shape)
        actual, gpu_weights = _filter(data, widths, model)
    np.testing.assert_allclose(actual, expected, atol=2.e-6)
    np.testing.assert_allclose(gpu_weights, weights, atol=1.e-6)


@cuda
def test_memory_scope_releases_buffers_after_error():
    with tracking_cuda_driver.measure_device_memory() as meter:
        with pytest.raises(ValueError, match='sky noise'):
            search_tracks(np.zeros((3, 40, 40)), [0., 1., 2.], [[0., 0.]], backend='cuda')
    assert meter.peak > 0 and not meter.live


@cuda
def test_cuda_batches_masks_edges_and_ids():
    rng = np.random.default_rng(99)
    dt = np.array([.5, -.1, .04, -.5, .28])
    maps = rng.normal(size=(len(dt), 37, 41)).astype('f')
    maps[2, 12, 15] = -np.inf
    # Force the winning velocity into the second launch. Duplicate vectors
    # must keep the lowest original row even after impossible rows are removed.
    delta = np.array([[400, 0]] + [[18, -10]]*4095 + [[-3, 5], [-3, 5], [12, -1]])
    direct, index = _sweep(maps, dt, delta, 0)
    with tracking_cuda_driver.measure_device_memory() as meter:
        with tracking_cuda_driver.Driver(tracking_cuda._SOURCE).active() as gpu:
            model = tracking_cuda.CudaSweep(gpu, maps.shape)
            best, winner = model.sweep(maps, dt, delta)
            assert meter.live == maps.nbytes+8*best.size+4096*(len(dt)+5)*4
    assert meter.live == 0
    np.testing.assert_array_equal(best, direct)
    np.testing.assert_array_equal(winner, index)
    assert np.any(winner == 4096)


@cuda
def test_cuda_deep_reference_and_invalid_neighborhood():
    rng = np.random.default_rng(330)
    dt = np.linspace(-.5, .5, 13)
    maps = rng.normal(size=(len(dt), 62, 59)).astype('f')
    maps[2, 25:30, 16:21] = -np.inf
    seeds = rng.uniform([6, 6, -5, -5], [52, 52, 5, 5], size=(35, 4))
    seeds[0] = [18, 27, 0, 0]
    weights = np.arange(1, len(dt)+1)
    weights = weights/np.linalg.norm(weights)
    expected, scores = _refine(maps, dt, weights, seeds)
    with tracking_cuda_driver.Driver(tracking_cuda._SOURCE).active() as gpu:
        model = tracking_cuda.CudaSweep(gpu, maps.shape)
        gpu.put(model.cube, maps)
        actual, result = model.refine(dt, weights, seeds)
    valid = np.isfinite(scores)
    assert not valid[0]
    assert np.all(result[~valid] < 0)
    np.testing.assert_allclose(actual[valid], expected[valid], atol=1e-10)
    np.testing.assert_allclose(result[valid], scores[valid], atol=1e-10)


@cuda
@pytest.mark.parametrize('mode', ['fast', 'deep'])
def test_cuda_recovers_same_movers(mode):
    t = np.linspace(0, 600, 15)
    t[5] -= 13.8
    cube = np.random.default_rng(45).normal(size=(len(t), 80, 80)).astype('f')
    yy, xx = np.indices(cube.shape[1:])
    for image, s in zip(cube, t-300):
        image += 1.8*np.exp(-.5*((xx-30.2-.02*s)**2+(yy-45.6+.01*s)**2))
    cube[:, 50:60, :12] = np.nan
    v = [[.02, -.01], [-.02, .01], [.013, 0.]]
    kwargs = dict(mode=mode, fwhm=np.linspace(2.1, 2.9, len(t)))
    cpu = search_tracks(cube, t, v, **kwargs)
    with tracking_cuda_driver.cuda_session(), tracking_cuda_driver.measure_device_memory() as m:
        gpu = search_tracks(cube, t, v, backend='cuda', **kwargs)
    assert m.peak > cube.nbytes and m.live == 0
    assert len(cpu) == len(gpu) == 1
    for key in ('x', 'y', 'vx', 'vy', 'score', 'seed_index'):
        assert getattr(cpu[0], key) == pytest.approx(getattr(gpu[0], key))
