import numpy as np
import pytest

from photometry_app.core.tracking_search import _sweep, search_tracks


def field():
    t = np.linspace(0., 30., 12)
    t[1] -= 1.2
    cube = np.random.default_rng(75).normal(size=(len(t), 48, 64)).astype('f')
    y, x = np.indices(cube.shape[1:])
    for image, s in zip(cube, t-15):
        image += 5*np.exp(-.5*((x-34.1-.4*s)**2 + (y-22.4+.2*s)**2))
    return cube, t, [[.4, -.2], [-.4, .2], [0., 0.]]


@pytest.mark.parametrize("mode", ["fast", "deep"])
def test_motion_reference_sign_and_input_integrity(mode):
    data, times, v = field()
    before = data.copy()
    rows = search_tracks(data, times+900, v, mode=mode)
    np.testing.assert_array_equal(data, before)
    assert len(rows) == 1
    r = rows[0]
    assert r.seed_index == 0
    np.testing.assert_allclose([r.x, r.y], [34.1, 22.4], atol=.75)
    np.testing.assert_allclose([r.vx, r.vy], v[0], atol=.06)
    reverse = search_tracks(data[::-1], times[::-1], v, mode=mode)[0]
    assert reverse.score == pytest.approx(r.score, abs=1.e-4)


def test_cache_preserves_direct_sum_edges_and_mask():
    rng = np.random.default_rng(124)
    maps = rng.normal(size=(13, 21, 27)).astype('f')
    maps[4, 5, 8] = -np.inf
    dt = np.linspace(-.5, .5, len(maps))
    shifts = np.array([[13, -4], [14, -5], [-7, -12], [4, 12], [100, 500]])
    direct, indices = _sweep(maps, dt, shifts, 0)
    cached, reused = _sweep(maps, dt, shifts, 1)
    np.testing.assert_allclose(cached, direct, atol=2.e-6)
    np.testing.assert_array_equal(reused, indices)
    assert not np.isfinite(cached[0]).any()
    assert not np.isfinite(cached[:, -1]).any()


@pytest.mark.parametrize("mode", ["fast", "deep"])
def test_no_mask_leakage_or_impossible_motion(mode):
    cube, times, v = field()
    cube[5, 15:29, 24:44] = np.nan
    assert not search_tracks(cube, times, v[:1], mode=mode)
    assert not search_tracks(cube, times, [[100, 0]], mode=mode)


def test_hot_pixel_does_not_seed_track():
    times = np.arange(12)
    data = np.random.default_rng(72).normal(size=(12, 48, 64)).astype('f')
    data[:, 10, 15] = 1000
    assert not search_tracks(data, times, [[0., 0.]], threshold=6.)


def test_invalid_inputs():
    data, t, v = field()
    for kwargs in (dict(mode='typo'), dict(threshold=-1), dict(fwhm=np.nan),
                   dict(max_candidates=0), dict(reuse_mib=-1)):
        with pytest.raises(ValueError):
            search_tracks(data, t, v, **kwargs)
    with pytest.raises(ValueError):
        search_tracks(data, t*0, v)
    with pytest.raises(ValueError):
        search_tracks(data, t, [[1, np.nan]])
    with pytest.raises(ValueError):
        search_tracks(data*0, t, v)


def test_cli(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from astropy.io import fits
    from scripts.tracking_search import main

    cube, times, velocities = field()
    paths = [tmp_path/name for name in ('residuals.fits', 'times.txt', 'rates.txt')]
    fits.writeto(paths[0], cube)
    np.savetxt(paths[1], np.column_stack((times, np.full_like(times, 2.5))))
    np.savetxt(paths[2], velocities)
    monkeypatch.setattr(sys, 'argv', ['tracking_search', *map(str, paths), '--mode', 'deep'])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result['reference_s'] == 15.
    assert result['tracks'][0]['seed_index'] == 0


def test_subpixel_fit_moves_off_velocity_grid():
    cube, times, _ = field()
    # Keep the peak below the search cap to preserve its shape.
    cube *= .35
    cube += np.random.default_rng(555).normal(size=cube.shape)
    grid = [[.33, -.15]]
    fast = search_tracks(cube, times, grid)[0]
    deep = search_tracks(cube, times, grid, mode='deep')[0]
    assert deep.score > fast.score
    assert np.hypot(deep.vx-.4, deep.vy+.2) < np.hypot(fast.vx-.4, fast.vy+.2)
