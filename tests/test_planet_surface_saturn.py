import numpy as np

from photometry_app.ui.planet_surfaces.saturn import rings


def test_saturn_ring_profile_sizes_and_fine_structure():
    radius = np.linspace(0, 3, 8192, dtype=np.float32).reshape(128, 64)
    rgba = rings(radius)
    assert rgba.shape == (128, 64, 4)
    assert np.all((rgba >= 0) & (rgba <= 1))
    alpha = rgba[..., 3]
    assert np.all(alpha[(radius < 1.23) | (radius > 2.27)] == 0)
    # In PS1P01 a measured depth of 2.1044 at 107,000 km is followed by
    # a saturated sample only 10 km farther out. Preserve that transition.
    pair = rings(np.array([107000., 107010.]) / 60268.)[:, 3]
    np.testing.assert_allclose(pair, [-np.expm1(-1.8 * 2.1044), 1.], atol=1e-6)
    assert rings(np.array([[2.1]])).shape == (1, 1, 4)


def test_saturn_main_rings_gaps_and_unpremultiplied_color():
    km = np.array([74490, 82000, 87450, 107000, 119000, 127000, 133600, 136771])
    rgba = rings(km / 60268)
    inside, c, maxwell, b, cassini, a, encke, outside = rgba[:, 3]
    assert inside == outside == 0
    # The measured occultation contains small nonzero residuals in both gaps.
    assert max(maxwell, encke) < .02
    np.testing.assert_allclose([maxwell, b, a], -np.expm1(-1.8*np.array([.0071, 2.1044, .4285])), atol=1e-6)
    assert 0 <= cassini < .12 < c < .45 < a < .85 < b <= 1
    assert np.all(rgba[1, :3] > c)
