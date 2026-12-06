from PySide6.QtCore import QRectF

from photometry_app.ui.sky_view_grid import build_grid_path, clipped_segment, coordinate_text


def test_coordinate_labels_wrap_and_preserve_sign_and_precision():
    assert coordinate_text("RA", 360) == "RA 0h"
    assert coordinate_text("RA", 359.75) == "RA 23h 59m"
    assert coordinate_text("Az", -10) == "Az 350°"
    assert coordinate_text("Alt", -0.25) == "Alt −0° 15′"
    assert coordinate_text("Dec", 0.025) == "Dec +0° 01′ 30″"


def test_corner_crossing_with_both_endpoints_outside_reaches_both_edges():
    rect = QRectF(0, 0, 100, 60)
    samples = ((-4.0, 12.0), (12.0, -4.0))
    assert clipped_segment(*samples, (0, 0, 100, 60)) == ((0.0, 8.0), (8.0, 0.0))
    path, labels = build_grid_path((samples,), (("RA", 15),), rect, (0.02, 0.02))
    assert path.elementCount() == 2
    assert labels[0].text == "RA 1h"
    assert set(labels[0].anchors) == {(0.0, 8.0), (8.0, 0.0)}


def test_antipodal_wrap_does_not_draw_a_diameter():
    rect = QRectF(0, 0, 360, 180)
    samples = ((2.0, 90.0), (1.0, 90.0), (359.0, 90.0), (358.0, 90.0))
    path, _ = build_grid_path((samples,), (("Alt", 0),), rect, (1.0, 1.0))
    assert path.elementCount() == 4
    assert path.elementAt(2).isMoveTo()
