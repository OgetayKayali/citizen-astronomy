"""Exercise the same GUI, worker, FITS and WCS paths as Discover."""
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
import pytest
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PySide6.QtWidgets import QApplication

from photometry_app.core import discovery, tracking_cuda_driver
from photometry_app.core.models import ObservationMetadata
from photometry_app.core.settings import AppSettings, _settings_from_payload, _settings_payload
from photometry_app.ui.dialogs import AsteroidDiscoveryOptionsDialog, AsteroidDiscoveryRunOptions, SettingsDialog
from photometry_app.ui.workers import AsteroidDiscoveryWorker


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_algorithm_controls_and_settings(app, tmp_path):
    defaults = AppSettings.from_root(tmp_path)
    dialog = SettingsDialog(tmp_path, defaults)
    assert dialog._sweep_algorithm_input.currentData() == 'deep'
    assert dialog._sweep_backend_input.currentData() == 'auto'
    dialog._asteroid_discovery_enable_synthetic_sweep_input.setChecked(True)
    dialog._sweep_algorithm_input.setCurrentIndex(dialog._sweep_algorithm_input.findData('v3'))
    dialog._sweep_backend_input.setCurrentIndex(dialog._sweep_backend_input.findData('cpu'))
    saved = _settings_payload(dialog.build_settings(), tmp_path)
    stored = _settings_from_payload(saved, tmp_path/'settings.json', False)
    assert stored.asteroid_discovery_enable_synthetic_sweep
    assert stored.asteroid_discovery_synthetic_sweep_algorithm == 'v3'
    assert stored.asteroid_discovery_synthetic_sweep_backend == 'cpu'
    dialog._restore_defaults()
    assert dialog._sweep_algorithm_input.currentData() == 'deep'
    assert dialog._sweep_backend_input.currentData() == 'auto'
    dialog.close()

    options = AsteroidDiscoveryOptionsDialog(
        AsteroidDiscoveryRunOptions(), frame_paths=[], frame_metadata={}, pixel_scale_arcsec_per_pixel=None)
    assert not options.build_options().enable_synthetic_sweep
    options._sweep_group.setChecked(True)
    for method in ('classic', 'deep', 'v3', 'fast'):
        options._sweep_algorithm_input.setCurrentIndex(options._sweep_algorithm_input.findData(method))
        result = options.build_options()
        assert result.enable_synthetic_sweep
        assert result.synthetic_sweep_algorithm == method
        assert options._sweep_backend_input.isEnabled() == (method != 'classic')
        assert result.synthetic_sweep_backend == 'auto'
    options.close()
    debug = AsteroidDiscoveryOptionsDialog(
        AsteroidDiscoveryRunOptions(enable_synthetic_sweep=True, synthetic_sweep_algorithm="fast"),
        frame_paths=[], frame_metadata={}, pixel_scale_arcsec_per_pixel=None, residual_only=True)
    assert debug._sweep_group.isHidden()
    assert debug.build_options().enable_synthetic_sweep
    assert debug.build_options().synthetic_sweep_algorithm == "fast"
    debug.close()


def test_preserve_old_fits_exports(tmp_path):
    old = _settings_from_payload(dict(asteroid_discovery_synthetic_sweep_save_stacks=True),
                                 tmp_path/'settings.json', False)
    assert old.asteroid_discovery_synthetic_sweep_algorithm == 'classic'


@pytest.mark.parametrize("algorithm", ["v3", "fast", "deep"])
def test_sweep_skips_unmeasurable_window(tmp_path, algorithm):
    paths, metadata = _test_frames(tmp_path)
    for path in paths:
        with fits.open(path, mode="update") as hdus:
            hdus[0].data[:] = 0.
    result = discovery.discover_unmatched_moving_candidates(
        paths, frame_metadata=metadata, known_detection_result=None,
        assume_aligned=True, enable_synthetic_sweep=True,
        synthetic_sweep_algorithm=algorithm, synthetic_sweep_backend="cpu",
    )
    assert "Skipped a sweep window" in result.report_text
    assert "noise" in result.report_text
    assert not result.candidates


def _test_frames(root):
    wcs = WCS(naxis=2)
    wcs.wcs.ctype = ['RA---TAN', 'DEC--TAN']
    wcs.wcs.crpix = [40., 40.]
    wcs.wcs.crval = [150., 12.]
    wcs.wcs.cdelt = [-1/3600, 1/3600]
    rng = np.random.default_rng(551)
    y, x = np.indices((80, 80))
    paths, metadata = [], {}
    # Deliberately start near the end to check both reference epochs.
    for i in [5, 0, 1, 2, 3, 4, 6]:
        path = root/f'frame_{i}.fits'
        data = rng.normal(size=x.shape)+12*np.exp(-.5*((x-30-2*i)**2+(y-40)**2))
        fits.writeto(path, data.astype('f'), wcs.to_header())
        paths.append(path)
        stamp = datetime(2025, 1, 1, tzinfo=UTC)+timedelta(minutes=10*i)
        metadata[str(path.resolve())] = ObservationMetadata(stamp, 'r', 30., 80, 80, 'test')
    return paths, metadata


@pytest.mark.parametrize('algorithm', ['v3', 'fast', 'deep'])
@pytest.mark.parametrize('device', ['cpu', 'fallback', 'cuda'])
def test_worker_recovers_injected_track(app, tmp_path, monkeypatch, algorithm, device):
    if device == 'cuda' and os.environ.get('NEA3_GPU_TEST') != '1':
        pytest.skip('Set NEA3_GPU_TEST=1 for a hardware check')
    paths, metadata = _test_frames(tmp_path)
    if device != 'cuda':
        def unavailable(*_):
            if device == 'cpu':
                pytest.fail('CPU-only run tried to start CUDA')
            raise RuntimeError('test device unavailable')

        monkeypatch.setattr(tracking_cuda_driver, 'compile_ptx', unavailable)
        # v3 ships precompiled PTX and bypasses the runtime compiler.
        monkeypatch.setattr('photometry_app.core.nea_tracking_v3.precompiled_ptx', unavailable)
    # Run the real residual pass with a high cut so the injected track
    # can only be recovered by the final sweep.
    worker = AsteroidDiscoveryWorker(
        frame_paths=paths, frame_metadata=metadata, reference_path=paths[0],
        known_detection_result=None, settings=AppSettings.from_root(tmp_path),
        assume_aligned=True, max_parallel_workers=1, enable_synthetic_sweep=True,
        auto_continue_synthetic_sweep=True, synthetic_sweep_algorithm=algorithm,
        synthetic_sweep_backend='cpu' if device == 'cpu' else 'auto',
        synthetic_sweep_motion_step_px_per_hour=12, synthetic_sweep_angle_step_deg=90,
        residual_min_snr=100., detection_fwhm=2.35)
    results, failures = [], []
    worker.discovery_completed.connect(results.append)
    worker.discovery_failed.connect(failures.append)
    worker.start()
    assert worker.wait(60000)
    app.processEvents()
    assert not failures, failures
    result, = results
    expected = {'cuda': 'CUDA (GPU)', 'fallback': 'CPU fallback', 'cpu': 'used CPU.'}
    assert expected[device] in result.report_text
    if device == 'fallback':
        assert 'test device unavailable' in result.methods_summary_text
    track = result.candidates[0]
    assert track.sweep_algorithm == algorithm and track.sweep_score >= 6.
    assert algorithm.lower() in discovery.candidate_discovery_method_label(track).lower()
    assert track.motion_px_per_hour == pytest.approx(12, abs=.6)
    assert track.start_x == pytest.approx(30, abs=.6)
    assert track.end_x == pytest.approx(42, abs=.6)
    assert all(d.ra_deg is not None for d in track.frame_detections)
    assert len(track.frame_detections) == 7


@pytest.mark.parametrize("algorithm", ["v3", "fast", "deep"])
@pytest.mark.parametrize("backend", ["auto", "cpu"])
def test_sweep_cancel_releases_device_without_retry(algorithm, backend):
    if backend == "auto" and os.environ.get("NEA3_GPU_TEST") != "1":
        pytest.skip("Set NEA3_GPU_TEST=1 for a hardware check")
    data = np.random.default_rng(79).normal(size=(5, 64, 64)).astype("f")
    notes = []
    calls = 0

    def cancel_during_search():
        nonlocal calls
        calls += 1
        # One initial check and one per image precede the first velocity batch.
        if calls == 7:
            raise discovery.DiscoveryCancelledError("user cancelled")

    with tracking_cuda_driver.measure_device_memory() as memory:
        with pytest.raises(discovery.DiscoveryCancelledError, match="user cancelled"):
            discovery.run_tracking(
                data, np.arange(5), np.array([[1., 0.], [2., 0.]]),
                algorithm=algorithm, backend=backend, threshold=6., fwhm=2.5, exposures=[0.]*5,
                limit=5, checkpoint=cancel_during_search, report=notes.append,
            )
    assert calls == 7
    assert not any("fallback" in note for note in notes)
    assert memory.live == 0
    assert (memory.peak > 0) == (backend == "auto")
