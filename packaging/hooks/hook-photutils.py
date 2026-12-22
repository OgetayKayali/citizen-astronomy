"""Include Photutils extensions imported from compiled code."""

from PyInstaller.utils.hooks import collect_submodules

# PyInstaller cannot see Cython imports such as geometry.core and, in
# Photutils 3.1, aperture._batch_outside. Use the installed wheel's modules.
hiddenimports = []
for package in ("photutils.aperture", "photutils.geometry"):
    hiddenimports += collect_submodules(
        package, filter=lambda name: ".tests" not in name, on_error="raise"
    )
