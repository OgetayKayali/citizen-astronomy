from PyInstaller.utils.hooks import collect_submodules, copy_metadata

# The distribution name differs from the import name. Fit records include it.
datas = copy_metadata("batman-package")
hiddenimports = collect_submodules("batman")
