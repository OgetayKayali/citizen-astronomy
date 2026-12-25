"""Keep the built-in time and Earth orientation tables available offline."""
from PyInstaller.utils.hooks import collect_data_files


datas = collect_data_files("skyfield", includes=["data/*"])
