# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller one-folder build for the Steam Recommender desktop application.

Usage (from the app/ folder, inside the project virtual environment):

    pyinstaller --noconfirm --clean steam_recommender.spec

Artifacts are read from ``STEAM_RECOMMENDER_ARTIFACTS`` when set, otherwise
from the ``app/`` folder itself. The slim application table is converted from
``games_app_table.parquet`` to ``games_app_table.pkl.gz`` at build time so the
frozen application does not need pyarrow.
"""

import gzip
import json
import os
import pickle
from pathlib import Path

APP_DIR = Path(SPECPATH).resolve()
ARTIFACTS_DIR = Path(os.environ.get("STEAM_RECOMMENDER_ARTIFACTS", APP_DIR)).resolve()
BUILD_ARTIFACTS = APP_DIR / "build" / "artifacts"
BUILD_ARTIFACTS.mkdir(parents=True, exist_ok=True)

meta = json.loads((ARTIFACTS_DIR / "model_metadata.json").read_text(encoding="utf-8"))

pkl_target = BUILD_ARTIFACTS / "games_app_table.pkl.gz"
pkl_source = ARTIFACTS_DIR / "games_app_table.pkl.gz"
if pkl_source.exists():
    pkl_target.write_bytes(pkl_source.read_bytes())
else:
    import pandas as pd

    table = pd.read_parquet(ARTIFACTS_DIR / "games_app_table.parquet")
    with gzip.open(pkl_target, "wb", compresslevel=6) as handle:
        pickle.dump(table, handle, protocol=pickle.HIGHEST_PROTOCOL)

datas = [
    (str(pkl_target), "artifacts"),
    (str(ARTIFACTS_DIR / "model_metadata.json"), "artifacts"),
    (str(APP_DIR / "assets" / "fonts"), "assets/fonts"),
]
for matrix_name in (
    f"{meta['best_content_model']}_feature_matrix.npz",
    f"{meta['structured_model']}_feature_matrix.npz",
):
    datas.append((str(ARTIFACTS_DIR / matrix_name), "artifacts"))
for csv_name in ("model_leaderboard.csv", "selectable_model_leaderboard.csv"):
    if (ARTIFACTS_DIR / csv_name).exists():
        datas.append((str(ARTIFACTS_DIR / csv_name), "artifacts"))

a = Analysis(
    ["run_desktop.py"],
    pathex=[str(APP_DIR)],
    binaries=[],
    datas=datas,
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=[
        "sklearn",
        "scipy",
        "lightgbm",
        "pyarrow",
        "matplotlib",
        "IPython",
        "jupyter",
        "notebook",
        "pytest",
        "hypothesis",
        "streamlit",
        "tkinter",
        "PIL",
        "PySide6.QtNetwork",
        "PySide6.QtQml",
        "PySide6.QtQuick",
        "PySide6.QtQuickWidgets",
        "PySide6.QtSql",
        "PySide6.QtTest",
        "PySide6.QtXml",
        "PySide6.QtOpenGL",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtDBus",
        "PySide6.QtPrintSupport",
        "PySide6.QtWebEngineCore",
        "PySide6.QtWebEngineWidgets",
        "PySide6.QtWebChannel",
        "PySide6.QtMultimedia",
        "PySide6.QtCharts",
        "PySide6.QtDataVisualization",
        "PySide6.Qt3DCore",
        "PySide6.Qt3DRender",
        "PySide6.QtPositioning",
        "PySide6.QtSensors",
        "PySide6.QtSerialPort",
        "PySide6.QtBluetooth",
        "PySide6.QtNfc",
        "PySide6.QtWebSockets",
        "PySide6.QtStateMachine",
        "PySide6.QtHelp",
        "PySide6.QtUiTools",
        "PySide6.QtDesigner",
        "pandas.tests",
        "numpy.tests",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SteamRecommender",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(APP_DIR / "assets" / "app_icon.ico"),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="SteamRecommender",
)
