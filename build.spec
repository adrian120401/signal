# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

mediapipe_datas = collect_data_files("mediapipe")
mediapipe_binaries = collect_dynamic_libs("mediapipe")

datas = [
    ("app/resources", "app/resources"),
    ("models", "models"),
] + mediapipe_datas

a = Analysis(
    ["app/main.py"],
    pathex=[],
    binaries=mediapipe_binaries,
    datas=datas,
    hiddenimports=[
        "pyttsx3.drivers", "pyttsx3.drivers.sapi5",
        "sklearn.ensemble._forest", "sklearn.svm._classes",
        "sklearn.calibration",
        "sklearn.neural_network._multilayer_perceptron", "sklearn.pipeline",
        "sklearn.preprocessing._data",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="SIGNAL",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    icon="app/resources/icon.ppm",
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="SIGNAL",
)
