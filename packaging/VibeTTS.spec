# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the portable VibeTTS build (one-folder).
# Build via scripts\build.ps1 (generates build\vibetts.ico first).
import os

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

# SPECPATH is the folder containing this spec (packaging/); the repo root is its parent.
ROOT = os.path.abspath(os.path.join(SPECPATH, os.pardir))

datas = [(os.path.join(ROOT, "config.example.toml"), ".")]
# VTF-07: the web reader (served by vibetts.reader_server from vibetts/web)
datas += [(os.path.join(ROOT, "vibetts", "web"), "vibetts/web")]
datas += collect_data_files("sv_ttk")
datas += collect_data_files("kokoro_onnx")       # config.json (vocabulary)
datas += collect_data_files("py3langid")        # the language model (data/model.plzma)
datas += collect_data_files("espeakng_loader")   # espeak-ng-data (phoneme rules)
# VTF-09: bundled Higgs preset voices (pre-encoded codes + transcripts), same folder layout
datas += [(os.path.join(ROOT, "vibetts", "voices", "higgs"), "vibetts/voices/higgs")]
binaries = collect_dynamic_libs("espeakng_loader")  # espeak-ng.dll

hiddenimports = [
    "pynput.keyboard._win32",
    "pynput.mouse._win32",
    "pystray._win32",
    # imported lazily from vibetts.app
    "vibetts.settings_ui",
    "vibetts.model_setup",
    "vibetts.single_instance",
    "vibetts.selection",
    "vibetts.textprep",
    # VTF-06: Supertonic engine (imported lazily, model files are downloaded, not bundled)
    "vibetts.supertonic",
    "soxr",
    "soxr.soxr_ext",
    # VTF-09: Higgs Audio v3 engine (lazy; the model is downloaded, the presets are bundled)
    "vibetts.higgs",
    "tokenizers",
    # VTF-10: Kitten TTS 2 Mini engine and its text front end (lazy; the model is downloaded, not bundled)
    "vibetts.kitten",
    "vibetts.kitten_g2p",
    # VTF-04: export to audio files + local MCP server (all imported lazily)
    "vibetts.docload",
    "vibetts.export",
    "vibetts.mcp_server",
    "lameenc",
    "pypdf",
    # VTF-07: book reader, library, reader API server, "Open with" registration (all lazy)
    "vibetts.reading",
    "vibetts.library",
    "vibetts.reader_server",
    "vibetts.fileassoc",
]

a = Analysis(
    [os.path.join(ROOT, "run.pyw")],
    pathex=[ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    runtime_hooks=[],
    excludes=["pytest", "_pytest", "tests", "pip", "setuptools", "pyinstaller", "PyInstaller"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VibeTTS",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    icon=os.path.join(ROOT, "build", "vibetts.ico"),
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="VibeTTS",
)
