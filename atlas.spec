# PyInstaller recipe for DownBad Atlas.  Build with:  pyinstaller atlas.spec --noconfirm
# Produces dist/DownBadAtlas/ (a folder with DownBadAtlas.exe), which the installer script then wraps.
import os
EXTRA = [("atlas/edition.txt", "atlas")] if os.path.exists("atlas/edition.txt") else []   # the public map generator ships one
a = Analysis(
    ["run_atlas.py"],
    pathex=["."],
    datas=[("atlas/ui", "atlas/ui"), ("atlas/data", "atlas/data"),
           ("atlas/templates", "atlas/templates"), ("atlas/packs", "atlas/packs")] + EXTRA,
    hiddenimports=["winreg", "atlas.nature", "atlas.landform", "atlas.region", "atlas.networks", "atlas.story"],
    excludes=["tkinter", "matplotlib", "scipy", "pandas", "pytest", "IPython"],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="DownBadAtlas",
    console=False,            # no black window; messages go to atlas_log.txt in the data folder
    uac_admin=True,           # Atlas needs to see the DayZ Tools work drive, which is mounted for administrators
    icon="assets/icon.ico",
)
coll = COLLECT(exe, a.binaries, a.datas, name="DownBadAtlas")
