"""Where Atlas keeps things.

RES_DIR   the program's own read-only files (screens, templates, built-in data).
DATA_DIR  everything Atlas writes: settings.json, library, projects, cache, output, Terrain, Paint, Edits.

Run from source (python -m atlas): DATA_DIR is the folder that holds the atlas folder, as it always was.
Installed program: DATA_DIR is <system drive>\\DownBadAtlas (no spaces, which DayZ Tools prefers). It can be moved
by setting the ATLAS_DATA_DIR environment variable, or by putting the folder path in a file called
data_folder.txt next to DownBadAtlas.exe.
"""
import os
import sys

FROZEN = bool(getattr(sys, "frozen", False))
RES_DIR = os.path.dirname(os.path.abspath(__file__))


def _edition():
    """'public' for the free map generator anyone can download, 'private' for DownBad's own Atlas. Set by an
    edition.txt next to this file (the public installer ships one) or the ATLAS_EDITION environment variable."""
    e = (os.environ.get("ATLAS_EDITION") or "").strip().lower()
    if not e:
        try:
            with open(os.path.join(RES_DIR, "edition.txt"), encoding="utf-8-sig") as f:
                e = f.read().strip().lower()
        except OSError:
            e = ""
    return "public" if e == "public" else "private"


EDITION = _edition()
PUBLIC = EDITION == "public"
# The GitHub repository that publishes the installer. Used only to tell people a newer version is out.
UPDATE_REPO = "Downbad-DayZ/downbad-atlas"
# The public generator has its own port and data folder, so it can run beside DownBad's own Atlas.
PORT = 8780 if PUBLIC else 8765
DATA_NAME = "DownBadAtlasMaps" if PUBLIC else "DownBadAtlas"


def _data_dir():
    env = (os.environ.get("ATLAS_DATA_DIR") or "").strip().strip('"')
    if env:
        return os.path.abspath(env)
    if not FROZEN:
        return os.path.dirname(RES_DIR)
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(sys.executable)), "data_folder.txt"), encoding="utf-8-sig") as f:
            p = f.read().strip().strip('"')
        if p:
            return os.path.abspath(p)
    except OSError:
        pass
    drive = os.environ.get("SystemDrive") or "C:"
    return os.path.join(drive + os.sep, DATA_NAME) if sys.platform == "win32" else os.path.join(os.path.expanduser("~"), DATA_NAME)


DATA_DIR = _data_dir()


def ensure():
    """Create the data folder. Returns an error text, or '' when it is usable."""
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        probe = os.path.join(DATA_DIR, ".write_test")
        with open(probe, "w") as f:
            f.write("ok")
        os.remove(probe)
        return ""
    except OSError as e:
        return f"Atlas cannot write to its data folder {DATA_DIR} ({e})."


def is_admin():
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        return False
