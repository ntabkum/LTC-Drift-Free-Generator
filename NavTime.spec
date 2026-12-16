# PyInstaller spec for NavTime. Build with:  pyinstaller NavTime.spec
import re
import sys

VERSION = re.search(r'APP_VERSION = "([^"]+)"', open("NavTime.py").read()).group(1)
IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"

a = Analysis(
    ["NavTime.py"],
    datas=[("assets", "assets")],
    hiddenimports=["waitress", "psutil", "sounddevice"],
    excludes=["tkinter"],
)
pyz = PYZ(a.pure)

if IS_MAC:
    # macOS: folder-style bundle inside NavTime.app (starts faster than one-file)
    exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="NavTime",
              console=False, icon="assets/NavTime.icns")
    coll = COLLECT(exe, a.binaries, a.datas, name="NavTime")
    app = BUNDLE(
        coll,
        name="NavTime.app",
        icon="assets/NavTime.icns",
        bundle_identifier="com.navtime.timecode",
        version=VERSION,
        info_plist={
            "CFBundleName": "NavTime",
            "CFBundleDisplayName": "NavTime",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "NSMicrophoneUsageDescription": "NavTime does not record audio.",
            "LSMinimumSystemVersion": "12.0",
        },
    )
else:
    # Windows (and Linux): a single NavTime executable
    exe = EXE(
        pyz, a.scripts, a.binaries, a.datas, [],
        name="NavTime",
        console=False,
        icon="assets/NavTime.ico" if IS_WIN else None,
        version="version_info.txt" if IS_WIN else None,
        upx=False,
    )
