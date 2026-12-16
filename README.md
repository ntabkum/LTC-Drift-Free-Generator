# NavTime

SMPTE LTC timecode generator with a browser interface. Version **1.0.0**.

## Run from source
    pip install -r requirements.txt
    python NavTime.py

## Build the apps
Releases are built by GitHub Actions (`.github/workflows/build.yml`) for
**macOS 15**, **macOS latest** (both Apple Silicon) and **Windows x64**.

To publish a release:
1. Set `APP_VERSION` in `NavTime.py` (and the version numbers in `version_info.txt`).
2. Commit, then tag and push:

       git tag v1.0.0
       git push origin v1.0.0

The workflow builds all three apps, smoke-tests each one, and attaches the zips
plus `SHA256SUMS.txt` to a GitHub release. Pushes to branches and pull requests
build and test without releasing. You can also run it by hand from the Actions tab.

Build locally: `pip install -r requirements-build.txt && pyinstaller NavTime.spec`

## Icons
`assets/icon.svg` and `assets/favicon.svg` are the sources. Run
`pip install cairosvg pillow && python tools/make_icons.py` to regenerate the
favicons, touch icon, web manifest, `NavTime.ico` (Windows) and `NavTime.icns` (macOS).

## Timing: no frame skips, no drift
LTC receivers lock to the *rate* of the signal, so NavTime counts frames (+1 each, never
repeated or skipped) instead of re-reading the clock for every frame. A slow control loop
(`FrameDiscipline`, same code in Python and JavaScript) shortens or lengthens frames by a few
ppm, at most 300 ppm, so the count stays on the NTP-corrected time of day even though the sound
card's crystal is a little off. A jump larger than 0.5 s (start-up, a clock step, DST) re-jams the counter.

- NTP is measured with the round-trip delay removed, using the fastest of 4 readings and the
  median of the last 5 syncs, and refreshed every 30 s in every audio mode.
- Browser audio re-measures its offset to the server every 10 s (`/api/clock`).
- The line under the timecode shows the smoothed phase error and the current rate correction.
- Allow about 10 minutes after Start for the loop to settle fully (to about 1 ms).
- **Time Offset** trims the absolute alignment (for example the latency of an audio interface).
