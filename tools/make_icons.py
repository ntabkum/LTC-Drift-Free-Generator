"""Regenerates every icon in assets/ from assets/icon.svg and assets/favicon.svg.

    pip install cairosvg pillow
    python tools/make_icons.py
"""
import io
import json
import pathlib

import cairosvg
from PIL import Image

ASSETS = pathlib.Path(__file__).resolve().parent.parent / "assets"


def render(svg, size):
    png = cairosvg.svg2png(url=str(ASSETS / svg), output_width=size, output_height=size)
    return Image.open(io.BytesIO(png)).convert("RGBA")


def main():
    # Browser favicons (simplified artwork)
    for size in (16, 32, 48):
        render("favicon.svg", size).save(ASSETS / f"favicon-{size}.png")
    render("favicon.svg", 48).save(
        ASSETS / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)]
    )

    # Home-screen / PWA icons (full artwork)
    render("icon.svg", 180).save(ASSETS / "apple-touch-icon.png")
    render("icon.svg", 192).save(ASSETS / "icon-192.png")
    render("icon.svg", 512).save(ASSETS / "icon-512.png")
    render("icon.svg", 1024).save(ASSETS / "icon-1024.png")

    master = render("icon.svg", 1024)
    # Windows application icon
    master.save(
        ASSETS / "NavTime.ico",
        sizes=[(s, s) for s in (16, 24, 32, 48, 64, 128, 256)],
    )
    # macOS application icon (Pillow writes .icns directly, no iconutil needed)
    master.save(ASSETS / "NavTime.icns")

    (ASSETS / "site.webmanifest").write_text(
        json.dumps(
            {
                "name": "NavTime",
                "short_name": "NavTime",
                "icons": [
                    {"src": "/assets/icon-192.png", "sizes": "192x192", "type": "image/png"},
                    {"src": "/assets/icon-512.png", "sizes": "512x512", "type": "image/png"},
                ],
                "theme_color": "#0f172a",
                "background_color": "#0f172a",
                "display": "standalone",
            },
            indent=2,
        )
        + "\n"
    )
    print("Icons written to", ASSETS)


if __name__ == "__main__":
    main()
