"""Generate a double-clickable macOS .app bundle (~/Applications/Inkling Mac.app)
that launches the Inkling Mac Web Control Center and opens it in the default browser."""

from __future__ import annotations

import math
import os
import plistlib
import shutil
import stat
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path
from typing import Any

from . import __version__


def _write_png_icon(path: Path, size: int = 512) -> None:
    """Render a crisp 512x512 RGBA PNG app icon (macOS squircle dark obsidian + teal-indigo glowing orb)
    using pure Python standard library (zero Pillow dependency)."""
    raw = bytearray()
    cx = cy = size * 0.5
    pad = size * 0.08
    inner = size - 2 * pad
    corner = inner * 0.225

    for y in range(size):
        raw.append(0)  # PNG filter type 0 (None)
        dy_c = y - cy
        for x in range(size):
            # Rounded-square SDF for macOS icon shape
            dx = abs(x - cx) - (inner * 0.5 - corner)
            dy = abs(dy_c) - (inner * 0.5 - corner)
            sdf = math.hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0) - corner

            if sdf > 1.2:
                raw.extend((0, 0, 0, 0))
                continue

            alpha = 1.0 if sdf < -1.0 else max(0.0, min(1.0, (1.2 - sdf) / 2.2))

            # Normalized coords inside icon
            nx = (x - pad) / inner
            ny = (y - pad) / inner

            # Base dark navy-obsidian vertical gradient
            r = 10 + 10 * (1.0 - ny)
            g = 15 + 14 * (1.0 - ny)
            b = 28 + 24 * (1.0 - ny)

            # Subtle aurora glow
            d_teal = math.hypot(nx - 0.30, ny - 0.30)
            d_ind = math.hypot(nx - 0.72, ny - 0.72)
            glow_t = math.exp(-d_teal * d_teal * 5.5)
            glow_i = math.exp(-d_ind * d_ind * 4.5)
            r += 20 * glow_t + 65 * glow_i
            g += 120 * glow_t + 55 * glow_i
            b += 115 * glow_t + 145 * glow_i

            # Central orbital ring + twin dot glyph (Inkling mark)
            dist = math.hypot(nx - 0.5, ny - 0.5)
            ring = math.exp(-((dist - 0.255) ** 2) / 0.00055)
            core = math.exp(-((dist - 0.0) ** 2) / 0.0065)
            sat = math.exp(-(((nx - 0.68) ** 2 + (ny - 0.32) ** 2)) / 0.0018)

            # Diagonal gradient along glyph (teal -> indigo -> violet)
            t = max(0.0, min(1.0, (nx + ny) * 0.5))
            gr = 45 * (1 - t) + 129 * t
            gg = 212 * (1 - t) + 140 * t
            gb = 191 * (1 - t) + 248 * t

            mix = min(1.0, ring * 0.92 + core * 0.95 + sat * 1.0)
            r = r * (1.0 - mix) + gr * mix
            g = g * (1.0 - mix) + gg * mix
            b = b * (1.0 - mix) + gb * mix

            # Inner specular rim
            if -3.5 < sdf < 0.0:
                rim = 0.28 * (1.0 - ny * 0.6)
                r += 180 * rim
                g += 210 * rim
                b += 255 * rim

            raw.extend(
                (
                    int(max(0, min(255, r))),
                    int(max(0, min(255, g))),
                    int(max(0, min(255, b))),
                    int(max(0, min(255, alpha * 255))),
                )
            )

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(raw), level=6)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    path.write_bytes(png)


def _build_icns(dest_icns: Path) -> bool:
    """Create a multi-resolution macOS .icns using sips + iconutil if available."""
    sips = shutil.which("sips")
    iconutil = shutil.which("iconutil")
    if not sips or not iconutil:
        return False
    with tempfile.TemporaryDirectory(prefix="inkling-icon-") as tmp:
        tmp_p = Path(tmp)
        src_png = tmp_p / "base_512.png"
        _write_png_icon(src_png, 512)
        iconset = tmp_p / "AppIcon.iconset"
        iconset.mkdir()
        sizes = [
            (16, "icon_16x16.png"),
            (32, "icon_16x16@2x.png"),
            (32, "icon_32x32.png"),
            (64, "icon_32x32@2x.png"),
            (128, "icon_128x128.png"),
            (256, "icon_128x128@2x.png"),
            (256, "icon_256x256.png"),
            (512, "icon_256x256@2x.png"),
            (512, "icon_512x512.png"),
        ]
        for sz, fname in sizes:
            subprocess.run(
                [sips, "-z", str(sz), str(sz), str(src_png), "--out", str(iconset / fname)],
                capture_output=True,
                check=False,
            )
        r = subprocess.run(
            [iconutil, "-c", "icns", str(iconset), "-o", str(dest_icns)],
            capture_output=True,
        )
        return r.returncode == 0 and dest_icns.is_file()


def install_macos_app(
    app_dir: Path | None = None,
    cli_path: Path | None = None,
) -> dict[str, Any]:
    """Build and install `Inkling Mac.app` into ~/Applications (or app_dir)."""
    target_parent = app_dir or (Path.home() / "Applications")
    target_parent.mkdir(parents=True, exist_ok=True)
    app_bundle = target_parent / "Inkling Mac.app"
    contents = app_bundle / "Contents"
    macos_dir = contents / "MacOS"
    res_dir = contents / "Resources"

    if app_bundle.exists():
        shutil.rmtree(app_bundle)
    macos_dir.mkdir(parents=True)
    res_dir.mkdir(parents=True)

    repo_root = Path(__file__).resolve().parent.parent
    cli = cli_path or (repo_root / "bin" / "inkling-mac")
    if not cli.exists():
        cli = Path.home() / ".local" / "bin" / "inkling-mac"

    launcher = macos_dir / "InklingMac"
    launcher_script = f"""#!/bin/bash
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$HOME/.local/bin:$HOME/.local/share/mise/shims:$PATH"
CLI="{cli}"
if [ ! -x "$CLI" ]; then
  CLI="$HOME/.local/bin/inkling-mac"
fi
exec "$CLI" gui --daemon --open
"""
    launcher.write_text(launcher_script, encoding="utf-8")
    launcher.chmod(launcher.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    icns_path = res_dir / "AppIcon.icns"
    icon_built = _build_icns(icns_path)

    plist = {
        "CFBundleName": "Inkling Mac",
        "CFBundleDisplayName": "Inkling Mac",
        "CFBundleIdentifier": "dev.inkling-mac.control-center",
        "CFBundleVersion": __version__,
        "CFBundleShortVersionString": __version__,
        "CFBundleExecutable": "InklingMac",
        "CFBundlePackageType": "APPL",
        "CFBundleIconFile": "AppIcon" if icon_built else "",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "LSUIElement": False,
    }
    with open(contents / "Info.plist", "wb") as fh:
        plistlib.dump(plist, fh)

    return {
        "installed": True,
        "app_path": str(app_bundle),
        "icon_built": icon_built,
    }
