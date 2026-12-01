"""Automated unit & integration tests for inkling-mac (config, catalog, downloader, runner, macOS .app, Web GUI API)."""

from __future__ import annotations

import http.server
import json
import os
import plistlib
import socketserver
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from inkling_mac import catalog, config, downloader, macos_app, runner
from inkling_mac.web.server import ControlCenterHandler


class MockHFServer:
    """Tiny local HTTP server mimicking HF API + Range-resumable file downloads."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        self.range_hits = 0
        parent = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                if self.path.startswith("/api/models/"):
                    body = json.dumps(
                        {
                            "sha": "abc123",
                            "downloads": 42,
                            "likes": 7,
                            "siblings": [
                                {"rfilename": "weights.safetensors", "size": len(parent.payload)},
                                {"rfilename": "mtplx-pack.json", "size": 2},
                                {"rfilename": "preview.gif", "size": 999999},
                            ],
                        }
                    ).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.endswith("/mtplx-pack.json"):
                    body = b"{}"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path.endswith("/weights.safetensors"):
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start = int(rng.split("=")[1].split("-")[0])
                        chunk = parent.payload[start:]
                        parent.range_hits += 1
                        self.send_response(206)
                        self.send_header("Content-Length", str(len(chunk)))
                        self.end_headers()
                        self.wfile.write(chunk)
                        return
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(parent.payload)))
                    self.end_headers()
                    self.wfile.write(parent.payload)
                    return

                self.send_response(404)
                self.end_headers()

        self.httpd = socketserver.TCPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.httpd.shutdown()
        self.httpd.server_close()


class TestInklingMac(unittest.TestCase):
    def test_catalog_integrity(self):
        self.assertGreaterEqual(len(catalog.MODEL_RECIPES), 5)
        rec = catalog.RECIPES_BY_ID["pi-adapted-fp16"]
        self.assertTrue(rec.recommended)
        self.assertEqual(rec.merge_precision, "fp16")
        self.assertIn(rec.profile_id, catalog.PROFILES_BY_ID)
        for r in catalog.MODEL_RECIPES:
            self.assertIn("/", r.hf_repo)
            self.assertIn(r.profile_id, catalog.PROFILES_BY_ID)

    def test_validate_repo_id(self):
        self.assertEqual(
            downloader.validate_repo_id("https://huggingface.co/Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed/"),
            "Youssofal/Inkling-2-Mini-MTPLX-Bare-Speed",
        )
        with self.assertRaises(ValueError):
            downloader.validate_repo_id("not-a-repo")
        with self.assertRaises(ValueError):
            downloader.validate_repo_id("a/b/c")

    def test_resumable_hf_download(self):
        payload = b"0123456789abcdef" * 1024
        with MockHFServer(payload) as srv, tempfile.TemporaryDirectory() as tmp:
            old_api, old_web = downloader.HF_API_BASE, downloader.HF_WEB_BASE
            downloader.HF_API_BASE = f"http://127.0.0.1:{srv.port}/api/models"
            downloader.HF_WEB_BASE = f"http://127.0.0.1:{srv.port}"
            try:
                dest = Path(tmp) / "pack"
                dest.mkdir()
                # Pre-seed partial file to test HTTP 206 Range resume
                (dest / "weights.safetensors.part").write_bytes(payload[:1000])
                events = []
                res = downloader.download_hf_files(
                    "demo/test-pack",
                    dest_dir=dest,
                    progress_cb=lambda ev: events.append(ev),
                )
                self.assertEqual(res["file_count"], 2)  # preview.gif excluded automatically
                self.assertEqual((dest / "weights.safetensors").read_bytes(), payload)
                self.assertEqual((dest / "mtplx-pack.json").read_bytes(), b"{}")
                self.assertEqual(srv.range_hits, 1)
                self.assertTrue(any(e["percent"] == 100.0 for e in events))
            finally:
                downloader.HF_API_BASE = old_api
                downloader.HF_WEB_BASE = old_web

    def test_config_roundtrip_and_pi_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            old_cfg_dir, old_cfg_path = config.CONFIG_DIR, config.CONFIG_PATH
            old_home = os.environ.get("HOME")
            try:
                config.CONFIG_DIR = Path(tmp) / "cfg"
                config.CONFIG_PATH = config.CONFIG_DIR / "config.json"
                os.environ["HOME"] = tmp

                cfg = config.load_config()
                cfg["server"]["mtp_depth"] = 4
                config.save_config(cfg)

                reloaded = config.load_config()
                self.assertEqual(reloaded["server"]["mtp_depth"], 4)

                synced = runner.sync_pi_config("mtplx", reloaded)
                self.assertEqual(synced["model_id"], "inkling-pi")
                models_json = json.loads((Path(tmp) / ".pi" / "agent" / "models.json").read_text())
                settings_json = json.loads((Path(tmp) / ".pi" / "agent" / "settings.json").read_text())
                self.assertEqual(models_json["providers"]["inkling-local"]["models"][0]["id"], "inkling-pi")
                self.assertEqual(settings_json["defaultModel"], "inkling-pi")
            finally:
                config.CONFIG_DIR = old_cfg_dir
                config.CONFIG_PATH = old_cfg_path
                if old_home is not None:
                    os.environ["HOME"] = old_home

    def test_macos_app_bundle_builder(self):
        with tempfile.TemporaryDirectory() as tmp:
            res = macos_app.install_macos_app(app_dir=Path(tmp))
            app = Path(res["app_path"])
            self.assertTrue(app.is_dir())
            plist_path = app / "Contents" / "Info.plist"
            launcher = app / "Contents" / "MacOS" / "InklingMac"
            self.assertTrue(plist_path.is_file())
            self.assertTrue(launcher.is_file())
            self.assertTrue(os.access(launcher, os.X_OK))
            with open(plist_path, "rb") as fh:
                pl = plistlib.load(fh)
            self.assertEqual(pl["CFBundleName"], "Inkling Mac")

    def test_web_control_center_api_and_csrf_guard(self):
        httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ControlCenterHandler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            # Static index & assets
            with urllib.request.urlopen(base + "/", timeout=5) as r:
                html = r.read().decode("utf-8")
                self.assertEqual(r.status, 200)
                self.assertIn("Inkling Mac", html)
            for asset in ("/static/app.css", "/static/app.js"):
                with urllib.request.urlopen(base + asset, timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    self.assertGreater(len(r.read()), 500)

            # Overview & benchmarks JSON
            with urllib.request.urlopen(base + "/api/overview", timeout=5) as r:
                ov = json.load(r)
                self.assertIn("hardware", ov)
                self.assertIn("profiles", ov)
                self.assertIn("catalog", ov)
                self.assertIn("volumes", ov)
            with urllib.request.urlopen(base + "/api/benchmarks", timeout=5) as r:
                bm = json.load(r)
                self.assertGreaterEqual(len(bm["headline"]), 3)

            # Cross-origin POST must be blocked with 403
            req = urllib.request.Request(
                base + "/api/server/stop",
                data=b"{}",
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
                method="POST",
            )
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(ctx.exception.code, 403)
            ctx.exception.close()
        finally:
            httpd.shutdown()
            httpd.server_close()


    def test_pi_cli_config_and_web_api_pi_config(self):
        from inkling_mac import cli

        with tempfile.TemporaryDirectory() as tmp:
            old_cfg_dir, old_cfg_path = config.CONFIG_DIR, config.CONFIG_PATH
            old_home = os.environ.get("HOME")
            httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), ControlCenterHandler)
            port = httpd.server_address[1]
            t = threading.Thread(target=httpd.serve_forever, daemon=True)
            t.start()
            try:
                config.CONFIG_DIR = Path(tmp) / "cfg"
                config.CONFIG_PATH = config.CONFIG_DIR / "config.json"
                os.environ["HOME"] = tmp

                # 1. CLI `pi config` updates config.json and ~/.pi/agent/*
                rc = cli.main(["pi", "config", "--thinking", "medium", "--temperature", "0.7", "--reserve-tokens", "16384"])
                self.assertEqual(rc, 0)
                pi_info = runner.read_pi_config()
                self.assertEqual(pi_info["thinking_level"], "medium")
                self.assertAlmostEqual(pi_info["temperature"], 0.7)
                self.assertEqual(pi_info["reserve_tokens"], 16384)

                # 2. Web API POST /api/pi/config updates & re-syncs
                body = json.dumps(
                    {
                        "default_thinking_level": "high",
                        "temperature": 1.0,
                        "reserve_tokens": 32768,
                        "auto_sync": True,
                        "profile": "mtplx",
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/pi/config",
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=5) as r:
                    resp = json.load(r)
                self.assertTrue(resp["saved"])
                self.assertEqual(resp["synced"]["thinking_level"], "high")
                self.assertEqual(resp["synced"]["reserve_tokens"], 32768)
                self.assertAlmostEqual(resp["synced"]["temperature"], 1.0)

                # 3. Invalid temperature rejected cleanly with 400
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/pi/config",
                    data=json.dumps({"temperature": 5.0}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx.exception.code, 400)
                ctx.exception.close()
            finally:
                httpd.shutdown()
                httpd.server_close()
                config.CONFIG_DIR = old_cfg_dir
                config.CONFIG_PATH = old_cfg_path
                if old_home is not None:
                    os.environ["HOME"] = old_home


if __name__ == "__main__":
    unittest.main()
