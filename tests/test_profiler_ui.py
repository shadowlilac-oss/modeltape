"""Tests for modeltape/profile/: zero-overhead collector, GB10 KPI math, TBPlugin HTTP/WSGI & UI rendering."""

from __future__ import annotations

import ast
import gzip
import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.profile import (  # noqa: E402
    GB10_PEAK_BW_GBPS,
    GB10_PEAK_TFLOPS,
    GB10_UNIFIED_RAM_BYTES,
    PLUGIN_NAME,
    ModelTapeXProfPlugin,
    ModelTapeXProfPluginLoader,
    ProfileSession,
    create_standalone_server,
)
from modeltape.runtime.model import Model  # noqa: E402
from tests._dummy_models import DUMMY_DENSE_GQA, DUMMY_HYBRID_GDN_MOE, DUMMY_LOOPED_SHARED  # noqa: E402


class _FakeTBContext:
    def __init__(self, logdir: str | Path) -> None:
        self.logdir = str(logdir)


def _call_wsgi(app, path: str = "/", query: str = "") -> tuple[int, dict[str, str], bytes]:
    captured: dict[str, object] = {}

    def start_response(status: str, headers: list[tuple[str, str]], exc_info=None):
        captured["status"] = int(status.split(" ", 1)[0])
        captured["headers"] = {k.lower(): v for k, v in headers}

    environ = {
        "REQUEST_METHOD": "GET",
        "PATH_INFO": path,
        "QUERY_STRING": query,
        "SERVER_NAME": "127.0.0.1",
        "SERVER_PORT": "6007",
        "wsgi.version": (1, 0),
        "wsgi.url_scheme": "http",
        "wsgi.input": io.BytesIO(b""),
        "wsgi.errors": io.StringIO(),
        "wsgi.multithread": True,
        "wsgi.multiprocess": False,
        "wsgi.run_once": False,
    }
    body = b"".join(app(environ, start_response))
    return int(captured["status"]), dict(captured["headers"]), body  # type: ignore[arg-type]


class TestProfilerAndUI(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.llama = Model.from_source(DUMMY_DENSE_GQA, compile_only=True, L=4, T=1024, D=1024, H=8, H_kv=4, Dh=128, F=2816)
        cls.ouro = Model.from_source(DUMMY_LOOPED_SHARED, compile_only=True, P=1, C=2, K_CODA=1, R=3, T=1024, D=512, H=4, H_kv=2, Dh=128, F=1408)
        cls.qwen = Model.from_source(DUMMY_HYBRID_GDN_MOE, compile_only=True, L=4, T=512, D=512, H=4, H_kv=2, H_v=4, Dh=128, E=8, K_top=2, H_e=256, N_ENG=1024, D_ENG=64)

    def test_zero_forbidden_framework_imports(self) -> None:
        """Verify ZERO import torch / tensorflow / jax anywhere in modeltape/profile/."""
        forbidden = {"torch", "tensorflow", "jax"}
        prof_dir = ROOT / "modeltape" / "profile"
        py_files = list(prof_dir.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 3)
        for p in py_files:
            tree = ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, f"Forbidden import {alias.name!r} in {p}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, f"Forbidden import from {node.module!r} in {p}")

    def test_exact_kpi_math_and_goodput_breakdown(self) -> None:
        """Verify MFU, HFU, Goodput, 8-segment breakdown sum=100%, BW GB/s, and Unified RAM non-double-counting."""
        with tempfile.TemporaryDirectory() as tmp:
            # Test across active precisions: BF16 (250), MXFP8 (500), NVFP4 (1000), 2:4 Sparse (2000)
            for prec, expected_peak in [
                ("bf16", 250.0),
                ("mxfp8", 500.0),
                ("nvfp4", 1000.0),
                ("nvfp4_sparse", 2000.0),
            ]:
                with self.llama.profile(tmp, run_name=f"kpi_{prec}", active_precision=prec) as prof:
                    rec = prof.record_step(
                        step_idx=0,
                        tokens_real=980,
                        tokens_loss=970,
                        num_docs=3,
                        dataloader_wait_ms=1.5,
                        optimizer_ms=2.2,
                        optimizer_bytes=256 * 1024 * 1024,
                        loss=2.41,
                    )
                payload = json.loads(prof.output_path.read_text(encoding="utf-8"))
                kpis = rec["kpis"]
                self.assertEqual(kpis["peak_tflops"], expected_peak)

                # Exact MFU & HFU equations
                wall_s = rec["wall_ms"] / 1e3
                exp_model_tf = (rec["useful_flops"] / 1e12) / wall_s
                exp_hw_tf = (rec["hw_flops"] / 1e12) / wall_s
                self.assertAlmostEqual(kpis["achieved_model_tflops"], exp_model_tf, places=1)
                self.assertAlmostEqual(kpis["achieved_hw_tflops"], exp_hw_tf, places=1)
                self.assertAlmostEqual(kpis["mfu_pct"], 100.0 * exp_model_tf / expected_peak, places=1)
                self.assertAlmostEqual(kpis["hfu_pct"], 100.0 * exp_hw_tf / expected_peak, places=1)
                # Llama3 has @recompute -> HFU must strictly exceed MFU!
                self.assertGreater(kpis["hfu_pct"], kpis["mfu_pct"])

                # Exact 8-segment Goodput breakdown must sum to 100.0%
                bd = rec["breakdown"]
                self.assertEqual(len(bd), 8)
                bd_keys = [s["key"] for s in bd]
                self.assertEqual(
                    bd_keys,
                    [
                        "useful_compute",
                        "recompute",
                        "packing_slack",
                        "dataloader_stall",
                        "comm_sync",
                        "nvme_io",
                        "optimizer_step",
                        "launch_overhead",
                    ],
                )
                self.assertAlmostEqual(sum(s["pct"] for s in bd), 100.0, delta=0.15)
                self.assertAlmostEqual(kpis["goodput_pct"], bd[0]["pct"], delta=0.05)

                # Exact Memory BW % of 273 GB/s
                exp_gbps = (rec["total_bytes"] / 1e9) / (rec["gpu_active_ms"] / 1e3)
                self.assertAlmostEqual(kpis["achieved_bw_gbps"], exp_gbps, places=1)
                self.assertAlmostEqual(kpis["bw_util_pct"], 100.0 * exp_gbps / GB10_PEAK_BW_GBPS, places=1)

                # Exact Unified RAM conservation (no double-counting param_grads inside arena!)
                mem = payload["memory"]
                self.assertEqual(mem["unified_ram_bytes"], GB10_UNIFIED_RAM_BYTES)
                self.assertEqual(
                    mem["param_bytes"] + mem["param_grad_bytes"] + mem["activation_arena_bytes"] + mem["optimizer_bytes"] + mem["aux_scratch_bytes"],
                    mem["used_ram_bytes"],
                )
                self.assertEqual(mem["used_ram_bytes"] + mem["free_ram_bytes"], GB10_UNIFIED_RAM_BYTES)
                self.assertAlmostEqual(mem["reuse_ratio"], self.llama.mem_plan.reuse_ratio, places=2)

    def test_scopes_dag_and_memory_lifetimes_across_frontier_models(self) -> None:
        """Verify hierarchical .tape block scopes, looped core detection, edges, and MemoryPlan 2D rectangles."""
        with tempfile.TemporaryDirectory() as tmp:
            p_llama = self.llama.export_graph_profile(tmp, run_name="llama3_run", num_steps=3)
            p_ouro = self.ouro.export_graph_profile(tmp, run_name="ouro_run", num_steps=2)
            p_qwen = self.qwen.export_graph_profile(tmp, run_name="qwen4_run", num_steps=2)

            d_llama = json.loads(p_llama.read_text(encoding="utf-8"))
            d_ouro = json.loads(p_ouro.read_text(encoding="utf-8"))
            d_qwen = json.loads(p_qwen.read_text(encoding="utf-8"))

            # Llama3 scopes: layers.0/attn and layers.0/ffn
            llama_scopes = {s["id"] for s in d_llama["graph"]["scopes"]}
            self.assertIn("DummyDenseGQA/layers.0/attn", llama_scopes)
            self.assertIn("DummyDenseGQA/layers.0/ffn", llama_scopes)

            # OuroLooped: prelude, core (looped 3x), coda!
            ouro_scopes = {s["id"] for s in d_ouro["graph"]["scopes"]}
            self.assertEqual(d_ouro["graph"]["looped_blocks"].get("core"), 3)
            self.assertTrue(any("core (looped 3" in sid for sid in ouro_scopes), f"Missing looped core in {ouro_scopes}")
            self.assertTrue(any("prelude" in sid for sid in ouro_scopes))
            self.assertTrue(any("coda" in sid for sid in ouro_scopes))

            # Qwen4: engram, gdn, moe, mtp!
            qwen_scopes = {s["id"] for s in d_qwen["graph"]["scopes"]}
            self.assertTrue(any("/gdn" in sid for sid in qwen_scopes), f"Missing GDN scope in {qwen_scopes}")
            self.assertTrue(any("/moe" in sid for sid in qwen_scopes), f"Missing MoE scope in {qwen_scopes}")
            self.assertTrue(any("/engram" in sid for sid in qwen_scopes), f"Missing Engram scope in {qwen_scopes}")
            self.assertTrue(any("/mtp" in sid for sid in qwen_scopes), f"Missing MTP scope in {qwen_scopes}")

            # Every graph has directed edges with shape/dtype labels & MemoryPlan slots
            for d in (d_llama, d_ouro, d_qwen):
                self.assertGreater(len(d["graph"]["edges"]), 10)
                self.assertTrue(any("bf16[" in e["label"] for e in d["graph"]["edges"]))
                self.assertGreater(len(d["memory"]["slots"]), 10)
                for sl in d["memory"]["slots"]:
                    self.assertGreaterEqual(sl["offset"], 0)
                    self.assertGreater(sl["size_bytes"], 0)
                    self.assertLessEqual(sl["birth"], sl["death"])

    def test_dataloader_integration(self) -> None:
        """Verify model.profile(..., dataloader=...) captures packing utilization, ring depth & stall wait."""
        try:
            from modeltape.data import PackedDataLoader  # type: ignore

            docs = [list(range(10, 10 + 180 + (i * 53) % 420)) for i in range(40)]
            dl = PackedDataLoader(docs, seq_len=1024, max_docs=16, prefetch_batches=2, device="cpu")
            close_dl = dl.close
        except ImportError:
            # Zero-numpy fallback duck-typed PackedDataLoader matching exact modeltape.data protocol
            class _Batch:
                def __init__(self, real_toks: int) -> None:
                    self.num_tokens = real_toks
                    self.num_loss_tokens = real_toks - 3
                    self.num_docs = 4
                    self.max_docs = 16
                    self.seq_len = 1024

            class _Stats:
                capacity_out = 2048
                utilization = 0.965
                loss_density = 0.955

            class _Ring:
                slots = (0, 1, 2)

            class _Tok:
                is_rust = True

            class _FakeDL:
                stats = _Stats()
                _ring = _Ring()
                _tokenizer = _Tok()
                prefetch_batches = 2
                max_docs = 16
                is_pinned = True
                num_workers = 20
                _source_kind = "bin"
                fadvise_stats = {"calls": 4, "bytes_evicted": 64 * 1024 * 1024}

                def __iter__(self):
                    yield _Batch(992)
                    yield _Batch(984)

            dl = _FakeDL()
            close_dl = lambda: None

        try:
            with tempfile.TemporaryDirectory() as tmp:
                with self.llama.profile(tmp, steps=[0, 1], dataloader=dl, run_name="dl_test") as prof:
                    for step_i, _batch in enumerate(prof.iter_dataloader()):
                        prof.record_step(step_idx=step_i, optimizer_ms=1.2)
                        if step_i >= 1:
                            break
                data = json.loads(prof.output_path.read_text(encoding="utf-8"))
                ip = data["input_pipeline"]
                self.assertGreater(ip["packing_util_pct"], 85.0)
                self.assertEqual(ip["ring_depth"], 2)
                self.assertGreaterEqual(ip["ring_slots"], 3)
                self.assertEqual(len(data["steps"]), 2)
        finally:
            close_dl()

    def test_tb_plugin_wsgi_and_standalone_http(self) -> None:
        """Verify TensorBoard TBPlugin/TBLoader contract, WSGI routes, security, and live HTTP server."""
        with tempfile.TemporaryDirectory() as tmp:
            # Empty logdir -> plugin inactive
            empty_plugin = ModelTapeXProfPluginLoader().load(_FakeTBContext(tmp))
            self.assertEqual(empty_plugin.plugin_name, PLUGIN_NAME)
            self.assertFalse(empty_plugin.is_active())

            # Export runs -> plugin active!
            self.llama.export_graph_profile(tmp, run_name="llama3_exp", num_steps=3, dataloader_wait_ms=1.2, optimizer_ms=2.8)
            self.ouro.export_graph_profile(tmp, run_name="ouro_exp", num_steps=2, dataloader_wait_ms=0.8, optimizer_ms=1.9)

            plugin = ModelTapeXProfPluginLoader().load(_FakeTBContext(tmp))
            self.assertTrue(plugin.is_active())
            meta = plugin.frontend_metadata()
            es_path = meta.es_module_path if hasattr(meta, "es_module_path") else meta["es_module_path"]
            self.assertEqual(es_path, "/index.js")

            # Verify WSGI routes directly
            apps = plugin.get_plugin_apps()
            for static_route in (
                "/", "/index.html", "/index.js", "/app.js",
                "/styles/tokens.css", "/styles/layout.css", "/styles/charts.css", "/styles/tables.css", "/styles/graph.css",
                "/views/graph_viewer.js", "/views/graph/styles.js", "/views/graph/layout.js",
                "/views/graph/renderer.js", "/views/graph/inspector.js",
            ):
                self.assertIn(static_route, apps)
                code, hdrs, body = _call_wsgi(apps[static_route], static_route)
                self.assertEqual(code, 200, f"Route {static_route} returned {code}")
                self.assertGreater(len(body), 20)

            code, _, body = _call_wsgi(apps["/api/runs"], "/api/runs")
            self.assertEqual(code, 200)
            runs_json = json.loads(body.decode("utf-8"))
            run_ids = {r["id"] for r in runs_json["runs"]}
            self.assertEqual(run_ids, {"llama3_exp", "ouro_exp"})

            for ep in ("/api/overview", "/api/op_profile", "/api/roofline", "/api/trace", "/api/memory", "/api/graph", "/api/input_pipeline"):
                code, _, body = _call_wsgi(apps[ep], ep, "run=llama3_exp&step=all")
                self.assertEqual(code, 200, f"API {ep} failed")
                parsed = json.loads(body.decode("utf-8"))
                self.assertIsInstance(parsed, dict)
                self.assertGreater(len(parsed), 0)

            # Security: path traversal attempt must be blocked (404)
            server, _ = create_standalone_server(tmp, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                base = f"http://127.0.0.1:{port}"
                with urllib.request.urlopen(f"{base}/api/overview?run=ouro_exp&step=1", timeout=5) as r:
                    self.assertEqual(r.status, 200)
                    ov = json.loads(r.read().decode("utf-8"))
                    self.assertEqual(ov["selected_step"], 1)
                    self.assertEqual(ov["model"]["name"], "DummyLoopedShared")

                # Verify gzip compression works cleanly
                req = urllib.request.Request(f"{base}/api/graph?run=llama3_exp", headers={"Accept-Encoding": "gzip"})
                with urllib.request.urlopen(req, timeout=5) as r:
                    raw = r.read()
                    if r.headers.get("Content-Encoding") == "gzip":
                        raw = gzip.decompress(raw)
                    g = json.loads(raw.decode("utf-8"))
                    self.assertEqual(g["model_name"], "DummyDenseGQA")

                # Verify path traversal returns 404
                try:
                    urllib.request.urlopen(f"{base}/../collector.py", timeout=5)
                    self.fail("Path traversal should have raised HTTPError 404")
                except urllib.error.HTTPError as e:
                    self.assertEqual(e.code, 404)
            finally:
                server.shutdown()
                server.server_close()

    def test_headless_browser_ui_renders_all_tabs(self) -> None:
        """Render the live UI in headless Chrome/Edge (if installed) and assert zero errors across all 7 tabs."""
        browser = None
        for cand in (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            shutil.which("google-chrome"),
            shutil.which("chromium"),
            shutil.which("chromium-browser"),
        ):
            if cand and Path(cand).is_file():
                browser = str(cand)
                break
        if browser is None:
            self.skipTest("No headless Chromium/Chrome/Edge binary available in test environment")

        with tempfile.TemporaryDirectory() as tmp:
            self.llama.export_graph_profile(tmp, run_name="llama3_ui", num_steps=3, dataloader_wait_ms=1.1, optimizer_ms=2.4)
            server, _ = create_standalone_server(tmp, host="127.0.0.1", port=0)
            port = server.server_address[1]
            t = threading.Thread(target=server.serve_forever, daemon=True)
            t.start()
            try:
                for tool, expected_text in [
                    ("overview", "Performance Overview"),
                    ("op_profile", "Op Profile"),
                    ("roofline", "GB10 SM121A Roofline Model"),
                    ("trace", "Trace Viewer"),
                    ("memory", "Memory Viewer"),
                    ("graph", "Model Graph Explorer"),
                    ("input_pipeline", "Input Pipeline Analyzer"),
                ]:
                    url = f"http://127.0.0.1:{port}/?run=llama3_ui&tool={tool}"
                    proc = subprocess.run(
                        [
                            browser,
                            "--headless=new",
                            "--disable-gpu",
                            "--no-sandbox",
                            "--virtual-time-budget=2500",
                            "--dump-dom",
                            url,
                        ],
                        capture_output=True,
                        text=True,
                        timeout=25,
                    )
                    self.assertEqual(proc.returncode, 0, f"Browser failed on {tool}: {proc.stderr[:400]}")
                    self.assertIn(expected_text, proc.stdout, f"Tab {tool} did not render {expected_text!r}")
                    self.assertNotIn("Failed to load view", proc.stdout, f"Tab {tool} hit API load error")
                    self.assertNotIn("Unable to reach ModelTape XProf API", proc.stdout)
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
