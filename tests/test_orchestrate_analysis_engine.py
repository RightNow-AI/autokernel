"""Offline regression tests for PR 3c (`orchestrate.py`, `analysis.py`, `engine/prefill_ttft.py`).

Run:
    python -m unittest tests/test_orchestrate_analysis_engine.py -v
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import orchestrate  # noqa: E402
from engine import prefill_ttft as pt  # noqa: E402
from engine.test_decode_step import identity as make_valid_identity  # noqa: E402
from engine.test_prefill_ttft import FakeServer, doc as make_ttft_doc  # noqa: E402

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import analysis  # noqa: E402
except ImportError:
    analysis = None


# =========================================================================
# 1. orchestrate.py tests
# =========================================================================

class OrchestrateTests(unittest.TestCase):
    def _patch_paths(self, tmpdir: str):
        ws = Path(tmpdir)
        return (
            patch.object(orchestrate, "WORKSPACE", ws),
            patch.object(orchestrate, "PLAN_PATH", ws / "optimization_plan.json"),
            patch.object(orchestrate, "STATE_PATH", ws / "orchestration_state.json"),
            patch.object(orchestrate, "RESULTS_DIR", ws / "results"),
            patch.object(orchestrate, "REPORT_PATH", ws / "aggregate_report.md"),
        )

    def test_per_kernel_timing_no_double_counting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                plan = {
                    "kernels_to_optimize": [
                        {"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul", "pct_total": 50.0},
                        {"rank": 2, "file": "workspace/kernel_softmax_2.py", "op_type": "softmax", "pct_total": 30.0},
                    ]
                }
                (Path(tmpdir) / "optimization_plan.json").write_text(json.dumps(plan), encoding="utf-8")

                t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
                t_k1_done = t0 + timedelta(minutes=30)
                t_k2_rec = t_k1_done + timedelta(minutes=20)

                with patch.object(orchestrate, "_now_dt", return_value=t0):
                    state = orchestrate._initialize_state_from_plan(plan)

                self.assertEqual(state["kernels"][0]["started_at"], "2026-01-01T12:00:00")
                self.assertIsNone(state["kernels"][1]["started_at"])

                with patch.object(orchestrate, "_now_dt", return_value=t_k1_done), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 10.0, "kept", "base")
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 25.0, "kept", "opt")
                    orchestrate.cmd_next(state)

                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 30)
                self.assertEqual(state["kernels"][0]["status"], orchestrate.STATUS_DONE)
                self.assertEqual(state["kernels"][0]["finished_at"], "2026-01-01T12:30:00")
                self.assertEqual(state["kernels"][1]["status"], orchestrate.STATUS_OPTIMIZING)
                self.assertEqual(state["kernels"][1]["started_at"], "2026-01-01T12:30:00")

                with patch.object(orchestrate, "_now_dt", return_value=t_k2_rec), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_softmax_2.py", 5.0, "kept", "base")
                    orchestrate.cmd_report(state)

                self.assertEqual(state["kernels"][1]["time_spent_minutes"], 20)
                report_md = (Path(tmpdir) / "aggregate_report.md").read_text(encoding="utf-8")
                self.assertIn("Total optimization time: 50 minutes", report_md)
                self.assertIn("kernel_matmul_1.py: 30 min (60%)", report_md)
                self.assertIn("kernel_softmax_2.py: 20 min (40%)", report_md)

    def test_cmd_next_refreshes_elapsed_time_before_timeout_check(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                plan = {
                    "kernels_to_optimize": [
                        {"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul", "pct_total": 60.0},
                        {"rank": 2, "file": "workspace/kernel_softmax_2.py", "op_type": "softmax", "pct_total": 40.0},
                    ]
                }
                t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
                with patch.object(orchestrate, "_now_dt", return_value=t0):
                    state = orchestrate._initialize_state_from_plan(plan)

                # No cmd_record for 125 minutes: time_spent_minutes is still 0 on disk,
                # but cmd_next must refresh elapsed time before evaluating timeout (120m).
                t_timeout = t0 + timedelta(minutes=125)
                buf = io.StringIO()
                with patch.object(orchestrate, "_now_dt", return_value=t_timeout), redirect_stdout(buf):
                    orchestrate.cmd_next(state)

                self.assertEqual(state["kernels"][0]["status"], orchestrate.STATUS_DONE)
                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 125)
                self.assertEqual(state["kernels"][1]["status"], orchestrate.STATUS_OPTIMIZING)
                self.assertIn("Time budget exhausted", buf.getvalue())

    def test_legacy_state_migration_no_reset_to_zero_and_no_double_counting(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                # Legacy state lacking per-kernel started_at: k1 finished at t0+30,
                # k2 was last recorded at t0+50 (cumulative from global started_at).
                legacy_state = {
                    "current_kernel_idx": 1,
                    "current_kernel_file": "workspace/kernel_softmax_2.py",
                    "started_at": "2026-01-01T12:00:00",
                    "kernels": [
                        {
                            "rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul",
                            "pct_total": 50.0, "status": "done", "baseline_tflops": 10.0,
                            "best_tflops": 20.0, "speedup": 2.0, "pct_peak": None,
                            "experiments_run": 3, "experiments_kept": 2, "consecutive_reverts": 0,
                            "time_spent_minutes": 30,
                        },
                        {
                            "rank": 2, "file": "workspace/kernel_softmax_2.py", "op_type": "softmax",
                            "pct_total": 30.0, "status": "optimizing", "baseline_tflops": 5.0,
                            "best_tflops": 6.0, "speedup": 1.2, "pct_peak": None,
                            "experiments_run": 2, "experiments_kept": 1, "consecutive_reverts": 0,
                            "time_spent_minutes": 50,
                        },
                        {
                            "rank": 3, "file": "workspace/kernel_layernorm_3.py", "op_type": "layernorm",
                            "pct_total": 20.0, "status": "pending", "baseline_tflops": None,
                            "best_tflops": None, "speedup": None, "pct_peak": None,
                            "experiments_run": 0, "experiments_kept": 0, "consecutive_reverts": 0,
                            "time_spent_minutes": 0,
                        },
                    ],
                }
                (Path(tmpdir) / "orchestration_state.json").write_text(
                    json.dumps(legacy_state), encoding="utf-8"
                )

                t_resume = datetime(2026, 1, 2, 9, 0, 0, tzinfo=timezone.utc)
                with patch.object(orchestrate, "_now_dt", return_value=t_resume):
                    state = orchestrate.load_state()

                # De-cumulated: k1=30, k2=20 (NOT reset to 0 and NOT 50!), total=50
                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 30)
                self.assertEqual(state["kernels"][1]["time_spent_minutes"], 20)
                self.assertEqual(state["kernels"][2]["time_spent_minutes"], 0)

                # Resume work on k2 for 15 more minutes -> k2 becomes 35, total=65 (never 30+50+15=95!)
                t_after_k2 = t_resume + timedelta(minutes=15)
                with patch.object(orchestrate, "_now_dt", return_value=t_after_k2), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_softmax_2.py", 12.0, "kept", "fast")
                    orchestrate.cmd_next(state)  # speedup 2.4x moves to k3

                self.assertEqual(state["kernels"][1]["time_spent_minutes"], 35)
                self.assertEqual(state["kernels"][2]["status"], orchestrate.STATUS_OPTIMIZING)

                # Work 10 minutes on k3 -> total = 30 + 35 + 10 = 75
                t_after_k3 = t_after_k2 + timedelta(minutes=10)
                with patch.object(orchestrate, "_now_dt", return_value=t_after_k3), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_layernorm_3.py", 8.0, "kept", "base")
                    orchestrate.cmd_report(state)

                report_md = (Path(tmpdir) / "aggregate_report.md").read_text(encoding="utf-8")
                self.assertIn("Total optimization time: 75 minutes", report_md)
                self.assertIn("kernel_matmul_1.py: 30 min", report_md)
                self.assertIn("kernel_softmax_2.py: 35 min", report_md)
                self.assertIn("kernel_layernorm_3.py: 10 min", report_md)

    def test_revisiting_done_kernel_does_not_freeze_or_include_idle_gap(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                plan = {
                    "kernels_to_optimize": [
                        {"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul", "pct_total": 50.0},
                        {"rank": 2, "file": "workspace/kernel_softmax_2.py", "op_type": "softmax", "pct_total": 50.0},
                    ]
                }
                t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
                with patch.object(orchestrate, "_now_dt", return_value=t0):
                    state = orchestrate._initialize_state_from_plan(plan)

                # k1 runs 30m and finishes
                t1 = t0 + timedelta(minutes=30)
                with patch.object(orchestrate, "_now_dt", return_value=t1), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 10.0, "kept", "base")
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 22.0, "kept", "opt")
                    orchestrate.cmd_next(state)
                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 30)

                # k2 runs 60m (t1 -> t2)
                t2 = t1 + timedelta(minutes=60)
                with patch.object(orchestrate, "_now_dt", return_value=t2), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_softmax_2.py", 5.0, "kept", "base")
                    # Revisit done k1 directly via cmd_record at t2
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 24.0, "kept", "revisit-start")

                # Revisit updates current_kernel_idx/file to k1, pauses k2 at 60m, preserves k1's 30m
                self.assertEqual(state["current_kernel_idx"], 0)
                self.assertEqual(state["current_kernel_file"], "workspace/kernel_matmul_1.py")
                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 30)
                self.assertIsNone(state["kernels"][0]["finished_at"])
                self.assertIsNone(state["kernels"][1]["active_started_at"])

                # 15m later (t2 + 15m), record again on k1 -> k1=45m, k2=60m; cmd_next finishes k1
                # and resumes paused k2 (never stranding k2 or double-counting clocks!)
                t3 = t2 + timedelta(minutes=15)
                with patch.object(orchestrate, "_now_dt", return_value=t3), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 26.0, "kept", "revisit-opt")
                    orchestrate.cmd_next(state)

                self.assertEqual(state["kernels"][0]["status"], orchestrate.STATUS_DONE)
                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 45)
                self.assertIsNone(state["kernels"][0]["active_started_at"])
                self.assertEqual(state["current_kernel_idx"], 1)
                self.assertEqual(state["current_kernel_file"], "workspace/kernel_softmax_2.py")
                self.assertEqual(state["kernels"][1]["status"], orchestrate.STATUS_OPTIMIZING)
                self.assertEqual(state["kernels"][1]["time_spent_minutes"], 60)

                # 10m later (t3 + 10m), record on resumed k2 -> k2=70m (60+10), total=45+70=115m
                t4 = t3 + timedelta(minutes=10)
                with patch.object(orchestrate, "_now_dt", return_value=t4), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_softmax_2.py", 8.0, "kept", "resumed-k2")
                    orchestrate.cmd_report(state)

                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 45)
                self.assertEqual(state["kernels"][1]["time_spent_minutes"], 70)
                active_clocks = [k for k in state["kernels"] if orchestrate._active_session_start(k) is not None]
                self.assertEqual(len(active_clocks), 1)
                report_md = (Path(tmpdir) / "aggregate_report.md").read_text(encoding="utf-8")
                self.assertIn("Total optimization time: 115 minutes", report_md)

    def test_cmd_next_wraps_around_to_resume_earlier_paused_kernel(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                plan = {
                    "kernels_to_optimize": [
                        {"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul", "pct_total": 40.0},
                        {"rank": 2, "file": "workspace/kernel_softmax_2.py", "op_type": "softmax", "pct_total": 30.0},
                        {"rank": 3, "file": "workspace/kernel_layernorm_3.py", "op_type": "layernorm", "pct_total": 30.0},
                    ]
                }
                t0 = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
                with patch.object(orchestrate, "_now_dt", return_value=t0):
                    state = orchestrate._initialize_state_from_plan(plan)

                # Work 20m on k1, then jump straight to k3 (index 2) and finish k3 in 10m
                t1 = t0 + timedelta(minutes=20)
                t2 = t1 + timedelta(minutes=10)
                with patch.object(orchestrate, "_now_dt", return_value=t1), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_matmul_1.py", 10.0, "kept", "k1-base")
                    orchestrate.cmd_record(state, "workspace/kernel_layernorm_3.py", 5.0, "kept", "k3-base")
                with patch.object(orchestrate, "_now_dt", return_value=t2), redirect_stdout(io.StringIO()):
                    orchestrate.cmd_record(state, "workspace/kernel_layernorm_3.py", 15.0, "kept", "k3-fast")
                    orchestrate.cmd_next(state)

                # Finishing k3 (idx=2) wraps around and resumes paused k1 (idx=0) instead of stranding it
                self.assertEqual(state["kernels"][2]["status"], orchestrate.STATUS_DONE)
                self.assertEqual(state["kernels"][2]["time_spent_minutes"], 10)
                self.assertEqual(state["current_kernel_idx"], 0)
                self.assertEqual(state["kernels"][0]["status"], orchestrate.STATUS_OPTIMIZING)
                self.assertEqual(state["kernels"][0]["time_spent_minutes"], 20)

    def test_record_cli_forwards_and_persists_telemetry_and_triggers_pct_peak(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                plan = {
                    "kernels_to_optimize": [
                        {"rank": 1, "file": "workspace/kernel_matmul_1.py", "op_type": "matmul", "pct_total": 60.0},
                    ]
                }
                (Path(tmpdir) / "optimization_plan.json").write_text(json.dumps(plan), encoding="utf-8")

                argv = [
                    "orchestrate.py", "record", "workspace/kernel_matmul_1.py",
                    "120.0", "kept", "tuned",
                    "--pct-peak", "91.5", "--latency-us", "42.5", "--peak-vram-mb", "512.0",
                ]
                with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
                    orchestrate.main()

                state = orchestrate.load_state()
                k0 = state["kernels"][0]
                self.assertEqual(k0["pct_peak"], 91.5)
                self.assertEqual(k0["latency_us"], 42.5)
                self.assertEqual(k0["peak_vram_mb"], 512.0)

                rows = orchestrate._load_result_rows("workspace/kernel_matmul_1.py")
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["pct_peak"], "91.5")
                self.assertEqual(rows[0]["latency_us"], "42.50")
                self.assertEqual(rows[0]["peak_vram_mb"], "512.0")

                should_move, reason = orchestrate._should_move_on(k0)
                self.assertTrue(should_move)
                self.assertIn("91.5%", reason)

    def test_cmd_plan_model_shape_subset_label_and_pct_total_none(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p1, p2, p3, p4, p5 = self._patch_paths(tmpdir)
            with p1, p2, p3, p4, p5:
                # Matches extract.py schema: model_shape + covered_gpu_time_pct, no total_gpu_time_ms
                plan = {
                    "kernels_to_optimize": [
                        {
                            "rank": 1,
                            "file": "workspace/kernel_matmul_1.py",
                            "op_type": "matmul",
                            "model_shape": {"M": 4096, "N": 4096, "K": 4096},
                            "gpu_time_ms": 12.5,
                            "pct_total": 60.0,
                        },
                        {
                            "rank": 2,
                            "file": "workspace/kernel_layernorm_2.py",
                            "op_type": "layernorm",
                            "shape": [1024, 4096],
                            "gpu_time_ms": 2.5,
                            "pct_total": 15.0,
                        },
                        {
                            "rank": 3,
                            "file": "workspace/kernel_softmax_3.py",
                            "op_type": "softmax",
                            "model_shape": None,
                            "gpu_time_ms": None,
                            "pct_total": None,
                        },
                    ],
                    "covered_gpu_time_pct": 75.0,
                }
                (Path(tmpdir) / "optimization_plan.json").write_text(json.dumps(plan), encoding="utf-8")
                state = orchestrate._initialize_state_from_plan(plan)
                # Also verify pct_total=None in state directly does not crash helpers or report
                state["kernels"][2]["pct_total"] = None

                buf = io.StringIO()
                with redirect_stdout(buf):
                    orchestrate.cmd_plan(state)
                out = buf.getvalue()
                self.assertIn("Targeted kernels GPU time: 15.0 ms (75.0% of profiled total)", out)
                self.assertNotIn("Total profiled GPU time:", out)
                self.assertIn("M=4096, N=4096, K=4096", out)
                self.assertIn("[1024, 4096]", out)
                self.assertEqual(out.count("If top-3 kernels achieve 2.0x"), 1)

                # Explicit total_gpu_time_ms keeps the full-profile label
                plan["total_gpu_time_ms"] = 20.0
                (Path(tmpdir) / "optimization_plan.json").write_text(json.dumps(plan), encoding="utf-8")
                buf2 = io.StringIO()
                with redirect_stdout(buf2):
                    orchestrate.cmd_plan(state)
                self.assertIn("Total profiled GPU time: 20.0 ms", buf2.getvalue())

                # cmd_report also guards pct_total=None
                with redirect_stdout(io.StringIO()):
                    orchestrate.cmd_report(state)


# =========================================================================
# 2. analysis.py tests
# =========================================================================

class AnalysisSourceContractTests(unittest.TestCase):
    def test_analysis_uses_official_pandas_without_homegrown_table(self):
        src = (PROJECT_ROOT / "analysis.py").read_text(encoding="utf-8")
        self.assertIn("import pandas as pd", src)
        self.assertNotIn("_SimpleTable", src)
        self.assertNotIn("_SimpleSeries", src)


class AnalysisPandasTests(unittest.TestCase):
    def setUp(self):
        if pd is None or analysis is None:
            self.skipTest("pandas/matplotlib not installed in this environment")

    def _write_tsv(self, path: Path, rows: list[dict]):
        cols = analysis.EXPECTED_COLUMNS
        lines = ["\t".join(cols)]
        for r in rows:
            lines.append("\t".join(str(r.get(c, "")) for c in cols))
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def test_classify_row_timeout_oom_and_explicit_kept_under_1x(self):
        self.assertEqual(
            analysis.classify_row({"correctness": "TIMEOUT", "tag": "kept", "speedup_vs_pytorch": 2.0}),
            "failed",
        )
        self.assertEqual(
            analysis.classify_row({"correctness": "OOM", "tag": "exp-1", "speedup_vs_pytorch": 1.5}),
            "failed",
        )
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "timeout", "speedup_vs_pytorch": 1.5}),
            "failed",
        )
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "oom", "speedup_vs_pytorch": 1.5}),
            "failed",
        )
        # Explicit kept/baseline with speedup_vs_pytorch < 1.0 must stay 'kept'
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "kept", "speedup_vs_pytorch": 0.6}),
            "kept",
        )
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "baseline", "speedup_vs_pytorch": 0.4}),
            "kept",
        )
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "revert", "speedup_vs_pytorch": 1.8}),
            "reverted",
        )
        # Untagged fallback uses speedup_vs_pytorch
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "exp-3", "speedup_vs_pytorch": 0.8}),
            "reverted",
        )
        self.assertEqual(
            analysis.classify_row({"correctness": "PASS", "tag": "exp-4", "speedup_vs_pytorch": 1.2}),
            "kept",
        )

    def test_load_results_realpath_dedup_and_workspace_merging(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            root_tsv = root / "results.tsv"
            ws_dir = root / "workspace" / "results"
            ws_dir.mkdir(parents=True)
            ws_tsv = ws_dir / "kernel_matmul_1_results.tsv"
            custom_tsv = root / "custom.tsv"

            self._write_tsv(root_tsv, [
                {"experiment": 1, "tag": "baseline", "kernel_type": "matmul",
                 "throughput_tflops": 10.0, "correctness": "PASS", "speedup_vs_pytorch": 0.8},
            ])
            self._write_tsv(ws_tsv, [
                {"experiment": 2, "tag": "kept", "kernel_type": "matmul",
                 "throughput_tflops": 15.0, "correctness": "PASS", "speedup_vs_pytorch": 1.2},
            ])
            self._write_tsv(custom_tsv, [
                {"experiment": 1, "tag": "kept", "kernel_type": "softmax",
                 "throughput_tflops": 5.0, "correctness": "PASS", "speedup_vs_pytorch": 1.1},
            ])

            with patch.object(analysis, "RESULTS_PATH", str(root_tsv)), \
                 patch.object(analysis, "WORKSPACE_RESULTS_DIR", str(ws_dir)):
                # Default root TSV merges workspace TSVs cleanly
                merged = analysis.load_results(str(root_tsv))
                self.assertEqual(len(merged), 2)

                # Explicit workspace TSV with include_workspace=True must NOT duplicate itself
                deduped = analysis.load_results(str(ws_tsv), include_workspace=True)
                self.assertEqual(len(deduped), 1)

                # Custom TSV does not pull unrelated workspace TSVs by default
                custom = analysis.load_results(str(custom_tsv))
                self.assertEqual(len(custom), 1)
                self.assertEqual(custom.iloc[0]["kernel_type"], "softmax")

    def test_frontier_baseline_and_best_tp_exclude_failed_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            tsv = root / "results.tsv"
            report_md = root / "report.md"
            progress_png = root / "progress.png"
            self._write_tsv(tsv, [
                {"experiment": 1, "tag": "failed", "kernel_type": "matmul",
                 "throughput_tflops": 999.0, "correctness": "FAIL", "speedup_vs_pytorch": 50.0,
                 "description": "bogus fail"},
                {"experiment": 2, "tag": "baseline", "kernel_type": "matmul",
                 "throughput_tflops": 10.0, "correctness": "PASS", "speedup_vs_pytorch": 0.7,
                 "description": "baseline"},
                {"experiment": 3, "tag": "kept", "kernel_type": "matmul",
                 "throughput_tflops": 18.0, "correctness": "PASS", "speedup_vs_pytorch": 1.2,
                 "description": "tuned"},
                {"experiment": 4, "tag": "timeout", "kernel_type": "matmul",
                 "throughput_tflops": 500.0, "correctness": "TIMEOUT", "speedup_vs_pytorch": 25.0,
                 "description": "timed out"},
                {"experiment": 5, "tag": "revert", "kernel_type": "matmul",
                 "throughput_tflops": 14.0, "correctness": "PASS", "speedup_vs_pytorch": 0.9,
                 "description": "slower"},
            ])

            df = analysis.load_results(str(tsv), include_workspace=False)
            self.assertEqual(analysis._get_baseline_throughput(df, None), 10.0)
            fx, fy = analysis.compute_frontier(df)
            self.assertEqual(fx, [2.0, 3.0, 5.0])
            self.assertEqual(fy, [10.0, 18.0, 18.0])

            cats = analysis._classify_frame(df)
            self.assertEqual(analysis._get_best_throughput(df, cats), 18.0)

            buf = io.StringIO()
            with patch.object(analysis, "REPORT_MD", str(report_md)), \
                 patch.object(analysis, "PROGRESS_PNG", str(progress_png)), \
                 redirect_stdout(buf):
                analysis.print_terminal_summary(df, None)
                analysis.generate_report(df, None)
                analysis.make_progress_plot(df, None)

            summary_out = buf.getvalue()
            self.assertIn("Baseline throughput:    10.00 TFLOPS", summary_out)
            self.assertIn("Current best:          18.00 TFLOPS", summary_out)
            self.assertNotIn("999.00", summary_out)
            self.assertNotIn("500.00", summary_out)
            md_text = report_md.read_text(encoding="utf-8")
            self.assertIn("| Best throughput | 18.00 TFLOPS |", md_text)
            self.assertTrue(progress_png.exists())


# =========================================================================
# 3. engine/prefill_ttft.py tests
# =========================================================================

class PrefillTTFTTests(unittest.TestCase):
    def _call(self, *argv):
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            code = pt.main(list(argv))
        return code, out.getvalue()

    def test_token_id_range_validation(self):
        self.assertEqual(pt.parse_token_id_range("0,0"), (0, 0))
        self.assertEqual(pt.parse_token_id_range("100,200"), (100, 200))
        for bad in ("100", "100,200,300", "200,100", "-1,100", "a,b", "10,"):
            with self.assertRaises(ValueError, msg=f"expected failure for {bad!r}"):
                pt.parse_token_id_range(bad)
            code, out = self._call(
                "run", "--base-url", "http://x", "--model", "m", "--label", "a",
                "--isl", "64", f"--token-id-range={bad}", "--dry-run",
            )
            self.assertEqual(code, 2)
            self.assertIn("ERROR:", out)

    def test_path_conflict_validation_with_normcase(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            same = os.path.join(tmpdir, "run.json")
            ident = os.path.join(tmpdir, "id.json")
            with open(ident, "w", encoding="utf-8") as f:
                json.dump(make_valid_identity(), f)

            # --out == --log
            code, out = self._call(
                "run", "--base-url", "http://x", "--model", "m", "--label", "a",
                "--isl", "64", "--out", same, "--log", same, "--dry-run",
            )
            self.assertEqual(code, 2)
            self.assertIn("--out and --log", out)

            # --identity == --out
            code, out = self._call(
                "run", "--base-url", "http://x", "--model", "m", "--label", "a",
                "--isl", "64", "--identity", ident, "--out", ident, "--dry-run",
            )
            self.assertEqual(code, 2)
            self.assertIn("--identity", out)

            # Case-insensitive conflict via os.path.normcase (Windows semantics verified cross-platform)
            upper_out = os.path.join(tmpdir, "RUN.JSON")
            with patch.object(os.path, "normcase", side_effect=lambda p: p.lower()):
                code, out = self._call(
                    "run", "--base-url", "http://x", "--model", "m", "--label", "a",
                    "--isl", "64", "--out", upper_out, "--log", same, "--dry-run",
                )
            self.assertEqual(code, 2)
            self.assertIn("--out and --log", out)

    def test_api_key_env_dry_run_allowed_and_live_run_validated_safely(self):
        env_name = "AUTOKERNEL_TEST_MISSING_API_KEY_XYZ"
        os.environ.pop(env_name, None)

        # --dry-run must NOT require the API key env var to be exported (matches decode_step.py)
        code, out = self._call(
            "run", "--base-url", "http://x", "--model", "m", "--label", "a",
            "--isl", "64", "--api-key-env", env_name, "--dry-run",
        )
        self.assertEqual(code, 0)
        self.assertTrue(json.loads(out)["dry_run"])

        # Live run (without --dry-run) must return exit 2 cleanly instead of KeyError
        code, out = self._call(
            "run", "--base-url", "http://x", "--model", "m", "--label", "a",
            "--isl", "64", "--api-key-env", env_name,
        )
        self.assertEqual(code, 2)
        self.assertIn(env_name, out)

        # Empty/whitespace env var is also rejected cleanly
        with patch.dict(os.environ, {env_name: "   "}):
            code, out = self._call(
                "run", "--base-url", "http://x", "--model", "m", "--label", "a",
                "--isl", "64", "--api-key-env", env_name,
            )
            self.assertEqual(code, 2)
            self.assertIn(env_name, out)

        # Valid env var populates Authorization header in measure()
        seen_headers = []
        server = FakeServer()
        real_stream = server.stream

        def capture_stream(method, url, json=None, headers=None):
            seen_headers.append(headers)
            return real_stream(method, url, json=json, headers=headers)

        server.stream = capture_stream
        args = SimpleNamespace(
            base_url="http://127.0.0.1:8000", model="m", isls=[64], mode="cold",
            suffix_tokens=0, runs=1, warmup=0, seed=0, token_id_range="10,20",
            api_key_env=env_name,
        )
        with patch.dict(os.environ, {env_name: "secret-tok"}), \
             patch.object(pt.time, "perf_counter", server.clock), \
             redirect_stdout(io.StringIO()):
            asyncio.run(pt.measure(args, io.StringIO(), client=server))
        self.assertEqual(seen_headers, [{"Authorization": "Bearer secret-tok"}])

    def test_load_validates_prefill_tok_s_p50(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            base = make_ttft_doc("stock", 2.0, make_valid_identity())
            for bad_val in (None, 0, -5.0, "bad"):
                bad = json.loads(json.dumps(base))
                if bad_val is None:
                    del bad["results"]["64"]["summary"]["cold"]["prefill_tok_s_p50"]
                else:
                    bad["results"]["64"]["summary"]["cold"]["prefill_tok_s_p50"] = bad_val
                p = os.path.join(tmpdir, f"bad_{bad_val}.json")
                with open(p, "w", encoding="utf-8") as f:
                    json.dump(bad, f)
                self.assertIsNone(pt.load(p), f"load() should reject prefill_tok_s_p50={bad_val!r}")

    def test_single_file_table_runs_check_single_identity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_id = make_ttft_doc("stock", 2.0, None, warm=0.5)
            bad_id = make_ttft_doc("stock", 2.0, {"hardware": "bad"}, warm=0.5)
            good_id = make_ttft_doc("stock", 2.0, make_valid_identity(), warm=0.5)

            p_missing = os.path.join(tmpdir, "missing.json")
            p_bad = os.path.join(tmpdir, "bad.json")
            p_good = os.path.join(tmpdir, "good.json")
            for path, d in ((p_missing, missing_id), (p_bad, bad_id), (p_good, good_id)):
                with open(path, "w", encoding="utf-8") as f:
                    json.dump(d, f)

            # Missing identity refused without override
            code, out = self._call("table", p_missing)
            self.assertEqual(code, 4)
            self.assertIn("IDENTITY_MISSING: baseline", out)

            # Allowed with --allow-missing-identity and marked UNQUALIFIED
            code, out = self._call("table", p_missing, "--allow-missing-identity")
            self.assertEqual(code, 0)
            self.assertIn("UNQUALIFIED", out)

            # Invalid identity refused
            code, out = self._call("table", p_bad)
            self.assertEqual(code, 4)
            self.assertIn("IDENTITY_INVALID (baseline)", out)

            # Unknown --arm-delta refused on single-file table
            code, out = self._call("table", p_good, "--arm-delta", "nonexistent.key")
            self.assertEqual(code, 4)
            self.assertIn("ARM_DELTA_UNKNOWN: nonexistent.key", out)


if __name__ == "__main__":
    unittest.main()
