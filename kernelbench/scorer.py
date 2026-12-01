#!/usr/bin/env python3
"""
KernelBench Scorer -- Batch evaluation and fast_p metric computation.

Evaluates multiple KernelBench problems, computes the fast_p metric at various
speedup thresholds, and generates a leaderboard-style report.

fast_p = (# problems correct AND speedup >= p) / (total problems)

Usage:
    uv run kernelbench/scorer.py --level 1                               # Score starter baseline
    uv run kernelbench/scorer.py --level 1 --solutions-dir solutions/    # Score saved solutions
    uv run kernelbench/scorer.py --level 1 --solutions-dir solutions/ --scores-path out.json
    uv run kernelbench/scorer.py --level 1 --quick                       # Quick mode
    uv run kernelbench/scorer.py --level 1 --problems 1-10               # Score problems 1 through 10
    uv run kernelbench/scorer.py --report                                # Show aggregate results

Solution file lookup order for --solutions-dir:
    1. <dir>/level{L}/ and <dir>/level_{L}/:
       {id}.py, p{id}.py, p{id:03d}.py, P{id:03d}.py, P{id}.py, then {id}_*.py
    2. Level-prefixed files in <dir>/:
       level{L}_p{id}.py, level{L}_p{id:03d}.py, level{L}_P{id:03d}.py,
       level_{L}_p{id}.py, level_{L}_p{id:03d}.py,
       L{L}_P{id:03d}.py, L{L}_p{id}.py, l{L}_p{id}.py, l{L}_p{id:03d}.py
    3. Unscoped fallback: <dir>/{id}.py
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
WORKSPACE_DIR = PROJECT_DIR / "workspace"
KB_CACHE_DIR = WORKSPACE_DIR / "kb_cache"
KB_SCORES_PATH = WORKSPACE_DIR / "kb_scores.json"

# fast_p thresholds
FAST_P_THRESHOLDS = [1.0, 1.1, 1.25, 1.5, 2.0, 3.0, 5.0]


def load_scores(scores_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load accumulated scores from disk."""
    path = Path(scores_path) if scores_path is not None else KB_SCORES_PATH
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    return {"problems": {}, "metadata": {}}


def save_scores(
    scores: Dict[str, Any],
    scores_path: Optional[str | Path] = None,
) -> None:
    """Save scores to disk."""
    path = Path(scores_path) if scores_path is not None else KB_SCORES_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2), encoding="utf-8")


def compute_fast_p(
    results: List[Dict[str, Any]],
    threshold: float,
) -> float:
    """
    Compute fast_p metric.

    fast_p = (# correct AND speedup >= threshold) / total
    """
    if not results:
        return 0.0
    passing = sum(
        1 for r in results
        if r.get("correctness") == "PASS" and r.get("speedup", 0) >= threshold
    )
    return passing / len(results)


def compute_all_fast_p(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute fast_p at all standard thresholds."""
    return {
        f"fast_{t}": compute_fast_p(results, t)
        for t in FAST_P_THRESHOLDS
    }


def parse_problem_range(range_str: str) -> List[int]:
    """Parse '1-10' or '1,3,5,7' into a list of problem IDs."""
    ids = []
    for part in range_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start_s, end_s = part.split("-", 1)
            start, end = int(start_s), int(end_s)
            if start > end:
                raise ValueError(f"Invalid problem range {part!r}: start > end")
            ids.extend(range(start, end + 1))
        else:
            ids.append(int(part))
    return ids


def find_solution_file(
    solutions_dir: Path,
    level: int,
    problem_id: int,
) -> Optional[Path]:
    """Locate a saved solution file for (level, problem_id) inside solutions_dir.

    Strictly searches level-scoped directories (`level{L}/`, `level_{L}/`) and
    level-prefixed filenames before falling back to unscoped `<dir>/{id}.py`,
    preventing cross-level collisions.
    """
    root = Path(solutions_dir)

    # 1. Level-scoped subdirectories: exact filenames first (symmetric across level{L}/ and level_{L}/)
    level_dirs = (root / f"level{level}", root / f"level_{level}")
    scoped_names = (
        f"{problem_id}.py",
        f"p{problem_id}.py",
        f"p{problem_id:03d}.py",
        f"P{problem_id:03d}.py",
        f"P{problem_id}.py",
    )
    for sub in level_dirs:
        if not sub.is_dir():
            continue
        for name in scoped_names:
            path = sub / name
            if path.is_file():
                return path

    # 2. Level-scoped subdirectories: KernelBench repo naming `<id>_<name>.py`
    for sub in level_dirs:
        if not sub.is_dir():
            continue
        matches = sorted(p for p in sub.glob(f"{problem_id}_*.py") if p.is_file())
        if matches:
            return matches[0]

    # 3. Level-prefixed files in solutions_dir root
    prefixed_candidates = [
        root / f"level{level}_p{problem_id}.py",
        root / f"level{level}_p{problem_id:03d}.py",
        root / f"level{level}_P{problem_id:03d}.py",
        root / f"level_{level}_p{problem_id}.py",
        root / f"level_{level}_p{problem_id:03d}.py",
        root / f"L{level}_P{problem_id:03d}.py",
        root / f"L{level}_p{problem_id}.py",
        root / f"l{level}_p{problem_id}.py",
        root / f"l{level}_p{problem_id:03d}.py",
    ]
    for path in prefixed_candidates:
        if path.is_file():
            return path

    # 4. Unscoped fallback in root
    unscoped = root / f"{problem_id}.py"
    if unscoped.is_file():
        return unscoped

    return None


_WARNING_LINE_RE = re.compile(r"\b[A-Za-z_]*Warning:")
_EXCEPTION_LINE_RE = re.compile(
    r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception|Exit)\b"
)


def _strip_warning_lines(text: str) -> List[str]:
    """Return non-empty lines excluding Python warning lines and indented source echoes."""
    kept: List[str] = []
    skip_indented = False
    for raw_line in text.splitlines():
        if not raw_line.strip():
            skip_indented = False
            continue
        if _WARNING_LINE_RE.search(raw_line):
            skip_indented = True
            continue
        if skip_indented and (raw_line.startswith(" ") or raw_line.startswith("\t")):
            continue
        skip_indented = False
        kept.append(raw_line.strip())
    return kept


def _extract_error_message(
    stdout: Optional[str],
    stderr: Optional[str],
    fallback: str,
) -> str:
    """Extract the most informative error line without letting stderr warnings mask stdout ERROR:."""
    out_lines = [ln.strip() for ln in (stdout or "").splitlines() if ln.strip()]
    err_lines = [ln.strip() for ln in (stderr or "").splitlines() if ln.strip()]

    # 1. Explicit ERROR:/FATAL:/perf_error: on stdout take priority over warnings on stderr.
    for ln in out_lines:
        if ln.startswith(("ERROR:", "FATAL:", "perf_error:")):
            return ln[:200]

    # 2. Explicit ERROR:/FATAL: or non-warning Python exception lines on stderr.
    err_exc_lines = [
        ln for ln in err_lines
        if not _WARNING_LINE_RE.search(ln)
        and (ln.startswith(("ERROR:", "FATAL:")) or _EXCEPTION_LINE_RE.match(ln))
    ]
    if err_exc_lines:
        return err_exc_lines[-1][:200]

    # 3. Non-warning lines on stderr (e.g. argparse CLI validation errors).
    non_warn_err = _strip_warning_lines(stderr or "")
    if non_warn_err:
        return non_warn_err[-1][:200]

    # 4. Informative failure lines on stdout.
    for ln in out_lines:
        if ln.startswith("Error:") or "not found" in ln.lower() or "failed" in ln.lower():
            return ln[:200]
    if out_lines:
        return out_lines[-1][:200]

    if err_lines:
        return err_lines[-1][:200]
    return fallback[:200]


def _discover_cached_ids(level: int) -> List[int]:
    """Discover problem IDs currently present in the local cache for a level."""
    level_dir = KB_CACHE_DIR / f"level{level}"
    available_ids: List[int] = []
    if level_dir.exists():
        for f in sorted(level_dir.glob("*.json")):
            try:
                meta = json.loads(f.read_text(encoding="utf-8"))
                available_ids.append(int(meta["problem_id"]))
            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                continue
        for f in sorted(level_dir.glob("*.py")):
            if f.stem.isdigit():
                available_ids.append(int(f.stem))
    return sorted(set(available_ids))


def run_single_problem(
    level: int,
    problem_id: int,
    quick: bool = False,
    backend: str = "cuda",
    solutions_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Evaluate a single KernelBench problem.

    When solutions_dir is provided, evaluates the matching saved solution file
    directly against the cached reference problem without overwriting kernel.py
    with starter code. When solutions_dir is None, sets up the starter problem
    via bridge.py setup for backward-compatible baseline scoring.

    Returns a result dict with correctness, speedup, etc.
    """
    import subprocess

    result: Dict[str, Any] = {
        "level": level,
        "problem_id": problem_id,
        "correctness": "FAIL",
        "speedup": 0.0,
        "kernel_time_ms": 0.0,
        "reference_time_ms": 0.0,
        "error": None,
    }

    bench_cmd = [
        sys.executable, str(SCRIPT_DIR / "bench_kb.py"),
        "--skip-stability", "--skip-determinism",
    ]

    if solutions_dir is not None:
        solution_path = find_solution_file(Path(solutions_dir), level, problem_id)
        if solution_path is None:
            result["error"] = (
                f"solution not found for L{level}_P{problem_id:03d} in {solutions_dir}"
            )
            return result
        result["solution_path"] = str(solution_path)

        ref_path = KB_CACHE_DIR / f"level{level}" / f"{problem_id}.py"
        if not ref_path.exists():
            fetch_cmd = [
                sys.executable, str(SCRIPT_DIR / "bridge.py"), "fetch",
                "--source", "hf",
                "--level", str(level),
                "--problem", str(problem_id),
            ]
            try:
                proc = subprocess.run(
                    fetch_cmd, capture_output=True, text=True, timeout=120,
                    cwd=str(PROJECT_DIR),
                )
                if proc.returncode != 0 or not ref_path.exists():
                    err_detail = _extract_error_message(
                        proc.stdout, proc.stderr, fallback="not in cache",
                    )
                    result["error"] = f"reference fetch failed: {err_detail}"
                    return result
            except subprocess.TimeoutExpired:
                result["error"] = "reference fetch timed out"
                return result
            except Exception as e:
                result["error"] = f"reference fetch error: {e}"
                return result

        bench_cmd.extend([
            "--reference", str(ref_path),
            "--kernel", str(solution_path),
            "--no-save",
        ])
    else:
        # Backward-compatible starter baseline setup
        setup_cmd = [
            sys.executable, str(SCRIPT_DIR / "bridge.py"), "setup",
            "--level", str(level),
            "--problem", str(problem_id),
            "--backend", backend,
            "--source", "hf",
        ]
        try:
            proc = subprocess.run(
                setup_cmd, capture_output=True, text=True, timeout=120,
                cwd=str(PROJECT_DIR),
            )
            if proc.returncode != 0:
                err_detail = _extract_error_message(
                    proc.stdout, proc.stderr, fallback=f"exited with {proc.returncode}",
                )
                result["error"] = f"setup failed: {err_detail}"
                return result
        except subprocess.TimeoutExpired:
            result["error"] = "setup timed out"
            return result
        except Exception as e:
            result["error"] = f"setup error: {e}"
            return result

    if quick:
        bench_cmd.append("--quick")

    try:
        proc = subprocess.run(
            bench_cmd, capture_output=True, text=True, timeout=300,
            cwd=str(PROJECT_DIR),
        )
        stdout_text = proc.stdout or ""
        stderr_text = proc.stderr or ""

        # Parse greppable output from bench_kb.py stdout
        for raw_line in stdout_text.splitlines():
            line = raw_line.strip()
            if line.startswith("correctness:"):
                result["correctness"] = line.split(":", 1)[1].strip()
            elif line.startswith("speedup:"):
                val = line.split(":", 1)[1].strip().replace("x", "")
                try:
                    result["speedup"] = float(val)
                except ValueError:
                    pass
            elif line.startswith("kernel_time_ms:"):
                try:
                    result["kernel_time_ms"] = float(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("reference_time_ms:"):
                try:
                    result["reference_time_ms"] = float(line.split(":", 1)[1].strip())
                except ValueError:
                    pass
            elif line.startswith("perf_error:"):
                err_msg = line.split(":", 1)[1].strip()
                if err_msg:
                    result["error"] = f"performance failed: {err_msg[:200]}"
            elif line.startswith("Error:") and not result["error"]:
                err_msg = line.split(":", 1)[1].strip()
                if err_msg:
                    result["error"] = f"performance failed: {err_msg[:200]}"

        if proc.returncode != 0 and not result["error"]:
            result["error"] = _extract_error_message(
                stdout_text,
                stderr_text,
                fallback=f"bench_kb exited with {proc.returncode}",
            )

    except subprocess.TimeoutExpired:
        result["error"] = "benchmark timed out"
    except Exception as e:
        result["error"] = f"benchmark error: {e}"

    return result


def run_level(
    level: int,
    problem_ids: Optional[List[int]] = None,
    quick: bool = False,
    backend: str = "cuda",
    solutions_dir: Optional[str | Path] = None,
    scores_path: Optional[str | Path] = None,
) -> List[Dict[str, Any]]:
    """Run all (or selected) problems in a level."""
    import subprocess

    available_ids = _discover_cached_ids(level)

    if problem_ids is not None:
        # Preserve every requested ID so uncached problems can be auto-fetched in
        # run_single_problem (including --solutions-dir mode) and failures remain
        # in the fast_p denominator rather than silently inflating fast_p.
        run_ids = list(dict.fromkeys(problem_ids))
        if not run_ids:
            print(f"No problem IDs requested for Level {level}.")
            return []
        missing_cache = [pid for pid in run_ids if pid not in available_ids]
        if missing_cache:
            print(
                f"Note: {len(missing_cache)} requested problem(s) not cached for Level {level}; "
                f"will attempt auto-fetch during evaluation."
            )
    else:
        fetch_err = None
        if not available_ids:
            fetch_cmd = [
                sys.executable, str(SCRIPT_DIR / "bridge.py"), "fetch",
                "--source", "hf",
                "--level", str(level),
            ]
            try:
                proc = subprocess.run(
                    fetch_cmd, capture_output=True, text=True, timeout=120,
                    cwd=str(PROJECT_DIR),
                )
                if proc.returncode == 0:
                    available_ids = _discover_cached_ids(level)
                else:
                    fetch_err = _extract_error_message(
                        proc.stdout, proc.stderr, fallback=f"exited with {proc.returncode}",
                    )
            except Exception as e:
                fetch_err = str(e)

        if not available_ids:
            print(f"No cached problems for Level {level}.")
            if fetch_err:
                print(f"  Auto-fetch failed: {fetch_err}")
            print(f"  Fetch first: uv run kernelbench/bridge.py fetch --source hf --level {level}")
            return []
        run_ids = available_ids

    print(f"=== KernelBench Scorer: Level {level} ({len(run_ids)} problems) ===")
    if solutions_dir is not None:
        print(f"    Solutions dir: {solutions_dir}")
    if scores_path is not None:
        print(f"    Scores path:   {scores_path}")
    print()

    results = []
    scores = load_scores(scores_path)

    for i, pid in enumerate(run_ids):
        print(f"[{i + 1}/{len(run_ids)}] Problem L{level}_P{pid:03d}...", end=" ", flush=True)
        t0 = time.time()

        result = run_single_problem(
            level, pid, quick=quick, backend=backend, solutions_dir=solutions_dir,
        )
        elapsed = time.time() - t0

        result["elapsed_s"] = elapsed
        results.append(result)

        # Save incrementally
        key = f"L{level}_P{pid:03d}"
        scores["problems"][key] = result
        save_scores(scores, scores_path)

        # Print one-line result
        status = result["correctness"]
        speedup = result["speedup"]
        if result.get("error"):
            print(f"ERROR ({result['error'][:60]})")
        else:
            print(f"{status} | speedup={speedup:.2f}x | {elapsed:.1f}s")

    return results


def print_report(
    results: Optional[List[Dict]] = None,
    scores_path: Optional[str | Path] = None,
) -> None:
    """Print a leaderboard-style report."""
    if results is None:
        scores = load_scores(scores_path)
        results = list(scores.get("problems", {}).values())

    if not results:
        print("No results found. Run scorer first.")
        return

    # Group by level
    by_level: Dict[int, List[Dict]] = {}
    for r in results:
        lvl = r.get("level", 0)
        by_level.setdefault(lvl, []).append(r)

    print("\n" + "=" * 70)
    print("KERNELBENCH RESULTS")
    print("=" * 70)

    for lvl in sorted(by_level):
        level_results = by_level[lvl]
        n_total = len(level_results)
        n_correct = sum(1 for r in level_results if r.get("correctness") == "PASS")
        n_errors = sum(1 for r in level_results if r.get("error"))

        fast_p = compute_all_fast_p(level_results)

        print(f"\nLevel {lvl}: {n_total} problems")
        print(f"  Correct:    {n_correct}/{n_total} ({100 * n_correct / n_total:.1f}%)")
        if n_errors:
            print(f"  Errors:     {n_errors}")

        print(f"  fast_p scores:")
        for key, val in fast_p.items():
            bar = "#" * int(val * 40) + "." * (40 - int(val * 40))
            print(f"    {key:>8}: {val:.3f} [{bar}]")

        # Top speedups
        correct_results = [r for r in level_results if r.get("correctness") == "PASS"]
        if correct_results:
            top = sorted(correct_results, key=lambda r: r.get("speedup", 0), reverse=True)[:5]
            print(f"  Top speedups:")
            for r in top:
                pid = r.get("problem_id", "?")
                print(f"    P{pid:03d}: {r.get('speedup', 0):.2f}x")

    # Aggregate across all levels
    all_results = [r for rs in by_level.values() for r in rs]
    if len(by_level) > 1:
        print(f"\nAggregate ({len(all_results)} problems):")
        agg_fast_p = compute_all_fast_p(all_results)
        for key, val in agg_fast_p.items():
            print(f"  {key:>8}: {val:.3f}")

    print("\n" + "=" * 70)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="KernelBench Scorer -- Batch evaluation and fast_p computation",
    )
    parser.add_argument("--level", type=int, default=None,
                        help="Level to evaluate (1-4)")
    parser.add_argument("--problems", type=str, default=None,
                        help="Problem range: '1-10' or '1,3,5' (default: all)")
    parser.add_argument("--quick", action="store_true",
                        help="Quick mode for each problem")
    parser.add_argument("--backend", choices=["cuda", "triton"], default="cuda",
                        help="Backend for starter kernels")
    parser.add_argument(
        "--solutions-dir", type=str, default=None,
        help=(
            "Directory containing saved optimized solutions to score instead of "
            "starter code (searches level{L}/ and level_{L}/ before level-prefixed "
            "and unscoped root files)."
        ),
    )
    parser.add_argument(
        "--scores-path", type=str, default=None,
        help=(
            "Custom path to read/write scores JSON (default: workspace/kb_scores.json). "
            "Useful with --solutions-dir to avoid polluting default scores."
        ),
    )
    parser.add_argument("--report", action="store_true",
                        help="Just print report from existing results")

    args = parser.parse_args(argv)

    if args.report:
        print_report(scores_path=args.scores_path)
        return

    if args.level is None:
        print("ERROR: --level required (1-4)")
        parser.print_help()
        sys.exit(1)

    if args.solutions_dir is not None:
        sol_path = Path(args.solutions_dir)
        if not sol_path.is_dir():
            print(f"ERROR: --solutions-dir does not exist or is not a directory: {sol_path}")
            sys.exit(1)

    problem_ids = None
    if args.problems:
        try:
            problem_ids = parse_problem_range(args.problems)
        except ValueError as e:
            parser.error(f"Invalid --problems value {args.problems!r}: {e}")

    results = run_level(
        args.level,
        problem_ids=problem_ids,
        quick=args.quick,
        backend=args.backend,
        solutions_dir=args.solutions_dir,
        scores_path=args.scores_path,
    )

    if results:
        print_report(results, scores_path=args.scores_path)


if __name__ == "__main__":
    main()
