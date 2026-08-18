"""
analytics/latency.py
Latency measurement harness for the HHG RAG pipeline.

Collects per-run stage latencies, then reports P50 / P70 / P100
statistics across a batch of queries.

Usage:
    from analytics.latency import LatencyTracker

    tracker = LatencyTracker()

    for query in test_queries:
        result = run_text_pipeline(query)
        tracker.record(result.latency)

    print(tracker.report())
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single-run timing context
# ---------------------------------------------------------------------------

class StageTimer:
    """Context manager to time a single named stage."""

    def __init__(self, name: str, latency_dict: Dict[str, float]):
        self._name = name
        self._d = latency_dict
        self._t0: float = 0.0

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *_):
        self._d[self._name] = round((time.perf_counter() - self._t0) * 1000, 2)


# ---------------------------------------------------------------------------
# Aggregate tracker
# ---------------------------------------------------------------------------

@dataclass
class LatencyTracker:
    """Accumulates per-run latency dicts and computes percentile statistics."""

    records: List[Dict[str, float]] = field(default_factory=list)

    def record(self, latency: Dict[str, float]) -> None:
        """Add a single pipeline run's latency dict."""
        if latency:
            self.records.append(dict(latency))

    def n(self) -> int:
        return len(self.records)

    def _column(self, key: str) -> np.ndarray:
        """Return array of values for a given stage key, skipping missing."""
        return np.array([r[key] for r in self.records if key in r], dtype=float)

    def percentiles(self, key: str = "total_ms") -> Dict[str, float]:
        col = self._column(key)
        if col.size == 0:
            return {}
        return {
            "p50": round(float(np.percentile(col, 50)), 2),
            "p70": round(float(np.percentile(col, 70)), 2),
            "p90": round(float(np.percentile(col, 90)), 2),
            "p100": round(float(np.max(col)), 2),
            "mean": round(float(np.mean(col)), 2),
            "min": round(float(np.min(col)), 2),
            "n": int(col.size),
        }

    def all_stage_keys(self) -> List[str]:
        keys: set = set()
        for r in self.records:
            keys.update(r.keys())
        # Preferred display order
        ordered = ["stt_ms", "guardrails_ms", "retrieval_ms", "llm_ms", "groundedness_ms", "total_ms"]
        return [k for k in ordered if k in keys] + sorted(keys - set(ordered))

    def report(self, include_stages: bool = True) -> str:
        if not self.records:
            return "No data recorded."

        lines = [
            f"Latency Report — {self.n()} queries",
            "=" * 50,
        ]

        if include_stages:
            lines.append("Per-stage latencies (ms):")
            lines.append(f"  {'Stage':<22} {'P50':>8} {'P70':>8} {'P90':>8} {'P100':>8} {'Mean':>8}")
            lines.append("  " + "-" * 60)
            for key in self.all_stage_keys():
                stats = self.percentiles(key)
                if not stats:
                    continue
                label = key.replace("_ms", "").replace("_", " ").title()
                lines.append(
                    f"  {label:<22} {stats['p50']:>8.1f} {stats['p70']:>8.1f} "
                    f"{stats['p90']:>8.1f} {stats['p100']:>8.1f} {stats['mean']:>8.1f}"
                )

        lines.append("")
        total = self.percentiles("total_ms")
        if total:
            lines.append("Overall pipeline latency (excluding STT):")
            excl = self.percentiles_excluding_stt()
            if excl:
                lines.append(
                    f"  P50={excl['p50']:.1f}ms  P70={excl['p70']:.1f}ms  "
                    f"P90={excl['p90']:.1f}ms  P100={excl['p100']:.1f}ms"
                )
            lines.append("")
            lines.append("Full pipeline (with STT):")
            lines.append(
                f"  P50={total['p50']:.1f}ms  P70={total['p70']:.1f}ms  "
                f"P90={total['p90']:.1f}ms  P100={total['p100']:.1f}ms"
            )
            target = 200.0
            pct_under = sum(
                1 for r in self.records if r.get("total_ms", 9999) < target
            ) / self.n() * 100
            lines.append(f"\n  {pct_under:.1f}% of runs completed in under {target:.0f}ms")

        return "\n".join(lines)

    def percentiles_excluding_stt(self) -> Dict[str, float]:
        """Compute total_ms - stt_ms for each run."""
        values = []
        for r in self.records:
            total = r.get("total_ms", 0)
            stt = r.get("stt_ms", 0)
            values.append(total - stt)
        arr = np.array(values, dtype=float)
        if arr.size == 0:
            return {}
        return {
            "p50": round(float(np.percentile(arr, 50)), 2),
            "p70": round(float(np.percentile(arr, 70)), 2),
            "p90": round(float(np.percentile(arr, 90)), 2),
            "p100": round(float(np.max(arr)), 2),
            "mean": round(float(np.mean(arr)), 2),
            "n": int(arr.size),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "n": self.n(),
            "stages": {key: self.percentiles(key) for key in self.all_stage_keys()},
            "total_excl_stt": self.percentiles_excluding_stt(),
        }
