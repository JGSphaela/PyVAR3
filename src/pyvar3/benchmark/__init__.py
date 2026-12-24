"""Reproducible EasyEXPERT parity & sweep-speed benchmark harness (#2, #8)."""

from pyvar3.benchmark.runner import (
    DEFAULT_BENCHMARK_PRESETS,
    DEFAULT_BENCHMARK_WORKLOADS,
    run_speed_benchmark,
)

__all__ = [
    "DEFAULT_BENCHMARK_PRESETS",
    "DEFAULT_BENCHMARK_WORKLOADS",
    "run_speed_benchmark",
]
