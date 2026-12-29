"""
Lightweight, zero-dependency Prometheus text-format (0.0.4) metrics registry
for KrishiMitra AI.

Design goals:
- Zero extra production dependencies (stdlib only; OS RSS/CPU via /proc on Linux
  or ctypes GetProcessMemoryInfo on Windows).
- Strictly low-cardinality labels (never usernames, filenames, raw IDs, or secrets).
- Thread-safe with minimal CPU and memory overhead for Render Free (512 MB RAM).
"""

from __future__ import annotations

from collections import defaultdict
import os
import sys
import threading
import time
from typing import Iterable

HTTP_DURATION_BUCKETS: tuple[float, ...] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
)

INFERENCE_DURATION_BUCKETS: tuple[float, ...] = (
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
)

_ALLOWED_PLANT_OUTCOMES = {
    "identified",
    "low_confidence",
    "model_not_ready",
    "invalid_image",
    "error",
}

_ALLOWED_DISEASE_OUTCOMES = {
    "healthy",
    "diseased",
    "uncertain",
    "unsupported_crop",
    "plant_uncertain",
    "model_not_ready",
    "invalid_image",
    "error",
}

_ALLOWED_MODEL_MODES = {"lightweight_onnx", "legacy_backup"}
_ALLOWED_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "HEAD"}


def _escape_label_value(value: str) -> str:
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace('"', '\\"')
    )


def _format_labels(labels: dict[str, str]) -> str:
    if not labels:
        return ""
    parts = [f'{k}="{_escape_label_value(v)}"' for k, v in labels.items()]
    return "{" + ",".join(parts) + "}"


def _get_process_rss_bytes() -> int | None:
    """Return current process resident memory in bytes without extra dependencies."""
    # Linux (Render production)
    try:
        statm_path = "/proc/self/statm"
        if os.path.exists(statm_path):
            with open(statm_path, "r", encoding="utf-8") as fh:
                fields = fh.read().split()
            if len(fields) >= 2:
                pages = int(fields[1])
                page_size = os.sysconf("SC_PAGE_SIZE")
                return pages * page_size
    except Exception:
        pass

    # Windows (local development)
    if sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(_PMC),
                wintypes.DWORD,
            ]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            pmc = _PMC()
            pmc.cb = ctypes.sizeof(pmc)
            if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
                return int(pmc.WorkingSetSize)
        except Exception:
            pass

    return None


def _get_process_cpu_seconds() -> float | None:
    """Return total user+system CPU seconds consumed by this process."""
    try:
        t = os.times()
        return round(float(t.user + t.system), 6)
    except Exception:
        try:
            return round(float(time.process_time()), 6)
        except Exception:
            return None


class _HistogramStore:
    def __init__(self, buckets: Iterable[float]) -> None:
        self._buckets = tuple(buckets)
        self._counts: dict[tuple[str, ...], list[int]] = {}
        self._sums: dict[tuple[str, ...], float] = defaultdict(float)
        self._totals: dict[tuple[str, ...], int] = defaultdict(int)

    def observe(self, key: tuple[str, ...], value: float) -> None:
        if key not in self._counts:
            self._counts[key] = [0] * len(self._buckets)
        arr = self._counts[key]
        v = max(0.0, float(value))
        for i, upper in enumerate(self._buckets):
            if v <= upper:
                arr[i] += 1
        self._sums[key] += v
        self._totals[key] += 1

    def reset(self) -> None:
        self._counts.clear()
        self._sums.clear()
        self._totals.clear()

    def render(self, metric_name: str, help_text: str, label_names: tuple[str, ...]) -> list[str]:
        lines = [
            f"# HELP {metric_name} {help_text}",
            f"# TYPE {metric_name} histogram",
        ]
        for key in sorted(self._counts.keys()):
            base_labels = dict(zip(label_names, key))
            bucket_counts = self._counts[key]
            for upper, count in zip(self._buckets, bucket_counts):
                lbl = dict(base_labels)
                lbl["le"] = f"{upper:g}"
                lines.append(f"{metric_name}_bucket{_format_labels(lbl)} {count}")
            inf_lbl = dict(base_labels)
            inf_lbl["le"] = "+Inf"
            lines.append(f"{metric_name}_bucket{_format_labels(inf_lbl)} {self._totals[key]}")
            lines.append(f"{metric_name}_sum{_format_labels(base_labels)} {self._sums[key]:.6f}")
            lines.append(f"{metric_name}_count{_format_labels(base_labels)} {self._totals[key]}")
        return lines


class MetricsRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._started_at = time.time()
        self._in_flight = 0
        self._http_requests: dict[tuple[str, str, str], int] = defaultdict(int)
        self._http_duration = _HistogramStore(HTTP_DURATION_BUCKETS)
        self._plant_ids: dict[tuple[str, str], int] = defaultdict(int)
        self._plant_duration = _HistogramStore(INFERENCE_DURATION_BUCKETS)
        self._disease_detections: dict[tuple[str, str], int] = defaultdict(int)
        self._disease_duration = _HistogramStore(INFERENCE_DURATION_BUCKETS)
        self._diagnosis_outcomes: dict[str, int] = defaultdict(int)

    def reset(self) -> None:
        """Reset all in-memory counters (intended for unit tests)."""
        with self._lock:
            self._in_flight = 0
            self._http_requests.clear()
            self._http_duration.reset()
            self._plant_ids.clear()
            self._plant_duration.reset()
            self._disease_detections.clear()
            self._disease_duration.reset()
            self._diagnosis_outcomes.clear()

    def inc_in_flight(self) -> None:
        with self._lock:
            self._in_flight += 1

    def dec_in_flight(self) -> None:
        with self._lock:
            if self._in_flight > 0:
                self._in_flight -= 1

    def observe_http_request(self, method: str, route_template: str, status_code: int, duration_seconds: float) -> None:
        m = (method or "OTHER").upper()
        if m not in _ALLOWED_METHODS:
            m = "OTHER"
        # Ensure strictly low-cardinality route templates (never raw user IDs/paths/filenames).
        path = (route_template or "unmatched").strip() or "unmatched"
        if len(path) > 80 or not path.startswith("/"):
            path = "unmatched"
        status = str(int(status_code))
        with self._lock:
            self._http_requests[(m, path, status)] += 1
            self._http_duration.observe((m, path), duration_seconds)

    def record_plant_identification(self, outcome: str, model_mode: str, duration_seconds: float) -> None:
        o = outcome if outcome in _ALLOWED_PLANT_OUTCOMES else "error"
        mm = model_mode if model_mode in _ALLOWED_MODEL_MODES else "legacy_backup"
        with self._lock:
            self._plant_ids[(o, mm)] += 1
            self._plant_duration.observe((mm,), duration_seconds)

    def record_disease_detection(self, outcome: str, model_mode: str, duration_seconds: float) -> None:
        o = outcome if outcome in _ALLOWED_DISEASE_OUTCOMES else "error"
        mm = model_mode if model_mode in _ALLOWED_MODEL_MODES else "legacy_backup"
        if o == "healthy":
            cat = "healthy"
        elif o == "diseased":
            cat = "diseased"
        elif o in {"uncertain", "plant_uncertain"}:
            cat = "uncertain"
        elif o == "unsupported_crop":
            cat = "unsupported_crop"
        else:
            cat = "error"
        with self._lock:
            self._disease_detections[(o, mm)] += 1
            self._disease_duration.observe((mm,), duration_seconds)
            self._diagnosis_outcomes[cat] += 1

    def render_prometheus(self, low_memory_mode: bool) -> str:
        rss_bytes = _get_process_rss_bytes()
        cpu_seconds = _get_process_cpu_seconds()
        uptime_seconds = max(0.0, time.time() - self._started_at)

        with self._lock:
            http_req_snap = sorted(self._http_requests.items())
            in_flight_snap = self._in_flight
            plant_snap = sorted(self._plant_ids.items())
            disease_snap = sorted(self._disease_detections.items())
            outcome_snap = sorted(self._diagnosis_outcomes.items())
            http_dur_lines = self._http_duration.render(
                "krishimitra_http_request_duration_seconds",
                "HTTP request duration in seconds.",
                ("method", "path"),
            )
            plant_dur_lines = self._plant_duration.render(
                "krishimitra_plant_identification_duration_seconds",
                "Plant identification inference duration in seconds.",
                ("model_mode",),
            )
            disease_dur_lines = self._disease_duration.render(
                "krishimitra_disease_detection_duration_seconds",
                "Disease detection inference duration in seconds.",
                ("model_mode",),
            )

        lines: list[str] = [
            "# HELP krishimitra_app_info Static KrishiMitra AI backend build information.",
            "# TYPE krishimitra_app_info gauge",
            'krishimitra_app_info{version="1.0.0"} 1',
            "# HELP krishimitra_low_memory_mode Whether LOW_MEMORY_MODE is enabled (1=true, 0=false).",
            "# TYPE krishimitra_low_memory_mode gauge",
            f"krishimitra_low_memory_mode {1 if low_memory_mode else 0}",
            "# HELP krishimitra_process_uptime_seconds Seconds since the backend metrics registry started.",
            "# TYPE krishimitra_process_uptime_seconds gauge",
            f"krishimitra_process_uptime_seconds {uptime_seconds:.3f}",
        ]

        if rss_bytes is not None:
            lines.extend([
                "# HELP krishimitra_process_resident_memory_bytes Resident memory size (RSS) in bytes.",
                "# TYPE krishimitra_process_resident_memory_bytes gauge",
                f"krishimitra_process_resident_memory_bytes {rss_bytes}",
            ])

        if cpu_seconds is not None:
            lines.extend([
                "# HELP krishimitra_process_cpu_seconds_total Total user and system CPU time spent in seconds.",
                "# TYPE krishimitra_process_cpu_seconds_total counter",
                f"krishimitra_process_cpu_seconds_total {cpu_seconds:.6f}",
            ])

        lines.extend([
            "# HELP krishimitra_http_requests_in_flight Number of HTTP requests currently being processed.",
            "# TYPE krishimitra_http_requests_in_flight gauge",
            f"krishimitra_http_requests_in_flight {in_flight_snap}",
            "# HELP krishimitra_http_requests_total Total HTTP requests handled by method, route template, and status code.",
            "# TYPE krishimitra_http_requests_total counter",
        ])
        for (method, path, status), count in http_req_snap:
            lines.append(
                f"krishimitra_http_requests_total{_format_labels({'method': method, 'path': path, 'status': status})} {count}"
            )

        lines.extend(http_dur_lines)

        lines.extend([
            "# HELP krishimitra_plant_identifications_total Total plant identification requests by outcome and model mode.",
            "# TYPE krishimitra_plant_identifications_total counter",
        ])
        for (outcome, model_mode), count in plant_snap:
            lines.append(
                f"krishimitra_plant_identifications_total{_format_labels({'outcome': outcome, 'model_mode': model_mode})} {count}"
            )
        lines.extend(plant_dur_lines)

        lines.extend([
            "# HELP krishimitra_disease_detections_total Total disease detection requests by outcome and model mode.",
            "# TYPE krishimitra_disease_detections_total counter",
        ])
        for (outcome, model_mode), count in disease_snap:
            lines.append(
                f"krishimitra_disease_detections_total{_format_labels({'outcome': outcome, 'model_mode': model_mode})} {count}"
            )
        lines.extend(disease_dur_lines)

        lines.extend([
            "# HELP krishimitra_diagnosis_outcomes_total Total diagnosis outcomes grouped into high-level categories.",
            "# TYPE krishimitra_diagnosis_outcomes_total counter",
        ])
        for category, count in outcome_snap:
            lines.append(
                f"krishimitra_diagnosis_outcomes_total{_format_labels({'category': category})} {count}"
            )

        return "\n".join(lines) + "\n"


def get_model_mode_label(classifier: object) -> str:
    return "lightweight_onnx" if bool(getattr(classifier, "is_lightweight", False)) else "legacy_backup"


metrics_registry = MetricsRegistry()
