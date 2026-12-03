"""Estimate local resource budgets for pandas, encoded sklearn matrices and CPU workers."""
from pathlib import Path

import psutil

from .config import EngineError
from .preprocessing import DATE_PARTS


def snapshot(directory: Path) -> dict:
    directory.mkdir(parents=True, exist_ok=True)
    ram = psutil.virtual_memory()
    return {
        "logical_cores": psutil.cpu_count() or 1, "physical_cores": psutil.cpu_count(logical=False),
        "available_ram_bytes": ram.available, "total_ram_bytes": ram.total,
        "available_storage_bytes": psutil.disk_usage(str(directory)).free,
        "process_rss_bytes": psutil.Process().memory_info().rss,
    }


def enforce(frame, request, resources):
    columns = frame.drop(columns=request.preprocessing.drop_columns, errors="ignore")
    categorical = columns.select_dtypes(exclude="number").nunique()
    width = len(columns.columns) - len(categorical) + int(categorical.clip(upper=32).sum())
    width += len(DATE_PARTS) * len(request.preprocessing.date_columns)
    matrix_bytes = len(columns) * max(1, width) * 8
    budget = min(request.limits.max_memory_mb * 1024**2, resources["available_ram_bytes"] // 4)
    if int(frame.memory_usage(deep=True).sum()) + 3 * matrix_bytes > budget:
        raise EngineError("Estimated preprocessing memory exceeds the budget. Reduce rows or columns.")
    if resources["available_storage_bytes"] < 16 * 1024**2:
        raise EngineError("Less than 16 MiB of workspace storage is available.")
