"""Load bounded CSVs with pandas, validate task suitability and calculate compact EDA."""
import csv
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ..schemas.project import ProblemType
from .config import Detection, EngineError, Limits, Request, Validation

CLASSIFICATION = {ProblemType.BINARY, ProblemType.MULTICLASS}


def clean_json(value):
    """Convert scientific scalars and missing values to standard JSON."""
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [clean_json(item) for item in value]
    if isinstance(value, np.generic):
        return clean_json(value.item())
    if value is pd.NA or (isinstance(value, float) and not math.isfinite(value)):
        return None
    return value


def load_csv(path: Path, limits: Limits) -> tuple[pd.DataFrame, dict]:
    if path.suffix.lower() != ".csv" or not path.is_file():
        raise EngineError("Provide an existing .csv file.")
    size = path.stat().st_size
    if not size or size > limits.max_file_mb * 1024**2:
        raise EngineError("CSV is empty or exceeds the configured file size limit.")
    with path.open("rb") as stream:
        bom = stream.read(4)
    encodings = ["utf-16"] if bom.startswith((b"\xff\xfe", b"\xfe\xff")) else ["utf-8-sig", "cp1252"]
    for encoding in encodings:
        try:
            frame = _read_csv(path, encoding, limits)
            break
        except UnicodeDecodeError:
            continue
        except (csv.Error, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise EngineError(f"Malformed CSV: {error}") from error
    else:
        raise EngineError("CSV encoding is unsupported. Save it as UTF-8.")
    memory = int(frame.memory_usage(deep=True).sum())
    info = {
        "name": path.name, "file_bytes": size, "rows": len(frame),
        "columns": list(frame.columns), "column_count": len(frame.columns),
        "dtypes": {name: str(dtype) for name, dtype in frame.dtypes.items()},
        "memory_bytes": memory,
        "preview": clean_json(frame.head(5).map(
            lambda value: value[:200] if isinstance(value, str) else value
        ).to_dict("records")),
        "encoding": encoding,
    }
    return frame, info


def _read_csv(path: Path, encoding: str, limits: Limits) -> pd.DataFrame:
    with path.open(encoding=encoding, newline="") as stream:
        sample = stream.read(8192)
        if "\x00" in sample:
            raise EngineError("Unexpected NUL characters in CSV.")
        try:
            separator = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            header_line = sample.splitlines()[0] if sample.splitlines() else ""
            separator = max(",;\t|", key=header_line.count)
        stream.seek(0)
        reader = csv.reader(stream, delimiter=separator, strict=True)
        header = next(reader, [])
        if not header or not all(name.strip() for name in header) or len(set(header)) != len(header):
            raise EngineError("CSV needs unique, nonempty column names.")
        if len(header) > limits.max_columns:
            raise EngineError("CSV exceeds the column limit.")
        rows = 0
        for line, record in enumerate(reader, start=2):
            if not record:
                continue
            if len(record) != len(header):
                raise EngineError(f"CSV record {line} has an unexpected number of fields.")
            rows += 1
            if rows > limits.max_rows:
                raise EngineError("CSV exceeds the row limit.")
    chunks = []
    memory = 0
    for chunk in pd.read_csv(path, sep=separator, encoding=encoding, chunksize=2000, low_memory=False):
        memory += int(chunk.memory_usage(deep=True).sum())
        if memory > limits.max_memory_mb * 1024**2:
            raise EngineError("CSV exceeds the in-memory dataset limit.")
        chunks.append(chunk)
    if not chunks or not rows:
        raise EngineError("CSV has no data rows.")
    frame = pd.concat(chunks, ignore_index=True)
    # Mixed inferred types across chunks require consistent categorical strings.
    for name in frame.select_dtypes(include=["object"]).columns:
        frame[name] = frame[name].map(lambda value: str(value) if pd.notna(value) else np.nan)
    return frame


def detect(frame: pd.DataFrame, request: Request) -> Detection:
    if request.problem_type:
        return Detection(problem_type=request.problem_type, clarification_required=False, reason="User specified the task.")
    if request.target not in frame:
        return Detection(problem_type="unknown", clarification_required=True, reason="Specify a target or explicitly choose clustering.")
    target = frame[request.target].dropna()
    count = target.nunique()
    numeric = pd.api.types.is_numeric_dtype(target)
    if count == 2:
        inferred = ProblemType.BINARY
    elif 3 <= count <= 30 and (not numeric or pd.api.types.is_bool_dtype(target)) and target.value_counts().min() >= 2:
        inferred = ProblemType.MULTICLASS
    elif numeric and count > max(15, len(target) // 4) and (target % 1 != 0).any():
        inferred = ProblemType.REGRESSION
    else:
        return Detection(problem_type="unknown", clarification_required=True, reason="Confirm the meaning of the target values.")
    return Detection(problem_type=inferred, clarification_required=False, reason="Inferred from target type, cardinality and distribution.")


def validate(frame: pd.DataFrame, request: Request) -> Validation:
    detection = detect(frame, request)
    task = detection.problem_type
    errors = []
    warnings = []
    if detection.clarification_required:
        errors.append(detection.reason)
    if len(frame) < 12:
        errors.append("Provide at least 12 rows.")
    if frame.isna().all(axis=1).any():
        warnings.append("Empty rows are present.")
    if frame.isna().any().any():
        warnings.append("Missing values are present.")
    if frame.duplicated().any():
        warnings.append("Duplicate records are present.")
    numeric = frame.select_dtypes(include="number")
    categorical = frame.select_dtypes(exclude=["number", "object", "string", "bool", "category"])
    if len(categorical.columns):
        errors.append("Unsupported data types: " + ", ".join(categorical.columns))
    if np.isinf(numeric.to_numpy()).any():
        warnings.append("Infinite feature values are treated as missing.")
    for name, values in frame.items():
        if values.isna().all():
            warnings.append(f"Empty column: {name}")
        elif values.nunique() == 1:
            warnings.append(f"Constant column: {name}")
        if name != request.target and (name.casefold() == "id" or name.casefold().endswith("_id")):
            warnings.append(f"Potential identifier: {name}")
        if name != request.target and not pd.api.types.is_numeric_dtype(values) and values.nunique() > 64:
            warnings.append(f"High categorical cardinality: {name}")
    if task in CLASSIFICATION or task == ProblemType.REGRESSION:
        if request.target not in frame:
            errors.append("Supply a valid target column for supervised training.")
        else:
            target = frame[request.target]
            if target.isna().any():
                errors.append("Target contains missing values.")
            if pd.api.types.is_numeric_dtype(target) and not np.isfinite(target.dropna()).all():
                errors.append("Target contains infinite values.")
            if task in CLASSIFICATION:
                counts = target.value_counts()
                expected = len(counts) == 2 if task == ProblemType.BINARY else len(counts) >= 3
                if len(counts) > 100:
                    errors.append("Classification supports at most 100 classes.")
                if not expected or (not counts.empty and counts.min() < 4):
                    errors.append("Class count does not match the task or a class has fewer than four rows.")
                if not counts.empty and counts.max() > 4 * counts.min():
                    warnings.append("Target classes are imbalanced.")
            elif not pd.api.types.is_numeric_dtype(target) or target.nunique() < 2:
                errors.append("Regression requires a nonconstant numeric target.")
            for name in frame.columns.drop(request.target):
                if frame[name].equals(target) or (
                    name in numeric and request.target in numeric and
                    abs(numeric[name].replace(np.inf, np.nan).corr(target.where(np.isfinite(target)))) > 0.995
                ):
                    warnings.append(f"Potential target leakage: {name}")
    elif task == ProblemType.CLUSTERING and request.target is not None:
        errors.append("Clustering does not use a target column.")
    if not set(frame.columns).difference([request.target, *request.preprocessing.drop_columns]):
        errors.append("No input columns remain.")
    recommendations = []
    if warnings:
        recommendations.append("Review warnings and explicitly exclude identifiers or leakage columns when justified.")
    if errors:
        recommendations.append("Correct the listed dataset or request errors before training.")
    return Validation(valid=not errors, detection=detection, errors=errors, warnings=warnings, recommendations=recommendations)


def profile(frame: pd.DataFrame, info: dict, request: Request) -> dict:
    numerical = frame.select_dtypes(include="number").replace(np.inf, np.nan)
    categories = frame.select_dtypes(exclude="number")
    summaries = {}
    for name, series in numerical.items():
        values = series.dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        summaries[name] = {
            "min": values.min(), "max": values.max(), "mean": values.mean(),
            "median": values.median(), "std": values.std(),
            "outliers": int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum()),
            "histogram": np.histogram(values, bins=12) if len(values) and np.isfinite(values.max() - values.min()) else None,
        }
    target = frame[request.target] if request.target in frame else None
    correlation = numerical.iloc[:, :30].corr()
    return clean_json({
        **info, "duplicates": int(frame.duplicated().sum()), "numerical": summaries,
        "categorical": {name: values.value_counts().head(12).to_dict() for name, values in categories.items()},
        "missing": frame.isna().sum().to_dict(), "unique": frame.nunique().to_dict(),
        "correlation": correlation.to_dict(), "target_distribution": target.value_counts().head(30).to_dict() if target is not None else {},
    })
