"""Statically check ADAML-generated ML source without importing or running it."""
import ast
import importlib.util
import re
from pathlib import PureWindowsPath

SAFE_IMPORTS = {"numpy", "pandas", "sklearn", "xgboost", "typing", "math", "statistics", "dataclasses", "collections", "pathlib", "backend", "joblib", "json", "fastapi"}
BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "system", "popen", "Popen", "spawn", "run", "unlink",
                 "rmtree", "remove", "rmdir", "rename", "replace", "write_text", "write_bytes", "getattr",
                 "setattr", "globals", "locals", "open", "load", "read_pickle"}


def filename_valid(name, language):
    path = PureWindowsPath(name)
    suffix = ".py" if language == "python" else ".md"
    return bool(re.fullmatch(r"[A-Za-z0-9_-]+\.(py|md)", name)) and not path.is_reserved() and path.suffix == suffix


def validate_code(code, filename, language="python"):
    warnings, missing = [], set()
    if not filename_valid(filename, language):
        warnings.append("Filename must be a safe single file with the corresponding extension.")
    if re.search(r"(?i)(?:api[_-]?key|password|secret|token)\s*[:=]\s*['\"][^'\"]{6,}|BEGIN [A-Z ]*PRIVATE KEY", code):
        warnings.append("Potential hardcoded credential.")
    syntax = True
    if language == "python":
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError, RecursionError):
            syntax = False
        else:
            if not ast.get_docstring(tree) and not code.lstrip().startswith("#"):
                warnings.append("Add an introductory module docstring or comment.")
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    paths = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                    for path in paths:
                        root = path.split(".")[0]
                        if root not in SAFE_IMPORTS or path.startswith(("sklearn.datasets", "pandas.io", "backend.app.")) and path != "backend.app.ml_engine":
                            warnings.append(f"Unsupported import: {path}")
                        elif importlib.util.find_spec(root) is None:
                            missing.add(root)
                if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
                    warnings.append("Private attributes are unsupported in generated code.")
                if isinstance(node, ast.Call):
                    name = getattr(node.func, "attr", getattr(node.func, "id", ""))
                    if name in BLOCKED_CALLS:
                        warnings.append(f"Disallowed call: {name}")
                    if name.endswith(("Classifier", "Regressor")):
                        from ..ml_engine.models import CLASSIFIERS, REGRESSORS
                        available = {item.constructor.__name__ for item in (*CLASSIFIERS.values(), *REGRESSORS.values())}
                        if name not in available | {"XGBClassifier", "XGBRegressor"}:
                            warnings.append(f"Algorithm is outside the ADAML registry: {name}")
    warnings = list(dict.fromkeys(warnings))
    return {"syntax_valid": syntax, "imports_valid": not missing and not any(w.startswith("Unsupported import") for w in warnings),
            "security_warnings": warnings, "missing_dependencies": sorted(missing),
            "validation_status": "passed" if syntax and not missing and not warnings else "failed"}
