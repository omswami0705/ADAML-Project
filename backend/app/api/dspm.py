"""Serve read-only DSPM inspection data from fixed managed ADAML workspace artifacts."""
import csv
import json
from itertools import islice
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Path as PathParam, Query, Request
from pydantic import BaseModel

from ..dspm.features import schema

router = APIRouter(prefix="/api/dspm")
PairId = Annotated[str, PathParam(pattern=r"^PAIR_[0-9a-f]{16}$")]
ProblemId = Annotated[str, PathParam(pattern=r"^PROB_[0-9]{3}$")]


class Page(BaseModel):
    offset: int
    limit: int
    records: list[dict[str, Any]]


def managed_file(request: Request, relative: str):
    root: Path = request.app.state.dspm_root
    path = root / relative
    if path.resolve() != path or not path.is_file():
        raise HTTPException(404, detail={"code": "artifact_unavailable", "message": "The DSPM artifact is unavailable. Run preparation first."})
    return path


def read(request, relative):
    return json.loads(managed_file(request, relative).read_text(encoding="utf-8"))


@router.get("/dataset/statistics", response_model=dict[str, Any])
def statistics(request: Request):
    return read(request, "processed/dataset_statistics.json")


@router.get("/dataset/quality", response_model=dict[str, Any])
def quality(request: Request):
    return read(request, "processed/dataset_quality_report.json")


@router.get("/dataset/preview", response_model=Page)
def preview(request: Request, offset: int = Query(0, ge=0), limit: int = Query(15, ge=1, le=100)):
    with managed_file(request, "processed/dspm_master_dataset.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(islice(csv.DictReader(stream), offset, offset + limit))
    return {"offset": offset, "limit": limit, "records": records}


@router.get("/features/schema", response_model=dict[str, Any])
def feature_schema():
    return schema()


@router.get("/pairs", response_model=Page)
def pairs(request: Request, offset: int = Query(0, ge=0), limit: int = Query(15, ge=1, le=100)):
    with managed_file(request, "raw/problem_dataset_pairs.jsonl").open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in islice(stream, offset, offset + limit)]
    return {"offset": offset, "limit": limit, "records": records}


@router.get("/pairs/{pair_id}", response_model=dict[str, Any])
def pair(pair_id: PairId, request: Request):
    return read(request, f"explanations/{pair_id}/feature_inputs.json")


@router.get("/pairs/{pair_id}/features", response_model=dict[str, Any])
def pair_features(pair_id: PairId, request: Request):
    return read(request, f"explanations/{pair_id}/feature_vector.json")


@router.get("/pairs/{pair_id}/explanation", response_model=dict[str, Any])
def explanation(pair_id: PairId, request: Request):
    return read(request, f"explanations/{pair_id}/feature_explanation.json")


@router.get("/visualizations", response_model=dict[str, Any])
def visualizations(request: Request):
    return read(request, "visualizations.json")


@router.get("/baseline/{problem_id}", response_model=dict[str, Any])
def baseline(problem_id: ProblemId, request: Request):
    rows = []
    with managed_file(request, "processed/pair_evidence.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["pair"]["problem_id"] == problem_id:
                rows.append({"dataset_id": row["pair"]["dataset_id"], **row["baseline"]})
    if not rows:
        raise HTTPException(404, detail={"code": "problem_unavailable", "message": "No prepared pairs for this problem."})
    rows.sort(key=lambda row: row["score"] if row["score"] is not None else -1, reverse=True)
    return {"problem_id": problem_id, "candidates": rows}


@router.get("/preparation/status", response_model=dict[str, Any])
def status(request: Request):
    return read(request, "preparation_status.json")
