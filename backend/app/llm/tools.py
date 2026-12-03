"""Expose fixed ADAML tools with validated arguments, one-use user approvals and trace records."""
import asyncio
import hashlib
import json
from dataclasses import dataclass
from time import time
from uuid import UUID, uuid4

from fastapi import HTTPException
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ValidationError

from ..api import datasets, dspm_models, ml
from ..dataset_engine.schemas import Download, SearchRequest, Selection, Synthetic
from ..dataset_engine.storage import DatasetError
from ..ml_engine.config import Request as MLRequest
from .schemas import Strict
from .service import LLMError, sanitize


class DatasetId(Strict):
    dataset_id: UUID


class RunId(Strict):
    run_id: UUID


class DatasetDownload(DatasetId, Download):
    pass


class DatasetSelection(DatasetId, Selection):
    pass


@dataclass(frozen=True)
class Tool:
    description: str
    schema: type[BaseModel]
    function: object
    permission: str = "local_read"
    confirmation: bool = False
    timeout: int = 15


TOOLS = {
    "search_datasets": Tool("Start configured provider search.", SearchRequest, datasets.search, "provider_metadata"),
    "dataset_metadata": Tool("Read managed dataset metadata.", DatasetId, datasets.metadata),
    "dataset_features": Tool("Read actual managed DSPM input features.", DatasetId, datasets.features),
    "validate_dataset": Tool("Validate workspace-relative CSV.", MLRequest, ml.validate_dataset),
    "profile_dataset": Tool("Profile workspace-relative CSV.", MLRequest, ml.profile_dataset),
    "recommend_models": Tool("Run deterministic CPU recommendations.", MLRequest, ml.recommend_models),
    "select_dataset": Tool("Select a dataset after terms review.", DatasetSelection, datasets.select, "workspace_write", True),
    "download_dataset": Tool("Start approved selected dataset acquisition.", DatasetDownload, datasets.download, "provider_download", True),
    "synthetic_dataset": Tool("Generate explicitly approved synthetic CSV.", Synthetic, datasets.synthetic, "workspace_write", True),
    "train_model": Tool("Start bounded CPU training.", MLRequest, ml.train, "local_training", True),
    "evaluate_model": Tool("Read genuine evaluation artifacts.", RunId, ml.results),
    "get_model_artifacts": Tool("Read run metadata and artifact names.", RunId, ml.results),
    "predict_suitability": Tool("Use managed DSPM inference.", dspm_models.PredictionInput, dspm_models.predict),
}


def definitions():
    return [{
        "name": name, "description": tool.description, "input_schema": tool.schema.model_json_schema(),
        "output_schema": {"type": "object"}, "permission": tool.permission, "requires_confirmation": tool.confirmation,
        "timeout_seconds": tool.timeout, "resource": "bounded local CPU or configured provider",
    } for name, tool in TOOLS.items()]


def signature(name, payload):
    return hashlib.sha256(json.dumps([name, payload.model_dump(mode="json")], sort_keys=True).encode()).hexdigest()


def decision(layer, identifier, response):
    state = layer.cache.get("approval", identifier)
    if not state or state["expires_at"] <= time() or state["status"] != "pending":
        raise LLMError("confirmation_unavailable", "Approval request is missing, expired or already decided.", 409)
    state.update(status=response.state, user_response=sanitize(response.response))
    layer.cache.put("approval", identifier, state)
    return {"confirmation_id": identifier, "status": state["status"]}


async def execute(layer, call, request):
    inv = layer.invocation()
    outcome = "failed"
    inv.event("tool.requested", name=call.name)
    inv.save("tool_requests", call.model_dump(mode="json"))
    try:
        tool = TOOLS.get(call.name)
        if not tool:
            raise LLMError("tool_unavailable", "This tool is not registered.", 404)
        try:
            payload = tool.schema.model_validate(call.arguments)
        except ValidationError:
            raise LLMError("invalid_arguments", "Arguments do not satisfy the registered tool schema.") from None
        expected = signature(call.name, payload)
        if tool.confirmation:
            if not call.confirmation_id:
                approval = uuid4()
                layer.cache.put("approval", approval, {"status": "pending", "signature": expected, "expires_at": time() + 600})
                outcome = "confirmation_pending"
                result = {"status": "confirmation_required", "confirmation_id": str(approval), "tool": call.name}
                inv.save("output", result)
                return layer.result(inv, result)
            state = layer.cache.get("approval", call.confirmation_id)
            if not state or state["expires_at"] <= time() or state["status"] != "approved" or state["signature"] != expected:
                raise LLMError("confirmation_required", "An approved, matching user decision is required.", 409)
            state["status"] = "used"
            layer.cache.put("approval", call.confirmation_id, state)
        inv.event("tool.execution.started", name=call.name, permission=tool.permission)
        if call.name in {"dataset_metadata", "dataset_features", "evaluate_model", "get_model_artifacts"}:
            args = (next(iter(payload.model_dump().values())), request)
        elif call.name in {"select_dataset", "download_dataset"}:
            args = (payload.dataset_id, (Selection if call.name == "select_dataset" else Download).model_validate(
                payload.model_dump(exclude={"dataset_id"})), request)
        else:
            args = (payload, request)
        async with asyncio.timeout(tool.timeout):
            if asyncio.iscoroutinefunction(tool.function):
                raw = await tool.function(*args)
            else:
                raw = await asyncio.to_thread(tool.function, *args)
        data = jsonable_encoder(raw)
        if not isinstance(data, dict):
            data = {"items": data}
        inv.save("tool_results", data)
        inv.event("tool.execution.completed", name=call.name)
        outcome = "success"
        return layer.result(inv, data)
    except TimeoutError:
        outcome = "timed_out"
        raise LLMError("tool_timeout", "The registered tool exceeded its wait budget.", 504, inv.invocation_id) from None
    except LLMError as error:
        error.invocation_id = inv.invocation_id
        inv.event("error", code=error.code)
        raise
    except (HTTPException, DatasetError) as error:
        raise LLMError("tool_failed", "The local tool rejected the operation.",
                       getattr(error, "status_code", getattr(error, "status", 422)), inv.invocation_id) from None
    finally:
        inv.save("inference_statistics", {"tool": call.name, "outcome": outcome})
        inv.event("request.completed", outcome=outcome)
