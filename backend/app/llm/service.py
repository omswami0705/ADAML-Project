"""Route bounded local Ollama calls, validate outputs, and persist sanitized ADAML traces."""
import asyncio
import ast
import json
import re
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, time
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
import psutil
from ollama import AsyncClient, ResponseError
from pydantic import ValidationError

from ..agents.base import AgentName
from ..dataset_engine.storage import Cache
from ..dspm.embeddings import Embeddings, cosine
from ..ml_engine.engine import write_json
from ..ml_engine.jobs import run_directory
from ..ml_engine.models import registry
from ..schemas.project import ProblemType
from ..tracing.writer import TraceEvent, TraceWriter
from .code_validation import validate_code
from .prompts import TEMPLATE, VERSION, render
from .schemas import Clarifications, Code, DSPMExplanation, Explanation, Question, Recommendations, Requirements, Task

REASONER = "qwen3:1.7b"
CODER = "qwen2.5-coder:3b"
EMBEDDER = "nomic-embed-text:latest"
MODELS = {REASONER: "structured reasoning", CODER: "local tabular ML code", EMBEDDER: "semantic embeddings"}
SCHEMAS = {
    Task.REQUIREMENTS: Requirements, Task.CLASSIFY: Requirements, Task.CLARIFY: Clarifications,
    Task.RECOMMEND: Recommendations, Task.EVALUATION: Explanation, Task.DSPM: DSPMExplanation,
    Task.CODE: Code, Task.DEBUG: Code,
}
SECRET = re.compile(r"(?i)(?:api[_ -]?key|password|secret|access[_ -]?token|authorization)\s*[:=]\s*(?:bearer\s+)?[\w'\x22./+=:-]+|\b(?:gh[pousr]_|sk-)[\w-]{15,}")
PRIVATE = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)


class LLMError(ValueError):
    """Carry a structured local service failure without raw provider secrets."""

    def __init__(self, code, message, status=422, invocation_id=None):
        super().__init__(message)
        self.code, self.status, self.invocation_id = code, status, invocation_id


def sanitize(value):
    if isinstance(value, str):
        return SECRET.sub("[redacted]", PRIVATE.sub("[redacted]", value))
    if isinstance(value, list):
        return [sanitize(item) for item in value]
    if isinstance(value, dict):
        return {key: "[redacted]" if re.search(r"(?i)password|authorization|credential|api[_-]?key|secret|access[_-]?token", key)
                or (key in {"preview", "dataset_rows", "raw_rows"} and isinstance(item, list))
                else sanitize(item) for key, item in value.items()}
    return value


def local_url(address):
    url = urlsplit(address)
    if (url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("Ollama host must be a local HTTP origin.")
    return address


def route(task):
    model = CODER if task in {Task.CODE, Task.DEBUG} else REASONER
    return {"task": task.value, "model": model, "reason": MODELS[model], "rule": "task_role_v1",
            "fallback": "deterministic clarification where applicable; no remote provider"}


METRICS = {
    ProblemType.BINARY: {"accuracy", "f1", "f1_score", "roc_auc", "precision", "recall", "balanced_accuracy", "f1_macro", "f1_weighted"},
    ProblemType.MULTICLASS: {"accuracy", "f1", "f1_score", "roc_auc", "precision", "recall", "balanced_accuracy", "f1_macro", "f1_weighted"},
    ProblemType.REGRESSION: {"mae", "mse", "rmse", "r2", "mape"},
    ProblemType.CLUSTERING: {"silhouette", "davies_bouldin", "calinski_harabasz"},
}
QUESTIONS = {
    "problem_type": Question(key="problem_type", question="Which tabular ML task should ADAML perform?", reason="The task determines model and metric choices.", options=[p.value for p in ProblemType]),
    "target": Question(key="target", question="Which CSV column should the model predict?", reason="Supervised training requires a target column."),
    "dataset": Question(key="dataset", question="Do you have a CSV, or should ADAML recommend datasets?", reason="This determines the dataset acquisition workflow.", options=["I have a CSV", "Recommend datasets"]),
    "metric": Question(key="metric", question="Which evaluation metric matters for this task?", reason="The requested metric must suit the problem type."),
}


def requirement_checks(model, context):
    issues, requested = [], []
    answers = context.get("answers", {})
    answers = answers if isinstance(answers, dict) else {}
    if model.problem_type == "unsupported":
        issues.append("ADAML supports local CSV classification, regression and clustering.")
    elif model.problem_type == "unknown":
        requested.append("problem_type")
    if model.problem_type in METRICS and model.problem_type != ProblemType.CLUSTERING and not model.target_description:
        requested.append("target")
    if model.problem_type == ProblemType.CLUSTERING and model.target_description:
        issues.append("Clustering has no supervised target.")
    if model.dataset_provided is None and not context.get("selected_dataset"):
        requested.append("dataset")
    if context.get("target_type") == "categorical" and model.problem_type == ProblemType.REGRESSION:
        issues.append("Regression requires a numeric target.")
    if model.problem_type in {ProblemType.BINARY, ProblemType.MULTICLASS} and context.get("target_type") == "continuous":
        issues.append("Classification requires discrete class labels.")
    valid_metrics = METRICS.get(model.problem_type, set())
    invalid = [metric for metric in model.preferred_metrics if metric.casefold() not in valid_metrics]
    if invalid:
        issues.append("Suggested metrics unavailable for this task: " + ", ".join(invalid))
        requested.append("metric")
    if context.get("data_format") not in (None, "csv"):
        issues.append("Local ML training requires CSV data.")
    questions = [QUESTIONS[key].model_dump() for key in requested if key not in answers]
    return {"ready": not issues and not questions, "issues": issues, "questions": questions}


@dataclass
class Invocation:
    workspace: Path
    run_id: object
    invocation_id: object

    def __post_init__(self):
        run_directory(self.workspace, self.run_id)
        self.writer = TraceWriter(self.workspace, self.run_id)
        self.directory = self.writer.directory / "llm" / str(self.invocation_id)
        if self.directory.resolve() != self.directory:
            raise LLMError("unsafe_workspace", "Unsafe LLM trace directory.")
        self.directory.mkdir(parents=True, exist_ok=False)
        self.started = monotonic()
        self.model = None

    def save(self, name, value):
        write_json(self.directory / f"{name}.json", sanitize(value))

    def event(self, operation, **detail):
        result = {"invocation_id": str(self.invocation_id), "model": self.model,
                  "message": operation.replace(".", " ").capitalize(), **detail}
        event = TraceEvent(agent=AgentName.REQUIREMENTS, operation=f"llm.{operation}", tool="local_llm",
            input_source="local_api", output_destination=f"runs/{self.run_id}/llm/{self.invocation_id}",
            duration_ms=(monotonic() - self.started) * 1000, tool_result=sanitize(result))
        self.writer.record(event)
        with (self.directory / "execution.log").open("a", encoding="utf-8") as stream:
            stream.write(event.model_dump_json() + "\n")


class LocalLLM:
    def __init__(self, workspace, host="http://127.0.0.1:11434", timeout=120, client=None, training_busy=lambda: False,
                 trace_days=30, context_tokens=4096, output_tokens=1024):
        self.workspace = workspace.resolve()
        self.host = local_url(host)
        self.timeout = timeout
        self.trace_days = trace_days
        self.context_tokens = context_tokens
        self.output_tokens = output_tokens
        self.client = client or AsyncClient(host=host, timeout=timeout, trust_env=False)
        self.gate = asyncio.Lock()
        self.training_busy = training_busy
        root = self.workspace / "llm"
        if root.resolve() != root:
            raise ValueError("Unsafe LLM workspace directory.")
        root.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(root / "state.sqlite3", 0)
        self.owned_tasks = {}

    async def inventory(self):
        try:
            async with asyncio.timeout(5):
                installed, loaded = await asyncio.gather(self.client.list(), self.client.ps())
        except (TimeoutError, httpx.HTTPError, ConnectionError, ResponseError):
            raise LLMError("ollama_unavailable", "Start local Ollama and retry.", 503) from None
        available = {item.model: item for item in installed.models}
        return {"available": True, "models": [
            {"model": name, "role": role, "installed": name in available,
             "size_bytes": getattr(available.get(name), "size", None),
             "tasks": [task.value for task in Task if route(task)["model"] == name] or ["embedding", "cosine_similarity"]}
            for name, role in MODELS.items()],
            "loaded": [{"model": item.model, "size_bytes": getattr(item, "size", None),
                        "vram_bytes": getattr(item, "size_vram", None)} for item in loaded.models]}

    def invocation(self, run_id=None):
        inv = Invocation(self.workspace, run_id or uuid4(), uuid4())
        self.cache.put("invocation", inv.invocation_id, {"invocation_id": str(inv.invocation_id), "run_id": str(inv.run_id),
                                                       "created_at": time()})
        return inv

    def expired(self, metadata):
        return bool(metadata.get("created_at") and time() - metadata["created_at"] > self.trace_days * 86400)

    def conversation(self, identifier):
        return self.cache.get("conversation", identifier) or {}

    def context(self, request):
        saved = self.conversation(request.conversation_id) if request.conversation_id else {}
        if saved and saved.get("project_id") != (str(request.project_id) if request.project_id else None):
            raise LLMError("context_scope", "Conversation belongs to a different project.", 409)
        context = {**saved.get("state", {}), **request.context}
        context.pop("preview", None)
        context.pop("rows", None)
        if len(json.dumps(context, ensure_ascii=False).encode()) > 4500:
            raise LLMError("context_budget", "Supply a smaller summary of project context.", 413)
        return sanitize(context)

    async def resources(self, inv):
        if self.training_busy():
            raise LLMError("training_active", "Wait for the local training job before starting inference.", 409)
        if psutil.virtual_memory().available < 768 * 1024**2:
            raise LLMError("low_memory", "Available memory is too low for local inference.", 503)
        data = await self.inventory()
        if not any(row["model"] == inv.model and row["installed"] for row in data["models"]):
            raise LLMError("model_missing", f"The approved model {inv.model} is not installed.", 503)
        if any(row["model"] != inv.model and row["model"] != EMBEDDER for row in data["loaded"]):
            raise LLMError("model_busy", "Another generative model is loaded in Ollama. Wait for it to unload.", 409)
        return data

    async def request(self, task, request, inv=None):
        inv = inv or self.invocation(request.run_id)
        decision = route(task)
        inv.model = decision["model"]
        outcome = "failed"
        attempts = []
        stats = {"available_memory_before": psutil.virtual_memory().available}
        inv.event("request.received", task=task.value)
        inv.save("model_selection", decision)
        inv.event("model.selected", reason=decision["reason"])
        try:
            context = self.context(request)
            if task == Task.RECOMMEND:
                problem = ProblemType(context.get("problem_type"))
                context["allowed_algorithms"] = list(registry(problem))
            if task == Task.CLARIFY:
                requirements = Requirements.model_validate(context.get("requirements"))
                questions = requirement_checks(requirements, context)["questions"]
                context["unresolved_questions"] = [question["key"] for question in questions]
                if not questions:
                    output = {"questions": []}
                    inv.save("output", output)
                    outcome = "success"
                    return self.result(inv, output)
            prompt_context = context
            if task in {Task.EVALUATION, Task.DSPM}:
                prompt_context = {"metric_names": list(context.get("metrics", {})),
                                  "evaluation_scope": context.get("validation"),
                                  "readiness": context.get("readiness"), "numeric_values": "shown separately"}
                if task == Task.DSPM:
                    contributions = context.get("contributions", {})
                    if isinstance(contributions, dict):
                        prompt_context.update(
                            positive_factors=[key for key, value in contributions.items()
                                              if isinstance(value, (int, float)) and value > 0],
                            negative_factors=[key for key, value in contributions.items()
                                              if isinstance(value, (int, float)) and value < 0],
                        )
            prompt = render(task, sanitize(request.prompt), prompt_context)
            if len(prompt.encode()) > 9000:
                raise LLMError("context_budget", "Combined input exceeds the local prompt budget.", 413)
            schema = SCHEMAS[task]
            options = {"num_ctx": self.context_tokens, "num_predict": min(self.output_tokens, 1024 if inv.model == CODER else 768),
                       "temperature": 0.25 if task in {Task.EVALUATION, Task.DSPM} else 0.1}
            if request.cpu:
                options["num_gpu"] = 0
            inv.save("input", {"prompt": request.prompt, "context": context, "project_id": str(request.project_id) if request.project_id else None})
            inv.save("prompt", {"version": VERSION, "template_name": TEMPLATE.name,
                                 "template": TEMPLATE.read_text(encoding="utf-8"), "rendered": prompt})
            inv.save("configuration", {"options": options, "schema": schema.model_json_schema(), "keep_alive": 0})
            async with asyncio.timeout(self.timeout):
                async with self.gate:
                    await self.resources(inv)
                    inv.event("model.loading")
                    for index in range(3):
                        inv.event("generation.started", attempt=index + 1)
                        suffix = "" if not attempts else "\nPrevious output was rejected. " + attempts[-1]["feedback"]
                        response = await self.chat(inv.model, prompt + suffix, options, schema.model_json_schema())
                        text = response.message.content or ""
                        info = response.model_dump() if hasattr(response, "model_dump") else {}
                        stats.update({key: info.get(key) for key in ("prompt_eval_count", "eval_count", "load_duration", "total_duration")})
                        inv.save("response", {"content": text, "done_reason": info.get("done_reason")})
                        inv.event("generation.completed", characters=len(text))
                        inv.event("output.validation.started")
                        try:
                            extracted = schema.model_validate_json(text)
                            output = self.validate(task, extracted, context)
                        except (ValidationError, ValueError) as error:
                            feedback = ("Return strict JSON with the requested fields and types." if isinstance(error, ValidationError) else str(error))
                            attempts.append({"attempt": index + 1, "valid": False, "feedback": feedback,
                                             "response": text})
                            inv.event("output.validation.completed", valid=False)
                            if index < 2:
                                inv.event("output.repair.started", attempt=index + 2)
                            continue
                        attempts.append({"attempt": index + 1, "valid": True})
                        inv.event("output.validation.completed", valid=True)
                        inv.save("parsed_output", extracted.model_dump(mode="json"))
                        inv.save("output", output)
                        if request.conversation_id:
                            state = {key: context[key] for key in ("requirements", "answers", "confirmed_requirements", "selected_dataset") if key in context}
                            if task in {Task.REQUIREMENTS, Task.CLASSIFY}:
                                state["requirements"] = extracted.model_dump(mode="json")
                            elif task == Task.CLARIFY:
                                state["pending_questions"] = output["questions"]
                            self.cache.put("conversation", request.conversation_id, {
                                "project_id": str(request.project_id) if request.project_id else None,
                                "state": sanitize(state),
                                "history": (self.conversation(request.conversation_id).get("history", []) + [
                                    {"prompt": sanitize(request.prompt), "output": sanitize(output)}])[-12:],
                            })
                        inv.event("model.released", policy="keep_alive_zero")
                        outcome = "repaired" if index else "success"
                        return self.result(inv, output)
            raise LLMError("invalid_output", "Ollama output did not pass validation after repair.")
        except TimeoutError:
            outcome = "timed_out"
            raise LLMError("timeout", "Local inference exceeded its time budget.", 504, inv.invocation_id) from None
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except LLMError as error:
            error.invocation_id = inv.invocation_id
            inv.event("error", code=error.code)
            raise
        except (ValueError, TypeError, ConnectionError, httpx.HTTPError, ResponseError):
            inv.event("error", code="generation_failed")
            raise LLMError("generation_failed", "Local generation failed or the request evidence was invalid.", 422, inv.invocation_id) from None
        finally:
            inv.save("validation_report", attempts)
            inv.save("inference_statistics", {**stats, "model": inv.model, "outcome": outcome,
                     "duration_seconds": monotonic() - inv.started, "rss_bytes": psutil.Process().memory_info().rss})
            inv.event("request.completed", outcome=outcome)

    async def chat(self, model, prompt, options, schema):
        for attempt in range(2):
            try:
                kwargs = {"think": False} if model == REASONER else {}
                return await self.client.chat(model, messages=[{"role": "user", "content": prompt}],
                                              options=options, format=schema, keep_alive=0, **kwargs)
            except (httpx.TransportError, ConnectionError):
                if attempt:
                    raise
                await asyncio.sleep(0.25)

    def validate(self, task, parsed, context):
        output = parsed.model_dump(mode="json")
        if task in {Task.REQUIREMENTS, Task.CLASSIFY}:
            result = requirement_checks(parsed, context)
            output["validation"] = result
        elif task == Task.CLARIFY:
            allowed = set(context["unresolved_questions"])
            if any(question.key not in allowed for question in parsed.questions):
                raise ValueError("Ask only about the unresolved question keys.")
            seen = set()
            questions = []
            for question in parsed.questions:
                if question.key not in seen:
                    seen.add(question.key)
                    questions.append(question.model_dump())
            output["questions"] = questions + [QUESTIONS[key].model_dump() for key in sorted(allowed - seen)]
        elif task == Task.RECOMMEND:
            if any(row.algorithm not in context["allowed_algorithms"] for row in parsed.recommendations):
                raise ValueError("Use exact IDs from allowed_algorithms.")
        elif task == Task.DSPM:
            contributions = context.get("contributions")
            if not isinstance(contributions, dict) or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                    for value in contributions.values()):
                raise ValueError("Provide actual named numeric SHAP contributions.")
            fragments = []
            for factors, label, sign in ((parsed.positive_factors, "raised", 1), (parsed.negative_factors, "lowered", -1)):
                if len(set(factors)) != len(factors) or any(sign * contributions.get(name, 0) <= 0 for name in factors):
                    raise ValueError("Select exact available factor IDs in their correct sign lists.")
                if factors:
                    names = ", ".join(name.replace("_", " ") for name in factors)
                    fragments.append(f"The recorded effects for {names} {label} the raw suitability prediction.")
            output["summary"] = " ".join(fragments) or "No individual factor was selected for the summary."
            output["limitations"] = ["These contributions describe the DSPM model's behavior. Suitability and ML model accuracy are different measures."]
            output["evidence"] = context
        elif task == Task.EVALUATION:
            if re.search(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?", parsed.summary + " ".join(parsed.limitations)):
                raise ValueError("Keep numbers out of the explanation prose; the evidence block displays them.")
            output["evidence"] = context
        elif task in {Task.CODE, Task.DEBUG}:
            if context.get("filename") and parsed.filename != context["filename"]:
                raise ValueError("Return the exact requested filename.")
            if parsed.language == "python":
                try:
                    tree = ast.parse(parsed.code)
                except (SyntaxError, ValueError):
                    tree = None
                if tree is not None and not ast.get_docstring(tree) and not parsed.code.lstrip().startswith("#"):
                    output["code"] = '"""Train or inspect a local ADAML tabular ML component.\nUses the imports declared below for model and data handling.\n"""\n' + parsed.code
                    output["header_added"] = True
            validation = validate_code(output["code"], parsed.filename, parsed.language)
            if validation["validation_status"] != "passed":
                raise ValueError("Return syntactically valid local code with a module docstring and allowed operations.")
            output["validation"] = validation
        return output

    @staticmethod
    def result(inv, output):
        return {"run_id": str(inv.run_id), "invocation_id": str(inv.invocation_id), "model": inv.model, "output": output}

    async def stream(self, request):
        inv = self.invocation(request.run_id)
        inv.model = REASONER
        outcome = "failed"
        stream = None
        chunks = []
        payload = lambda type, **extra: json.dumps({"type": type, "run_id": str(inv.run_id),
            "invocation_id": str(inv.invocation_id), **extra}) + "\n"
        inv.event("request.received", task="plain_language_stream")
        yield payload("started")
        try:
            bounded = ("Give a short beginner-friendly explanation about local tabular machine learning. "
                       "Do not use tools or disclose private reasoning. Question: " + sanitize(request.prompt))
            inv.save("input", {"prompt": bounded})
            async with asyncio.timeout(self.timeout):
                async with self.gate:
                    await self.resources(inv)
                    options = {"num_ctx": self.context_tokens, "num_predict": min(350, self.output_tokens), "temperature": 0.25}
                    if request.cpu:
                        options["num_gpu"] = 0
                    stream = await self.client.chat(REASONER, messages=[{"role": "user", "content": bounded}],
                                                    stream=True, think=False, options=options, keep_alive=0)
                    inv.event("generation.started")
                    pending = ""
                    async for part in stream:
                        pending += part.message.content or ""
                        if len(pending) < 120 or not pending.endswith((" ", "\n", ".", "!", "?")):
                            continue
                        visible = sanitize(pending)
                        chunks.append(visible)
                        pending = ""
                        inv.event("generation.progress", characters=sum(map(len, chunks)))
                        yield payload("delta", text=visible)
                    if pending:
                        visible = sanitize(pending)
                        chunks.append(visible)
                        yield payload("delta", text=visible)
            outcome = "success"
            inv.save("output", {"content": "".join(chunks)})
            yield payload("completed")
        except asyncio.CancelledError:
            outcome = "cancelled"
            raise
        except TimeoutError:
            outcome = "timed_out"
            yield payload("error", code="timeout")
        except (LLMError, httpx.HTTPError, ConnectionError, ResponseError) as error:
            yield payload("error", code=getattr(error, "code", "generation_failed"))
        finally:
            if stream is not None:
                await stream.aclose()
            inv.save("inference_statistics", {"model": inv.model, "outcome": outcome, "duration_seconds": monotonic() - inv.started})
            inv.event("request.completed", outcome=outcome)

    async def close(self):
        tasks = list(self.owned_tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def similarity(self, left, right):
        inv = self.invocation()
        inv.model = EMBEDDER
        started = monotonic()
        inv.event("request.received", task="semantic_similarity")
        texts = [f"search_query: {sanitize(left)}", f"search_document: {sanitize(right)}"]
        inv.save("input", {"texts": texts})
        outcome = "failed"
        try:
            async with self.gate:
                if self.training_busy():
                    raise LLMError("training_active", "Wait for the local training job before embedding.", 409)
                def calculate():
                    from ollama import Client
                    service = Embeddings(self.workspace / "llm", Client(host=self.host, timeout=30, trust_env=False), keep_alive=0)
                    return service.encode(texts)
                vectors = await asyncio.to_thread(calculate)
            if any(text not in vectors for text in texts):
                raise LLMError("embedding_unavailable", "The approved local embedding service did not return vectors.", 503, inv.invocation_id)
            data = {"cosine_similarity": cosine(*(vectors[text]["vector"] for text in texts)),
                    "dimensions": vectors[texts[0]]["dimensions"], "model": EMBEDDER}
            inv.save("output", data)
            outcome = "success"
            return self.result(inv, data)
        finally:
            inv.save("inference_statistics", {"model": inv.model, "outcome": outcome,
                     "duration_seconds": monotonic() - started, "rss_bytes": psutil.Process().memory_info().rss})
            inv.event("request.completed", outcome=outcome)
