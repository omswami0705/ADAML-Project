"""Implement the eight ADAML stages by composing existing dataset, LLM and local ML services."""
import asyncio
import json
import re
from contextvars import ContextVar
from time import monotonic
from pathlib import Path
from uuid import UUID, uuid4, uuid5, NAMESPACE_URL

from ollama import Client
from jinja2 import Environment, StrictUndefined
from pydantic import BaseModel, Field, JsonValue

from ..api.ml import local_csv
from ..dataset_engine.schemas import Download, Requirements as DatasetRequirements, SearchRequest, Synthetic
from ..dataset_engine.storage import DatasetError
from ..dataset_engine.providers import ProviderError
from ..dspm.collection import record as catalog_record
from ..dspm.embeddings import Embeddings, cosine, embedding_text
from ..dspm.features import baseline, calculate
from ..dspm.model_data import DataError
from ..dspm.model_explain import explain
from ..dspm.model_registry import load_model
from ..dspm.schemas import Problem, utc
from ..dataset_engine.schemas import Metadata
from ..llm.schemas import Generate, Requirements, Task
from ..llm.service import LLMError, requirement_checks
from ..ml_engine.acceptance import from_prompt, requirement_policy
from ..ml_engine.config import EngineError, Limits, Preprocessing, Request
from ..ml_engine.engine import inspect, write_json
from ..ml_engine.jobs import run_directory
from ..ml_engine.models import registry
from ..ml_engine.resources import snapshot
from ..orchestrator.correction import active, diagnose_worker
from ..orchestrator.state import Interaction, Run
from ..schemas.project import ProblemType
from .base import AgentName
from ..tracing.writer import TraceEvent, TraceWriter

REGISTRY = {
    AgentName.REQUIREMENTS: ("Extract and confirm requirements", (), ("requirements",), ("Ollama", "requirement_checks"), 150),
    AgentName.RESOURCES: ("Measure local resources", (), ("resources",), ("psutil",), 8),
    AgentName.DATASET: ("Acquire or validate a confirmed CSV", ("requirements",), ("dataset",), ("DatasetEngine", "DSPM"), 180),
    AgentName.ENGINEERING: ("Profile the dataset and plan fold-local transformations", ("dataset",), ("profile", "preprocessing"), ("pandas", "ML inspect"), 30),
    AgentName.SELECTION: ("Recommend bounded CPU estimators", ("preprocessing",), ("models",), ("ML registry",), 30),
    AgentName.TRAINING: ("Run the existing CPU training worker", ("models",), ("training_id",), ("RunManager",), 330),
    AgentName.EVALUATION: ("Read the genuine held-out evaluation", (), ("evaluation",), ("ML reports",), 15),
    AgentName.DEVELOPMENT: ("Render and validate a local project preview", ("evaluation",), ("development",), ("Jinja2", "AST"), 15),
}
MIB = 1024**2


class AgentResult(BaseModel):
    updates: dict[str, JsonValue] = Field(default_factory=dict)
    interaction: Interaction | None = None
    issue: dict[str, JsonValue] | None = None


def pause(agent, kind, question, options=None, **updates):
    return AgentResult(updates=updates, interaction=Interaction(id=uuid4(), agent=agent, kind=kind, question=question, options=options or []))


def read(path):
    if not path.is_file() or path.resolve() != path:
        raise EngineError("Expected local result artifact is unavailable.")
    return json.loads(path.read_text(encoding="utf-8"))


class Agents:
    def __init__(self, app):
        self.app = app
        self.workspace = app.state.ml.workspace
        self.evaluation_policy = "correction"
        self.seed = 42
        self.execution = ContextVar("workflow_agent_execution", default=None)

    async def call(self, tool, function, *arguments, sync=False):
        current = self.execution.get()
        started = monotonic()

        def record(status, error=None):
            if current:
                run_id, agent, identifier = current
                TraceWriter(self.workspace, run_id).record(TraceEvent(
                    agent=agent, operation=f"workflow.tool.{status}", tool=tool, duration_ms=(monotonic()-started)*1000,
                    input_source="agent_inputs", output_destination=f"runs/{run_id}/{agent.value}",
                    tool_result={"execution_id": identifier, "tool_name": tool, "status": status, "argument_count": len(arguments)},
                    error=error))
        record("started")
        try:
            output = await asyncio.to_thread(function, *arguments) if sync else await function(*arguments)
        except (Exception, asyncio.CancelledError) as error:
            record("failed", type(error).__name__)
            raise
        record("completed")
        return output

    def folder(self, state, agent):
        base = run_directory(self.workspace, state.run_id)
        path = base / agent
        if path.resolve() != path:
            raise EngineError("Unsafe agent artifact folder.")
        path.mkdir(parents=True, exist_ok=True)
        return path

    async def requirements(self, state):
        config, answer = state.input, state.answer
        prior = state.data.get("draft_requirements")
        correction = active(state)
        if correction and correction["responsible_agent"] == AgentName.REQUIREMENTS:
            prior = correction["before"]["requirements"]
            if answer is None:
                return pause(AgentName.REQUIREMENTS, "requirements", "Confirm the corrected task and target.",
                             [{"problem_type": item.value} for item in ProblemType])
        if prior is None:
            prior = Requirements(project_title="Local tabular ML", problem_statement=config.prompt[:800],
                                 problem_type=config.problem_type or "unknown", target_description=config.target).model_dump(mode="json")
            if config.use_llm and config.problem_type is None:
                try:
                    response = await self.call("Qwen requirements", self.app.state.llm.request, Task.REQUIREMENTS, Generate(prompt=config.prompt,
                                        project_id=state.project_id, run_id=state.run_id))
                    prior = {key: value for key, value in response["output"].items() if key != "validation"}
                    prior["invocation_id"] = response["invocation_id"]
                except LLMError as error:
                    prior["llm_fallback"] = error.code
        task = answer.problem_type if answer and answer.problem_type else config.problem_type or prior["problem_type"]
        if task == "unsupported" or any(word in config.prompt.casefold() for word in ("reinforcement learning", "time series forecasting", "computer vision", "deep learning", "nlp model training")):
            raise EngineError("Only local CSV classification, regression and clustering are supported.")
        # A model-inferred task requires explicit confirmation before acting on it.
        if task == "unknown" or (config.problem_type is None and answer is None):
            options = [{"problem_type": item.value} for item in ProblemType]
            return pause(AgentName.REQUIREMENTS, "requirements", "Confirm the task and supply the target column when known.", options, draft_requirements=prior)
        target = (answer.target if answer and answer.target else config.target)
        dataset = (answer.dataset_id if answer else None) or config.dataset_id
        req = {**prior, "problem_type": str(task), "target_column": None if task == ProblemType.CLUSTERING else target,
               "dataset_id": str(dataset) if dataset else None,
               "search": bool(config.search or (answer and answer.search))}
        validated = Requirements.model_validate({key: value for key, value in req.items() if key in Requirements.model_fields})
        req["checks"] = requirement_checks(validated, {"selected_dataset": bool(dataset)})
        req["acceptance"] = from_prompt(state.input.prompt)
        req["pipeline_acceptance"] = requirement_policy(ProblemType(task), req)
        return AgentResult(updates={"requirements": req})

    async def resource_analysis(self, state):
        resources = await self.call("psutil snapshot", snapshot, self.workspace, sync=True)
        if resources["available_ram_bytes"] < 512 * MIB or resources["available_storage_bytes"] < 32 * MIB:
            return pause(AgentName.RESOURCES, "resources", "Free memory or disk space, then retry the resource check.", resources=resources)
        resources.update(gpu=None, threads=min(2, resources["logical_cores"]), max_models=3, train_timeout_seconds=300)
        correction = active(state)
        if correction and correction["responsible_agent"] == AgentName.RESOURCES:
            resources.update(threads=1, max_models=1, allow_optimization=False)
        return AgentResult(updates={"resources": resources})

    @staticmethod
    def suggested_target(prompt, columns, declared):
        if declared in columns:
            return declared
        def tokens(value):
            return re.findall(r"[a-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", value).lower())
        goal = " " + " ".join(tokens(prompt)) + " "
        names = [(column, " ".join(tokens(column))) for column in columns]
        matches = [column for column, name in names if name and f" {name} " in goal]
        if len(matches) == 1:
            return matches[0]
        conventional = [column for column, name in names if name in {"target", "label", "class", "outcome"}]
        return conventional[0] if not matches and len(conventional) == 1 else None

    async def dataset(self, state):
        engine = self.app.state.datasets
        req, answer = state.data["requirements"], state.answer
        task = ProblemType(req["problem_type"])
        target = answer.target if answer and answer.target else req.get("target_column")
        identifier = (answer.dataset_id if answer else None) or req.get("dataset_id")
        correction = active(state)
        if correction and correction["responsible_agent"] == AgentName.DATASET:
            if answer is None:
                return pause(AgentName.DATASET, "dataset",
                             "The dataset failed validation. Select a replacement CSV or request search.")
            identifier = answer.dataset_id
        search_id = uuid5(NAMESPACE_URL, f"{state.run_id}:dataset-search")
        options = state.data.get("dataset_candidates")
        if answer and answer.candidate_id:
            if not options or str(answer.candidate_id) not in {row["id"] for row in options}:
                raise EngineError("Choose a shortlisted candidate.")
            engine.select(search_id, answer.candidate_id, reviewed=answer.approved)
            try:
                result = await engine.download(uuid5(NAMESPACE_URL, f"{state.run_id}:{answer.candidate_id}:download"),
                                answer.candidate_id, Download(search_id=search_id, member=answer.member))
            except (DatasetError, ProviderError) as error:
                return pause(AgentName.DATASET, "acquisition", str(error),
                                                          [{"member": name, "candidate_id": str(answer.candidate_id)} for name in getattr(error, "details", {}).get("files", [])]
                             or [{"candidate_id": row["id"], "name": row["metadata"]["name"]} for row in options])
            identifier = result["id"]
            target = target or result["metadata"].get("target_column")
        elif answer and answer.synthetic:
            key = f"{state.run_id}:synthetic"
            existing = engine.cache.get("workflow_synthetic", key)
            result = engine.record(UUID(existing["id"])) if existing else await asyncio.to_thread(
                engine.synthetic, Synthetic(problem_type=task, approved=answer.approved), state.run_id)
            engine.cache.put("workflow_synthetic", key, {"id": result["id"]})
            identifier = result["id"]
            target = result["metadata"]["target_column"]
        elif not identifier:
            if req["search"] or (answer and answer.search):
                failures = []
                empty_reason = "No relevant dataset was found."
                if not options:
                    query = SearchRequest(problem_statement=req["problem_statement"], problem_type=task,
                                          target=target or req.get("target_description"), domain=req.get("domain") or "",
                                          expected_features=req.get("expected_features", []),
                                          query_hints=req.get("dataset_search_queries", []), refresh=bool(answer and answer.search and options is not None))
                    semantic_rank = (self.dataset_relevance if state.input.use_llm and not self.app.state.llm.training_busy() else None)
                    found = await self.call("provider search", engine.search, search_id, query, semantic_rank)
                    options = found["candidates"]
                    failures = [item["message"] for item in found["providers"] if item.get("status") == "failed"]
                    if found.get("outcome") == "all_incompatible":
                        empty_reason = "The returned datasets did not meet the compatibility requirements."
                    if found.get("outcome") == "providers_failed":
                        empty_reason = "Neither provider could complete the search."
                    evidence = {"search_id": str(search_id), "providers": found["providers"], "method": found["method"],
                                "queries": found.get("queries", []), "retrieval": found.get("retrieval", {})}
                    if options:
                        if self.app.state.llm.training_busy():
                            raise EngineError("Wait for local training before calculating dataset embeddings.")
                        async with self.app.state.llm.gate:
                            options, method = await self.call("DSPM ranking and TreeSHAP", self.rank_candidates, state, query, options, sync=True)
                        evidence["dspm_method"] = method
                    write_json(self.folder(state, AgentName.DATASET) / "candidate_evidence.json", {"candidates": options, **evidence})
                    options = [{"id": row["id"], "metadata": {"name": row["metadata"]["name"]},
                                "compatibility": row["compatibility"], "ranking_score": row.get("ranking_score")}
                               for row in options]
                menu = [{"candidate_id": row["id"], "name": row["metadata"]["name"], "compatibility": row["compatibility"]} for row in options or []]
                question = ("Choose a dataset and confirm its terms." if menu else
                            " ".join([*failures, empty_reason, "Retry the search, upload a CSV, or choose demo data."]))
                return pause(AgentName.DATASET, "acquisition", question,
                             menu, dataset_candidates=options or [])
            return pause(AgentName.DATASET, "dataset", "Upload a CSV and supply its dataset ID, request search, or explicitly approve synthetic data.")
        identifier = UUID(str(identifier))
        metadata = engine.record(identifier)
        target = None if task == ProblemType.CLUSTERING else target
        if state.input.guided and task != ProblemType.CLUSTERING and not target:
            target = self.suggested_target(state.input.prompt, metadata.get("possible_targets", []), metadata["metadata"].get("target_column"))
        if task != ProblemType.CLUSTERING and not target:
            return pause(AgentName.DATASET, "dataset", "Choose the target column.", [{"target": name, "dataset_id": str(identifier)} for name in metadata.get("possible_targets", [])],
                         requirements={**req, "dataset_id": str(identifier)})
        result = await self.call("managed CSV validation", engine.confirm, identifier,
                  DatasetRequirements(problem_type=task, target=target), True, sync=True)
        if not result["ready"]:
            return pause(AgentName.DATASET, "dataset", "The CSV failed validation. Select another dataset or correct the target.",
                         [{"issues": result["validation"]["errors"], "dataset_id": str(identifier)},
                          *([{"target": name, "dataset_id": str(identifier)} for name in metadata.get("possible_targets", [])] if state.input.guided and target else [])],
                         requirements={**req, "dataset_id": str(identifier)})
        return AgentResult(updates={"dataset": {"id": str(identifier), "path": result["relative_path"], "target": target}})

    def dataset_relevance(self, requirements, candidates):
        """Use cached Nomic vectors to prioritize plausible metadata before DSPM scoring."""
        problem = Problem(problem_id="PROB_000", problem_family_id="workflow", title="Dataset search",
                          requirements=requirements, target_description=requirements.target, minimum_rows=12)
        query = embedding_text(problem=problem)
        dataset_texts = [embedding_text(metadata=item) for item in candidates]
        client = Client(host=self.app.state.llm.host, timeout=2, trust_env=False)
        entries = Embeddings(self.workspace / "llm", client=client, keep_alive=0).encode([query, *dataset_texts])
        if query not in entries:
            return {}
        left = entries[query]
        return {(item.provider, item.dataset_id): cosine(left["vector"], entries[text]["vector"])
                for item, text in zip(candidates, dataset_texts, strict=True)
                if text in entries and entries[text]["digest"] == left["digest"]}

    def rank_candidates(self, state, query, options):
        root = self.workspace / "dspm"
        problem = Problem(problem_id="PROB_000", problem_family_id="workflow", title="Workflow dataset selection",
                          requirements=DatasetRequirements.model_validate(query.model_dump(exclude={"refresh", "limit", "query_hints"})),
                          target_description=query.target, minimum_rows=12)
        pipeline = model = None
        try:
            pipeline, model = load_model(root, state.input.dspm_model_id, state.input.allow_experimental_dspm)
        except DataError as error:
            if state.input.dspm_model_id:
                raise EngineError(str(error)) from error
        items = [catalog_record(Metadata.model_validate(row["metadata"]), utc()) for row in options]
        client = Client(host=self.app.state.llm.host, timeout=30, trust_env=False)
        vectors = Embeddings(self.workspace / "llm", client=client, keep_alive=0).encode(
            [embedding_text(problem=problem), *(embedding_text(metadata=item.metadata) for item in items)])
        for row, item in zip(options, items, strict=True):
            values, evidence, compatibility = calculate(problem, item, vectors)
            row.update(feature_values=values, feature_evidence=evidence, compatibility=compatibility)
            if model:
                prediction = explain(pipeline, model, values, row["id"], query.problem_type)
                row.update(dspm_prediction=prediction, ranking_score=prediction["displayed_suitability_score"])
            else:
                score = baseline(values)
                row.update(preliminary_baseline=score, ranking_score=score["score"])
        options.sort(key=lambda row: -(row["ranking_score"] if row["ranking_score"] is not None else -1))
        return options[:6], "dspm" if model else "preliminary_rule_baseline"

    def ml_request(self, state):
        dataset = state.data["dataset"]
        return Request(dataset=local_csv(self.workspace, Path(dataset["path"])), target=dataset["target"],
                       problem_type=ProblemType(state.data["requirements"]["problem_type"]),
                       preprocessing=Preprocessing.model_validate(state.data.get("preprocessing", {})),
                       acceptance=state.data["requirements"].get("acceptance", []),
                       evaluation_policy=self.evaluation_policy,
                       optimize=state.input.optimize and state.data["resources"].get("allow_optimization", True),
                       models=[item["name"] for item in state.data.get("models", [])],
                       limits=Limits(threads=state.data["resources"]["threads"],
                                     seed=self.seed, max_models=state.data["resources"].get("max_models", 3),
                                     timeout_seconds=state.data["resources"].get("train_timeout_seconds", 300)))

    async def data_engineering(self, state):
        planned = Preprocessing()
        correction = active(state)
        if correction and correction["responsible_agent"] == AgentName.ENGINEERING:
            previous = correction["before"].get("preprocessing", {})
            code = correction["issue"]["code"]
            changes = {
                "scaling": {"scaling": "none"}, "encoding": {"ordinal_categories": {}},
                "missing_values": {"numeric_imputation": "constant", "categorical_imputation": "constant"},
                "partition_leakage": {"drop_duplicates": True},
            }
            planned = Preprocessing.model_validate({**previous, **changes[code]})
        dataset = state.data["dataset"]
        record = self.app.state.datasets.record(UUID(dataset["id"])) if state.input.guided else {}
        if state.input.guided and dataset["target"] and state.answer and state.answer.target:
            target = state.answer.target
            if target != dataset["target"]:
                validated = await self.call("managed CSV validation", self.app.state.datasets.confirm, UUID(dataset["id"]),
                    DatasetRequirements(problem_type=state.data["requirements"]["problem_type"], target=target), True, sync=True)
                if not validated["ready"]:
                    return pause(AgentName.ENGINEERING, "preprocessing", "Choose a different column to predict.",
                                 [{"target": name} for name in record.get("possible_targets", [])])
                dataset = {**dataset, "target": target}
                state.data["dataset"] = dataset
        profile = await self.call("CSV profile", inspect, self.ml_request(state), "profile", self.workspace, sync=True)
        profile.pop("preview", None)
        folder = self.folder(state, AgentName.ENGINEERING)
        write_json(folder / "dataset_profile.json", profile)
        write_json(folder / "preprocessing_plan.json", {"method": "Fit transformations independently in training folds.",
                                                       "options": planned.model_dump(mode="json")})
        summary = {key: profile.get(key) for key in ("rows", "column_count", "dtypes", "missing", "duplicates")}
        if correction and correction["responsible_agent"] == AgentName.ENGINEERING:
            return AgentResult(updates={"profile": summary, "preprocessing": planned.model_dump(mode="json")})
        if state.answer is None:
            return pause(AgentName.ENGINEERING, "preprocessing", "Review the data profile and confirm preprocessing, or supply supported overrides.",
                         [{"defaults": planned.model_dump(mode="json")}, *([{"target": name} for name in record.get("possible_targets", [])] if dataset["target"] else [])], profile=summary)
        return AgentResult(updates={**({"dataset": dataset, "guided_training_approved": True} if state.input.guided else {}), "profile": summary, "preprocessing": (state.answer.preprocessing or planned).model_dump(mode="json")})

    async def model_selection(self, state):
        models = await self.call("CPU estimator registry", inspect, self.ml_request(state), "recommend", self.workspace, sync=True)
        correction = active(state)
        if correction and correction["responsible_agent"] == AgentName.SELECTION:
            previous = {item["name"] for item in correction["before"].get("models", [])}
            alternatives = [item for item in models if item["name"] not in previous]
            if not alternatives:
                request = self.ml_request(state)
                for name in registry(request.problem_type):
                    if name in previous:
                        continue
                    try:
                        alternatives = await self.call("Validate alternative estimator", inspect,
                            request.model_copy(update={"models": [name]}), "recommend", self.workspace, sync=True)
                    except EngineError:
                        continue
                    break
            if not alternatives:
                raise EngineError("No different compatible estimator is available.")
            models = alternatives
        return AgentResult(updates={"models": models})

    async def training(self, state):
        correction = active(state)
        if correction is None and state.answer is None and not (state.input.guided and state.data.get("guided_training_approved")):
            return pause(AgentName.TRAINING, "training", "Confirm CPU training with the recommended candidates.",
                         [{"models": [row["name"] for row in state.data["models"]], "optimize": state.input.optimize}])
        manager = self.app.state.ml
        identifier = uuid5(NAMESPACE_URL, f"{state.run_id}:training:{state.retries}")
        if correction:
            identifier = uuid5(NAMESPACE_URL, f"{state.run_id}:training:{state.retries}:correction:{correction['iteration']}")
        folder = run_directory(self.workspace, identifier)
        if not (folder / "status.json").is_file():
            if self.app.state.llm.gate.locked() or self.app.state.dspm_jobs.active:
                raise EngineError("Local intelligence or DSPM training is using the compute budget.")
            manager.start(self.ml_request(state), run_id=identifier)
        try:
            while True:
                status = manager.status(identifier)
                if status.status == "complete":
                    return AgentResult(updates={"training_id": str(identifier)})
                if status.status not in {"running", "cancelling"}:
                    message = status.error or f"Training ended with status {status.status}."
                    validation = folder / "pipeline_validation.json"
                    if validation.is_file() and read(validation).get("holdout_consumed"):
                        state.data["correction_terminal"] = True
                    elif status.status in {"failed", "timed_out"}:
                        return AgentResult(updates={"training_failure": {"training_id": str(identifier), "error": message}})
                    raise EngineError(message)
                await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            try:
                manager.cancel(identifier)
            except EngineError:
                pass
            raise

    async def evaluation(self, state):
        if failure := state.data.get("training_failure"):
            folder = run_directory(self.workspace, UUID(failure["training_id"]))
            issue = diagnose_worker(folder, failure["error"])
            if issue:
                state.data["training_issue"] = issue
                return AgentResult(issue=issue)
            state.next_node = AgentName.TRAINING.value
            state.data.pop("training_failure")
            raise EngineError(failure["error"])
        if issue := state.data.get("development_issue"):
            return AgentResult(issue=issue)
        folder = run_directory(self.workspace, UUID(state.data["training_id"]))
        selected = read(folder / "model_metadata.json")
        assessment = folder / "pipeline_validation.json"
        if assessment.is_file() and read(assessment).get("decision") != "approved":
            raise EngineError("The training worker did not approve the frozen evaluation.")
        correction = active(state)
        frozen_evaluation = selected["evaluation"]
        if correction and correction["responsible_agent"] == AgentName.EVALUATION:
            evaluation = frozen_evaluation
            write_json(self.folder(state, AgentName.EVALUATION) / "recovered_evaluation.json", evaluation)
        else:
            try:
                evaluation = read(folder / "evaluation_report.json")
            except (EngineError, json.JSONDecodeError):
                evaluation = None
            if evaluation != frozen_evaluation:
                return AgentResult(issue={"code": "evaluation", "error": "Saved evaluation report differs from the approved worker metadata.",
                                          "checks": {"expected": frozen_evaluation, "actual": evaluation}})
        return AgentResult(updates={"evaluation": evaluation, "selected_model": {"algorithm": selected["algorithm"],
                                  "supports_prediction": selected["supports_prediction"]}})

    def prediction_schema(self, state, training_folder):
        profile = read(training_folder / "dataset_profile.json")
        return {column: dtype for column, dtype in profile["dtypes"].items() if column != state.data["dataset"]["target"]}

    async def development(self, state):
        from ..llm.code_validation import validate_code
        folder = self.folder(state, AgentName.DEVELOPMENT)
        training_folder = run_directory(self.workspace, UUID(state.data["training_id"]))
        metadata = read(training_folder / "model_metadata.json")
        expected_schema = metadata["input_features"]
        correction = active(state)
        if correction and correction["issue"]["code"] == "prediction_schema":
            schema = expected_schema
        else:
            schema = self.prediction_schema(state, training_folder)
        if list(schema.items()) != list(expected_schema.items()):
            return AgentResult(issue={"code": "prediction_schema", "error": "Generated prediction schema differs from the fitted model.",
                                      "checks": {"expected": expected_schema, "actual": schema}})
        template = Environment(undefined=StrictUndefined).from_string('''"""Describe and retrieve the verified ADAML run results for this project."""
def result_manifest():
    return {"run_id": {{ run_id }}, "algorithm": {{ algorithm }}, "evaluation_split": {{ split }}}
''')
        code = template.render(run_id=repr(state.data["training_id"]), algorithm=repr(state.data["selected_model"]["algorithm"]),
                               split=repr(state.data["evaluation"]["split"]))
        validation = validate_code(code, "project_preview.py")
        if current := self.execution.get():
            attempt = folder / "executions" / current[2]
            (attempt / "project_preview.py").write_text(code, encoding="utf-8")
            write_json(attempt / "code_validation_report.json", validation)
        if validation["validation_status"] != "passed":
            write_json(folder / "failed_code_validation.json", validation)
            missing = validation["missing_dependencies"]
            code = "dependencies" if missing else "generated_code"
            return AgentResult(issue={"code": code, "error": "Project preview did not pass static validation.",
                                      "checks": validation})
        (folder / "project_preview.py").write_text(code, encoding="utf-8")
        (folder / "README.md").write_text("# Local project preview\n\nRun artifacts and evaluation remain in the local workspace.\n", encoding="utf-8")
        files = ["development/project_preview.py", "development/README.md"]
        specification = {"title": state.data["requirements"]["project_title"],
                         "description": state.data["requirements"]["problem_statement"],
                         "dataset": state.data["dataset"], "preprocessing": state.data["preprocessing"],
                         "selected_model": state.data["selected_model"], "training_run": state.data["training_id"],
                         "evaluation": state.data["evaluation"]["split"], "engine": "backend.app.ml_engine"}
        invocation = None
        if active(state) is None and state.input.customize_preview and state.input.use_llm and state.data["selected_model"]["supports_prediction"]:
            try:
                response = await self.app.state.llm.request(Task.CODE, Generate(
                    prompt="Create a short documented predict_rows(model, rows) function using an already fitted tabular model. Return model.predict(rows).",
                    context={"filename": "prediction_preview.py"}, run_id=state.run_id, project_id=state.project_id))
                custom = response["output"]
                (folder / "prediction_preview.py").write_text(custom["code"], encoding="utf-8")
                files.append("development/prediction_preview.py")
                invocation = response["invocation_id"]
            except LLMError as error:
                specification["customization_fallback"] = error.code
        manifests = {
            "project_specification": specification,
            "project_structure": {"files": files},
            "prediction_schema": {"features": schema},
            "dependency_manifest": {"packages": ["pandas", "scikit-learn", "joblib"]},
            "generated_code_manifest": {"files": files, "llm_invocation": invocation, "executed": False},
            "code_validation_report": validation,
            "deployment_guidance": {"scope": "local preview", "prediction_supported": state.data["selected_model"]["supports_prediction"]},
        }
        for name, payload in manifests.items():
            write_json(folder / f"{name}.json", payload)
        return AgentResult(updates={"development": {"files": [*files, *(f"development/{name}.json" for name in manifests)],
                                                       "validation": validation, "llm_invocation": invocation,
                                                       "prediction_schema": schema}})
