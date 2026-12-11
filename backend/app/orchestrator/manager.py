"""Wire ADAML agents into LangGraph with durable interrupts, status and execution evidence."""
import asyncio
import json
from datetime import datetime, timezone
from time import monotonic
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import psutil
from fastapi import HTTPException
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from langsmith import tracing_context
from pydantic import ValidationError

from ..agents.base import AgentName
from ..agents.workflow_agents import Agents, REGISTRY
from ..dataset_engine.storage import Cache, DatasetError
from ..llm.service import sanitize
from ..ml_engine.config import EngineError
from ..ml_engine.engine import write_json
from ..ml_engine.jobs import run_directory
from ..observability.store import public
from ..tracing.writer import TraceEvent, TraceWriter
from .correction import active, plan
from .state import Answer, GraphState, Run

ORDER = tuple(REGISTRY)
READS = {
    "requirements": ("draft_requirements",), "resource_analysis": (),
    "dataset": ("requirements", "dataset_candidates"),
    "data_engineering": ("dataset", "requirements", "resources"),
    "model_selection": ("dataset", "requirements", "resources", "preprocessing"),
    "training": ("models", "dataset", "requirements", "resources", "preprocessing"),
    "evaluation": ("training_id", "training_failure"), "development": ("requirements", "dataset", "preprocessing", "selected_model", "training_id", "evaluation"),
}


class WorkflowError(ValueError):
    """Represent a recoverable local workflow API error."""

    def __init__(self, message, status=409):
        super().__init__(message)
        self.status = status


class WorkflowManager:
    def __init__(self, app, saver):
        self.agents = Agents(app)
        self.workspace = self.agents.workspace
        folder = self.workspace / "workflows"
        if folder.resolve() != folder:
            raise WorkflowError("Workflow cache must stay inside managed storage.")
        folder.mkdir(parents=True, exist_ok=True)
        self.cache = Cache(folder / "runs.sqlite3", 0)
        self.tasks = {}
        graph = StateGraph(GraphState)
        graph.add_edge(START, ORDER[0].value)
        for index, agent in enumerate(ORDER):
            graph.add_node(agent.value, self.node(agent))
            targets = ["human", "recovery", END]
            if index + 1 < len(ORDER):
                targets.append(ORDER[index + 1].value)
            if agent == AgentName.RESOURCES:
                targets.append(AgentName.SELECTION.value)
            if agent == AgentName.DEVELOPMENT:
                targets.append(AgentName.EVALUATION.value)
            if agent == AgentName.EVALUATION:
                targets = ["human", "recovery", END, *(member.value for member in ORDER)]
            graph.add_conditional_edges(agent.value, self.route, targets)
        graph.add_node("human", self.human)
        graph.add_node("recovery", self.recovery)
        for name in ("human", "recovery"):
            graph.add_conditional_edges(name, self.route, [END, *(member.value for member in ORDER)])
        self.graph = graph.compile(checkpointer=saver)

    @staticmethod
    def config(identifier):
        return {"configurable": {"thread_id": str(identifier)}, "recursion_limit": 60}

    @staticmethod
    def route(data):
        phase = data["run"]
        if phase["pending"]:
            return "human"
        if phase["status"] == "failed":
            return "recovery" if phase["retries"] < 2 and not phase["data"].get("correction_terminal") else END
        if phase["status"] in {"completed", "cancelled"}:
            return END
        return phase["next_node"]

    def writer(self, state):
        run_directory(self.workspace, state.run_id)
        return TraceWriter(self.workspace, state.run_id)

    def emit(self, state, name, actor=None, **data):
        self.writer(state).record(TraceEvent(agent=actor or AgentName.REQUIREMENTS,
            operation=f"workflow.{name}", tool="langgraph", input_source="shared_state",
            output_destination=f"runs/{state.run_id}", tool_result=sanitize(data)))

    def node(self, agent):
        async def execute(frame):
            state = Run.model_validate(frame["run"])
            title, inputs, outputs, tools, timeout = REGISTRY[agent]
            started = monotonic()
            folder = self.agents.folder(state, agent)
            execution_id = str(uuid4())
            execution = folder / "executions" / execution_id
            if execution.resolve() != execution:
                raise WorkflowError("Unsafe execution evidence directory.")
            execution.mkdir(parents=True, exist_ok=False)
            before = dict(state.data)
            previous_status = state.status
            owners = dict(before.get("_observability_sources", {}))
            previous = ORDER[ORDER.index(agent)-1] if ORDER.index(agent) else None
            model_input = {key: state.data[key] for key in READS[agent.value] if key in state.data}
            source = f"{previous.value}/output.json" if previous else "workflow_input"
            evidence = sanitize({"agent": agent, "inputs": model_input, "upstream": source})
            write_json(folder / "input.json", evidence)
            write_json(execution / "input.json", evidence)
            write_json(execution / "execution_plan.json", {"tools": list(tools), "timeout_seconds": timeout})
            self.emit(state, "agent.started", agent, agent_id=agent, execution_id=execution_id,
                      status="running", activity=title)
            for key in model_input:
                owner = owners.get(key)
                if owner and owner["agent"] != agent:
                    self.emit(state, "communication.recorded", agent, execution_id=execution_id,
                              sender=owner["agent"], sender_execution_id=owner["execution_id"],
                              receiver=agent, field=key, artifact=owner["artifact"], status="consumed")
            trace_setup_ms = (monotonic() - started) * 1000
            state.status = "running"
            state.error = None
            try:
                if missing := set(inputs) - set(state.data):
                    raise EngineError("Missing required agent inputs: " + ", ".join(sorted(missing)))
                instrument = self.agents.execution.set((state.run_id, agent, execution_id))
                try:
                    async with asyncio.timeout(timeout):
                        result = await getattr(self.agents, agent.value)(state)
                finally:
                    self.agents.execution.reset(instrument)
                issue = result.issue
                development_issue = agent == AgentName.DEVELOPMENT and issue is not None
                if development_issue:
                    state.data["development_issue"] = issue
                    state.next_node = AgentName.EVALUATION.value
                    issue = None
                if issue:
                    correction = (plan(state, issue, execution_id)
                                  if self.agents.evaluation_policy == "correction" else None)
                    if correction is None:
                        state.data["correction_terminal"] = True
                        raise EngineError(f"Pipeline not validated. Correction cannot continue: {issue['error']}")
                    state.data["_observability_sources"] = owners = state.data.get("_observability_sources", {})
                    self.emit(state, "correction.routed", agent, execution_id=execution_id,
                              responsible_agent=state.next_node, iteration=correction["iteration"], issue=issue)
                state.data.update(result.updates)
                state.pending = result.interaction
                state.answer = None
                if development_issue:
                    status = "validation_failed"
                elif issue:
                    status = "diagnosed"
                elif state.pending:
                    state.status = "waiting_for_user"
                    status = "waiting_for_user"
                else:
                    expected = () if agent == AgentName.TRAINING and "training_failure" in result.updates else outputs
                    if missing := set(expected) - set(result.updates):
                        raise EngineError("Agent did not return expected outputs: " + ", ".join(sorted(missing)))
                    index = ORDER.index(agent)
                    if index == len(ORDER) - 1:
                        state.status = "completed"
                    else:
                        state.next_node = ORDER[index + 1].value
                        if agent == AgentName.RESOURCES and active(state):
                            state.next_node = AgentName.SELECTION.value
                    status = "completed"
                output = sanitize(result.model_dump(mode="json"))
                write_json(folder / "output.json", output)
                write_json(execution / "output.json", output)
                reference = execution.relative_to(self.writer(state).directory).as_posix() + "/output.json"
                for key in result.updates:
                    owners[key] = {"agent": agent.value, "execution_id": execution_id, "artifact": reference}
                state.data["_observability_sources"] = owners
                self.emit(state, "artifact.registered", agent, execution_id=execution_id, artifact=reference,
                          fields=list(result.updates), status="produced")
            except (EngineError, DatasetError, HTTPException, TimeoutError, ValidationError, OSError, ValueError, RuntimeError) as error:
                state.pending = None
                state.status = "failed"
                state.error = sanitize(str(error)) if isinstance(error, (EngineError, DatasetError, HTTPException)) else type(error).__name__
                status = "failed"
            correction = active(state)
            if correction and status != "diagnosed":
                correction["executions"].append({"agent": agent.value, "execution_id": execution_id,
                                                "status": status, "outputs": result.updates if status == "completed" else {}})
                if state.status == "completed":
                    correction["status"] = "resolved"
                elif state.status == "failed":
                    correction["status"] = "failed"
            duration = monotonic() - started
            actual_tools = list(tools) if status == "completed" else []
            if agent == AgentName.REQUIREMENTS and not state.data.get("requirements", {}).get("invocation_id"):
                actual_tools = [name for name in actual_tools if name != "Ollama"]
            if agent == AgentName.DATASET:
                actual_tools = [name for name in actual_tools if name != "DSPM"]
            detail = {"status": status, "agent_id": agent, "execution_id": execution_id, "activity": title, "seconds": duration,
                      "input_trace_setup_ms": trace_setup_ms,
                      "configured_tools": list(tools), "tools": actual_tools, "rss_bytes": psutil.Process().memory_info().rss,
                      "error": state.error}
            state.agents[agent.value] = detail
            write_json(folder / "execution.json", detail)
            write_json(execution / "execution_statistics.json", detail)
            write_json(execution / "validation_report.json", {"status": status, "error": state.error})
            write_json(execution / "tool_calls.json", {"credited_services": actual_tools})
            self.emit(state, "agent.finished", agent, **detail)
            changes = {key: {"before": public(before.get(key)), "after": public(state.data.get(key))}
                       for key in sorted(before.keys() | state.data.keys())
                       if key != "_observability_sources" and before.get(key) != state.data.get(key)}
            if previous_status != state.status:
                changes["workflow_status"] = {"before": previous_status, "after": state.status}
            if changes:
                self.emit(state, "state.changed", agent, execution_id=execution_id, changes=changes)
            route = self.route({"run": state.model_dump(mode="json")})
            self.emit(state, "route", agent, execution_id=execution_id, previous=agent, next=route, status=state.status,
                      condition="pending interaction, failure, completion or next stage",
                      evidence={"pending": state.pending.kind if state.pending else None, "retry_count": state.retries})
            self.writer(state).shared_state(Run.model_validate(sanitize(state.model_dump(mode="json"))))
            return {"run": state.model_dump(mode="json")}
        return execute

    async def human(self, frame):
        state = Run.model_validate(frame["run"])
        pending = state.pending
        raw = interrupt(pending.model_dump(mode="json"))
        answer = Answer.model_validate(raw)
        state.interactions.append({**pending.model_dump(mode="json"), "response": answer.model_dump(mode="json")})
        state.pending = None
        state.answer = answer
        state.status = "running" if answer.approved else "cancelled"
        self.emit(state, "interaction.answered", agent=AgentName(pending.agent), approved=answer.approved,
                  interaction_id=str(pending.id))
        return {"run": state.model_dump(mode="json")}

    async def recovery(self, frame):
        state = Run.model_validate(frame["run"])
        response = interrupt({"kind": "retry", "agent": state.next_node, "error": state.error})
        if response is not True:
            state.status = "cancelled"
        else:
            state.retries += 1
            state.status = "running"
            self.emit(state, "agent.retrying", agent=AgentName(state.next_node), retries=state.retries)
        return {"run": state.model_dump(mode="json")}

    def create_project(self):
        identifier = str(uuid4())
        draft = {"project_id": identifier, "created_at": datetime.now(timezone.utc).isoformat()}
        self.cache.put("project", identifier, draft)
        return draft

    def start(self, payload):
        project = self.cache.get("project", payload.project_id) if payload.project_id else self.create_project()
        if not project:
            raise WorkflowError("Project was not found.", 404)
        if project.get("run_id"):
            return self.status(UUID(project["run_id"]))
        identifier = uuid4()
        state = Run(project_id=UUID(project["project_id"]), run_id=identifier, input=payload)
        self.cache.put("run", identifier, {"run_id": str(identifier), "project_id": str(state.project_id),
                       "status": "created", "created_at": project["created_at"], "prompt": public(payload.prompt)})
        self.cache.put("project", state.project_id, {**project, "run_id": str(identifier)})
        self.emit(state, "created")
        self.launch(identifier, {"run": state.model_dump(mode="json")})
        return self.cache.get("run", identifier)

    def update(self, identifier, status, **data):
        self.cache.put("run", identifier, {**self.cache.get("run", identifier), "status": status,
                       "updated_at": datetime.now(timezone.utc).isoformat(), **data})
    def launch(self, identifier, payload):
        if identifier in self.tasks:
            raise WorkflowError("This workflow is already running.")
        self.update(identifier, "running", error=None)
        handle = asyncio.create_task(self.execute(identifier, payload))
        self.tasks[identifier] = handle
        handle.add_done_callback(lambda _: self.tasks.pop(identifier, None))

    async def execute(self, identifier, payload):
        try:
            config = self.config(identifier)
            with tracing_context(enabled=False):
                await self.graph.ainvoke(payload, config)
            snap = await self.graph.aget_state(config)
            state = Run.model_validate(snap.values["run"])
            self.update(identifier, state.status, error=state.error)
            self.emit(state, state.status, pending=str(state.pending.id) if state.pending else None)
            self.writer(state).shared_state(Run.model_validate(sanitize(state.model_dump(mode="json"))))
        except asyncio.CancelledError:
            raise
        except Exception as error:
            self.update(identifier, "failed", error=type(error).__name__)

    def status(self, identifier):
        result = self.cache.get("run", identifier)
        if not result:
            raise WorkflowError("Workflow was not found.", 404)
        if result["status"] in {"running", "created"} and identifier not in self.tasks:
            return {**result, "status": "paused"}
        return result

    async def state(self, identifier):
        self.status(identifier)
        snap = await self.graph.aget_state(self.config(identifier))
        if not snap.values:
            raise WorkflowError("Workflow checkpoint is not ready.")
        return Run.model_validate(snap.values["run"])

    async def respond(self, identifier, interaction_id, answer):
        state = await self.state(identifier)
        if self.status(identifier)["status"] != "waiting_for_user" or not state.pending or state.pending.id != interaction_id:
            raise WorkflowError("The interaction is no longer pending.")
        if answer.approved and state.pending.kind == "requirements" and not answer.problem_type and state.input.problem_type is None:
            raise WorkflowError("Supply a confirmed problem type.", 422)
        self.launch(identifier, Command(resume=answer.model_dump(mode="json")))

    async def retry(self, identifier):
        state = await self.state(identifier)
        if state.status != "failed" or state.retries >= 2 or state.data.get("correction_terminal") or self.status(identifier)["status"] != "failed":
            raise WorkflowError("This workflow has no retryable stage.")
        if state.next_node == "training":
            attempt = uuid5(NAMESPACE_URL, f"{state.run_id}:training:{state.retries}")
            report = run_directory(self.workspace, attempt) / "pipeline_validation.json"
            if report.is_file() and json.loads(report.read_text(encoding="utf-8")).get("holdout_consumed"):
                raise WorkflowError("The final holdout was evaluated. Use a fresh independent dataset for another attempt.")
        self.launch(identifier, Command(resume=True))

    async def resume(self, identifier):
        if self.status(identifier)["status"] != "paused":
            raise WorkflowError("Only interrupted backend runs can resume without a user answer.")
        await self.state(identifier)
        self.launch(identifier, None)

    async def cancel(self, identifier):
        state = await self.state(identifier)
        status = self.status(identifier)["status"]
        if status in {"completed", "cancelled"}:
            raise WorkflowError("Workflow is already terminal.")
        if handle := self.tasks.get(identifier):
            handle.cancel()
            await asyncio.gather(handle, return_exceptions=True)
        self.update(identifier, "cancelled")
        self.emit(state, "cancelled")

    async def close(self):
        tasks = list(self.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def events(self, identifier, offset=0, limit=100):
        self.status(identifier)
        path = run_directory(self.workspace, identifier) / "events.jsonl"
        if not path.is_file() or path.resolve() != path:
            return []
        with path.open(encoding="utf-8") as stream:
            events = [json.loads(line) for line in stream if line.endswith("\n")]
        return events[offset:offset + limit]

    def diagram(self, identifier):
        diagram = self.graph.get_graph()
        return {"mermaid": diagram.draw_mermaid(),
                "nodes": [{"id": key, "name": node.name} for key, node in diagram.nodes.items()],
                "edges": [{"source": edge.source, "target": edge.target, "conditional": edge.conditional}
                          for edge in diagram.edges],
                "execution_path": [event["tool_result"] for event in self.events(identifier, limit=1000)
                                   if event["operation"] == "workflow.route"]}
