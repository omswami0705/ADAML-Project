"""Render versioned Jinja2 prompts for bounded local ADAML tasks."""
import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from .schemas import Task

VERSION = "1.0"
TEMPLATE = Path(__file__).with_name("task.jinja2")
ENV = Environment(loader=FileSystemLoader(TEMPLATE.parent), undefined=StrictUndefined, autoescape=False)
INSTRUCTIONS = {
    Task.REQUIREMENTS: "Extract a local CSV tabular ML project. Separate stated facts from assumptions. Use unknown for ambiguous tasks, unsupported for forecasting, vision, NLP training, reinforcement learning or deep learning. Predict whether an event occurs is binary classification. Leave dataset_provided null unless explicitly supplied. Suggest up to five short public dataset search phrases using domain, target and accurate synonyms. Omit names of people, organizations, credentials and other private details.",
    Task.CLASSIFY: "Identify the explicitly supported tabular ML task. Use unknown if ambiguous. Return structured requirements.",
    Task.CLARIFY: "Ask only about keys in unresolved_questions. Do not repeat answered questions.",
    Task.RECOMMEND: "Use only exact algorithm IDs in allowed_algorithms. Explain their fit using supplied dataset evidence. Do not select a final winner or invent hyperparameters.",
    Task.EVALUATION: "Explain supplied evaluation evidence in plain language. Leave all numbers to the deterministic evidence block. Do not include digits, invented results or unsupported generalization claims.",
    Task.DSPM: "Return a short selection of exact factor IDs from each supplied positive_factors and negative_factors list. Preserve each sign. Select only those keys; the application will render prose and numbers.",
    Task.CODE: "Generate one small local tabular ML source file. Use the exact requested filename and extension. Include a module docstring describing purpose and dependencies. Use safe sklearn/pandas code without shell, network, credentials, or execution of serialized code.",
    Task.DEBUG: "Suggest a bounded repair for supplied tabular ML code. Return one documented replacement file with the requested name. Keep the program local and avoid shell, network and dynamic execution.",
}


def render(task, prompt, context):
    return ENV.get_template(TEMPLATE.name).render(instruction=INSTRUCTIONS[task], prompt=prompt,
        context=json.dumps(context, ensure_ascii=False, separators=(",", ":")))
