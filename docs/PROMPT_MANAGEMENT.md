# Prompts and context

`backend/app/llm/task.jinja2` is the versioned prompt layout. Task-specific instructions are registered in `prompts.py`. Templates are loaded from the application package and user input is inserted as data. Context is limited by byte budgets before sending it to the model. Send summaries and profile dimensions rather than raw dataset rows.

Conversation records are stored in local SQLite under the workspace. Caller-supplied project and conversation IDs preserve project scope. The latest twelve response records and current decision context can be retrieved for inspection.
