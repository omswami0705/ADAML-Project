# Development roadmap

1. Establish the Windows desktop shell, local API and WebSocket, Pydantic contracts, and JSON tracing.
2. Implement LangGraph coordination, requirements, hardware detection with psutil, and local Ollama calls. Keep qwen3:1.7b, qwen2.5-coder:3b, and nomic-embed-text:latest as the allowed model inventory.
3. Implement CSV validation, preview and upload, OpenML and optional Kaggle discovery, dataset selection, and future DSPM integration.
4. Add local preprocessing, model selection, tuning, training, and evaluation with Pandas, NumPy, scikit-learn, XGBoost, Optuna and Joblib when needed. Use Plotly for result charts.
5. Implement Jinja2 project exports, durable SQLite state, and full workflow verification. Add Zustand when shared renderer state calls for it.

The desktop foundation and independent ML engine are implemented. Agent coordination, discovery, UI integration, durable project state, and export remain upcoming work.
