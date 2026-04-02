import os


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3.5:4b"
LLM_BACKEND = os.environ.get("LLM_BACKEND", "ollama")
TEMPERATURE = 0.2
LOG_FILE = "support_logs.csv"
RUN_METRICS_FILE = "run_metrics.csv"
MEMORY_DB = "support_memory.db"
PROCESSED_FILE = "processed_ids.json"
CONFIDENCE_THRESHOLD = int(os.environ.get("CONFIDENCE_THRESHOLD", "80"))
