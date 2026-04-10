"""
Ship RAG System Configuration
===============================
Central configuration for model endpoints, paths, and parameters.
"""

# ─── Model Endpoints ─────────────────────────────────────────────
# YOLOv8
YOLO_MODEL = "yolov8n.pt"
YOLO_CONFIDENCE = 0.35
YOLO_DEVICE = ""  # ""=auto, "cpu", "cuda:0"

# Qwen3.5-VL (vision-language model for ship recognition)
VLM_BASE_URL = "http://localhost:8000/v1"
VLM_API_KEY = "EMPTY"
VLM_MODEL = "Qwen3.5-VL"

# Qwen3-Embedding-0.6B (embedding model)
EMBED_BASE_URL = "http://localhost:30000/v1"
EMBED_API_KEY = "EMPTY"
EMBED_MODEL = "Qwen3-Embedding-0.6B"

# Qwen3.5-2B (generation model for RAG answer)
LLM_BASE_URL = "http://localhost:8001/v1"
LLM_API_KEY = "EMPTY"
LLM_MODEL = "Qwen3.5-2B"

# ─── Database ────────────────────────────────────────────────────
DB_PATH = "ship_database.json"

# ─── Pipeline ────────────────────────────────────────────────────
SIMILARITY_TOP_K = 3
CROP_OUTPUT_DIR = "crops"
