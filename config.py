from pathlib import Path
import os

# Project root (where this Python file is located)
PROJECT_DIR = Path(__file__).resolve().parent

# User-provided path
RESUME_PATH = Path(os.environ["RESUME_PATH"])

# Project-managed paths
MODEL_PATH_MINI = PROJECT_DIR / "models" / "all-MiniLM-L6-v2"
MODEL_PATH = PROJECT_DIR / "models"
MODEL_PATH_BGE = PROJECT_DIR / "models" / "bge-reranker-base"
PARSED_RESUME_PATH = PROJECT_DIR / "parsed_resumes.json"
GT_PATH = PROJECT_DIR / "gt.json"
CONVERTER_OUTPUT_PATH = PROJECT_DIR / "converter_output.json"
EXP_OUTPUT_PATH = PROJECT_DIR / "exp_output_scores.json"
EXP_OUTPUT_DETAILS = PROJECT_DIR / "exp_output_details.json"
JD_JSON = PROJECT_DIR / "JD.json"
PARSED_RESUME_PATH_FILTERED = PROJECT_DIR / "parsed_resumes_filtered.json"
