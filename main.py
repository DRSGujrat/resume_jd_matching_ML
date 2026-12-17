import subprocess
import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# Ask only once
resume_path = input("Enter resume folder path: ").strip().strip('"')

# Validate the folder
if not Path(resume_path).is_dir():
    raise ValueError(f"Invalid resume folder: {resume_path}")

# Share the path with every subprocess
env = os.environ.copy()
env["RESUME_PATH"] = str(Path(resume_path).resolve())

modules = [
    "Parsing.scrap",
    "exp.stage0_prefilter",
    "exp.stage1_scorer",
    "exp.stage2_reranker",
    "exp.stage3_auditor",
]

for module in modules:
    print(f"\n{'=' * 50}")
    print(f"Running module: {module}")
    print("=" * 50)

    subprocess.run(
        [sys.executable, "-m", module], cwd=PROJECT_ROOT, env=env, check=True
    )

    print(f"Completed: {module}")

print("\nAll stages completed successfully!")
