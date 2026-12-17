#!/usr/bin/env python3
"""
One-time script to download and save Stage 1 and Stage 2 models locally
into D:\resume_project\models\ so offline loading is instant.
"""

import os
from sentence_transformers import CrossEncoder, SentenceTransformer
import config

BASE_DIR = config.MODEL_PATH

BI_ENCODER_REPO = "sentence-transformers/all-MiniLM-L6-v2"
BI_ENCODER_LOCAL = os.path.join(BASE_DIR, "all-MiniLM-L6-v2")

CROSS_ENCODER_REPO = "BAAI/bge-reranker-base"
CROSS_ENCODER_LOCAL = os.path.join(BASE_DIR, "bge-reranker-base")


def main():
    os.makedirs(BASE_DIR, exist_ok=True)

    # 1. Stage 1 Bi-Encoder
    if not os.path.exists(os.path.join(BI_ENCODER_LOCAL, "config.json")):
        print(f"Downloading {BI_ENCODER_REPO} -> {BI_ENCODER_LOCAL} ...")
        bi_model = SentenceTransformer(BI_ENCODER_REPO)
        bi_model.save(BI_ENCODER_LOCAL)
        print("Saved Bi-Encoder!\n")
    else:
        print(f"Bi-Encoder already exists at {BI_ENCODER_LOCAL}\n")

    # 2. Stage 2 Cross-Encoder
    if not os.path.exists(os.path.join(CROSS_ENCODER_LOCAL, "config.json")):
        print(f"Downloading {CROSS_ENCODER_REPO} -> {CROSS_ENCODER_LOCAL} ...")
        cross_model = CrossEncoder(CROSS_ENCODER_REPO, max_length=512)
        cross_model.save(CROSS_ENCODER_LOCAL)
        print("Saved Cross-Encoder!\n")
    else:
        print(f"Cross-Encoder already exists at {CROSS_ENCODER_LOCAL}\n")

    print("All models saved locally! You can now run Stages 1 & 2 completely offline.")


if __name__ == "__main__":
    main()
