"""
download_models.py

Downloads model files from S3 into the models/ directory.

Usage:
    python scripts/download_models.py --bucket <s3-bucket-name>

Files downloaded:
    models/trigram.pkl           — trigram language model
    models/base_model.pt         — LSTM language model checkpoint
    models/vocab.pkl             — LSTM vocabulary
    models/hi_hdtb-ud-train.conllu — HUTB treebank for PCFG induction

The S3 bucket and key prefix are configured below or passed via --bucket.
"""

import argparse
import os
import sys

try:
    import boto3
except ImportError:
    print("boto3 not installed. Run: pip install boto3")
    sys.exit(1)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")

S3_KEYS = {
    "trigram.pkl":            "models/trigram.pkl",
    "base_model.pt":          "models/base_model.pt",
    "vocab.pkl":              "models/vocab.pkl",
    "hi_hdtb-ud-train.conllu": "models/hi_hdtb-ud-train.conllu",
}


def download(bucket: str):
    os.makedirs(MODELS_DIR, exist_ok=True)
    s3 = boto3.client("s3")
    for filename, s3_key in S3_KEYS.items():
        dest = os.path.join(MODELS_DIR, filename)
        if os.path.exists(dest):
            print(f"  {filename} already exists — skipping")
            continue
        print(f"  Downloading s3://{bucket}/{s3_key} → {dest}")
        s3.download_file(bucket, s3_key, dest)
        print(f"    Done.")
    print("\nAll models ready.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", required=True, help="S3 bucket name")
    args = parser.parse_args()
    download(args.bucket)
