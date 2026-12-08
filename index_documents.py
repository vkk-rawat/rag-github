"""Rebuild the local FAISS index from files in data/docs/."""

import argparse
from pathlib import Path

from ask_my_docs import DEFAULT_DOCS_DIR, DEFAULT_INDEX_DIR, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the Ask My Docs search index.")
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()

    count, warnings = build_index(args.docs_dir, args.index_dir)
    for warning in warnings:
        print(f"Warning: {warning}")
    if count == 0:
        raise SystemExit("No text was indexed. Add a readable .pdf or .txt file and try again.")
    print(f"Built index with {count} chunks from {args.docs_dir}.")
    print(f"Saved FAISS index and metadata to {args.index_dir}.")


if __name__ == "__main__":
    main()
