"""Rebuild the index: python ingest.py"""
from rag import ingest

if __name__ == "__main__":
    n = ingest(force=True)
    print(f"Indexed {n} chunks.")
