"""Use a throwaway data directory so tests never touch real uploads."""
import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="rag_test_")
os.environ["EMBEDDING_BACKEND"] = "hash"  # fast offline stand-in; real model runs in the app
os.environ["LLM_PROVIDER"] = "fake"  # no real LLM calls in tests
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"  # off by default; test_security turns it on explicitly
