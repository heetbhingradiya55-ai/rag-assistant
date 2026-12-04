"""Use a throwaway data directory so tests never touch real uploads."""
import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="rag_test_")
