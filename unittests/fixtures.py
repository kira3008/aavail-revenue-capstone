"""Shared fixtures for the unit tests (data + test-mode models)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

DATA_DIR = os.path.join(ROOT, "data", "cs-train")


def ensure_data():
    has_json = os.path.isdir(DATA_DIR) and any(
        f.endswith(".json") for f in os.listdir(DATA_DIR))
    if not has_json:
        from generate_data import generate
        generate(out_dir=DATA_DIR)


def ensure_test_models():
    """Train the test-mode models once if they are not already on disk."""
    ensure_data()
    from model import _model_path  # noqa
    if not os.path.exists(_model_path("all", test=True)):
        from model import model_train
        model_train(data_dir=DATA_DIR, test=True)
