"""pytest options for the board tests."""


def pytest_addoption(parser):
    # tests/test_engine.py reads it: pytest tests/test_engine.py --hbm /path/to/model.hbm
    parser.addoption("--hbm", default=None, help="model file for tests/test_engine.py")
