import pytest
import torch


def pytest_collection_modifyitems(config, items):
    # device_count too: with CUDA_VISIBLE_DEVICES="" is_available() can still be True.
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        return
    skip = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if "cuda" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def results_dir(tmp_path):
    d = tmp_path / "results"
    d.mkdir()
    return d
