import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))


@pytest.fixture(scope="session")
def small_world():
    from linkage import synth
    return synth.generate(500, seed=11)


@pytest.fixture(scope="session")
def small_data(small_world):
    from linkage import model
    return model.build(small_world)
