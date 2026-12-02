import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fewstep.runlog import set_numerics  # noqa: E402

gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")


@pytest.fixture(scope="session")
def sampler():
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    from fewstep.model import load_model
    from fewstep.solver import Sampler

    set_numerics("fp32")
    model, config = load_model("cuda")
    return Sampler(model, config)
