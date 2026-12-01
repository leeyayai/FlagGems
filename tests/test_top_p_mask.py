import pytest
import torch

import flag_gems


@pytest.mark.parametrize(
    ("values", "p"),
    [
        ([2.0, 2.0, 0.0, 0.0], 0.3),
        ([2.0, 1.0, 0.0], 0.7),
        ([2.0, 1.0, 0.0], 0.0),
    ],
)
def test_top_p_mask_boundary(values, p):
    logits = torch.tensor([values], device=flag_gems.device)
    probabilities = torch.softmax(logits, dim=-1)
    sorted_probabilities, sorted_indices = probabilities.sort(
        dim=-1, descending=True, stable=True
    )
    cumulative = sorted_probabilities.cumsum(dim=-1)
    keep_count = int((cumulative < p).sum().item()) + 1
    expected_indices = sorted_indices[0, :keep_count]

    result = flag_gems.top_p_mask_(logits, torch.tensor([p], device=logits.device))

    assert result is logits
    assert torch.isfinite(result).sum().item() == keep_count
    kept_indices = torch.nonzero(torch.isfinite(result[0])).flatten().sort().values
    assert torch.equal(kept_indices, expected_indices.sort().values)