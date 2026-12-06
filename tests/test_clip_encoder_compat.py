from types import SimpleNamespace

import torch

from backend.app.ml.clip_encoder import _project_clip_output


def test_project_clip_output_handles_transformers_model_output():
    pooled = torch.tensor([[3.0, 4.0]])
    projection = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        projection.weight.copy_(torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]))

    output = SimpleNamespace(pooler_output=pooled)
    result = _project_clip_output(output, projection, "text", torch)

    assert result.shape == (1, 3)
    assert torch.allclose(result.norm(dim=-1), torch.ones(1))


def test_project_clip_output_keeps_already_projected_tensor():
    tensor = torch.tensor([[3.0, 4.0]])
    projection = torch.nn.Identity()
    result = _project_clip_output(tensor, projection, "text", torch)

    assert torch.allclose(result, torch.tensor([[0.6, 0.8]]))


def test_project_clip_output_accepts_projected_model_output():
    projected = torch.tensor([[0.0, 2.0]])
    output = SimpleNamespace(text_embeds=projected)
    result = _project_clip_output(output, torch.nn.Identity(), "text", torch)

    assert torch.allclose(result, torch.tensor([[0.0, 1.0]]))
