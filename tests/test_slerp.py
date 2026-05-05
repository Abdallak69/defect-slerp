import torch

from defectslerp.interpolation import slerp


def test_slerp_endpoints() -> None:
    v0 = torch.tensor([1.0, 0.0])
    v1 = torch.tensor([0.0, 1.0])

    assert torch.allclose(slerp(v0, v1, 0.0), v0)
    assert torch.allclose(slerp(v0, v1, 1.0), v1)


def test_slerp_midpoint_norm_for_orthogonal_unit_vectors() -> None:
    v0 = torch.tensor([1.0, 0.0])
    v1 = torch.tensor([0.0, 1.0])

    midpoint = slerp(v0, v1, 0.5)

    assert torch.allclose(torch.linalg.vector_norm(midpoint), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(midpoint, torch.tensor([2**-0.5, 2**-0.5]), atol=1e-6)


def test_slerp_parallel_falls_back_to_lerp() -> None:
    v0 = torch.tensor([1.0, 1.0])
    v1 = torch.tensor([2.0, 2.0])

    out = slerp(v0, v1, 0.5)

    assert torch.allclose(out, torch.tensor([1.5, 1.5]))


def test_slerp_zero_norm_falls_back_to_lerp() -> None:
    v0 = torch.tensor([0.0, 0.0])
    v1 = torch.tensor([2.0, 2.0])

    out = slerp(v0, v1, 0.5)

    assert torch.allclose(out, torch.tensor([1.0, 1.0]))


def test_slerp_antipodal_falls_back_to_lerp() -> None:
    v0 = torch.tensor([1.0, 0.0])
    v1 = torch.tensor([-1.0, 0.0])

    out = slerp(v0, v1, 0.5)

    assert torch.allclose(out, torch.tensor([0.0, 0.0]))


def test_slerp_batched_t_broadcasts_per_row() -> None:
    v0 = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    v1 = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    t = torch.tensor([0.0, 1.0])

    out = slerp(v0, v1, t)

    assert torch.allclose(out, torch.tensor([[1.0, 0.0], [1.0, 0.0]]))
