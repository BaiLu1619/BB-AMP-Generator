from pathlib import Path

import torch

from m1_peptide.model import MonotonicModifiedPeptideAutoencoder


def make_model() -> MonotonicModifiedPeptideAutoencoder:
    return MonotonicModifiedPeptideAutoencoder(22, 14, 4, 9, 2, dropout=0.0)


def test_length_round_trip_and_shapes():
    model = make_model().eval()
    mask = torch.zeros(3, 64, dtype=torch.bool)
    mask[0, :7] = True
    mask[1, :31] = True
    mask[2, :64] = True
    scalar = model.length_to_scalar(mask)
    assert torch.allclose(model.scalar_to_continuous_length(scalar), torch.tensor([[6.5], [30.5], [63.5]]))
    z = scalar[:, None, :].expand(-1, 64, -1)
    z = torch.cat([z, torch.zeros(3, 64, 15)], dim=-1)
    output = model.decode(z)
    assert output["presence_logits"].argmax(-1).sum(1).tolist() == [7, 31, 64]
    assert output["aa_logits"].shape == (3, 64, 22)


def test_every_arbitrary_latent_decodes_to_prefix_mask():
    model = make_model().eval()
    z = torch.randn(512, 64, 16)
    masks = model.decode(z)["presence_logits"].argmax(-1)
    assert torch.all(masks[:, 1:] <= masks[:, :-1])


def test_project_layout_exists():
    root = Path(__file__).resolve().parents[1]
    assert (root / "configs/rep004.json").exists()
    assert (root / "scripts/train_rep004.py").exists()
    assert (root / "scripts/evaluate_rep004.py").exists()


def test_checkpoint_config_can_be_reconstructed():
    model = make_model()
    config = dict(model.config)
    config.pop("length_parameterization", None)
    restored = MonotonicModifiedPeptideAutoencoder(**config)
    assert restored.latent_dim == model.latent_dim
