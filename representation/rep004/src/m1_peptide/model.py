"""Monotonic-length autoencoder for sequence and common modifications."""

from __future__ import annotations

import torch
from torch import nn


class MonotonicModifiedPeptideAutoencoder(nn.Module):
    """One shared length scalar plus position-aligned chemical content.

    The decoded mask is an analytical monotonic prefix for every possible
    latent tensor.  No ground-truth mask or post-hoc projection is used by the
    decoder.
    """

    def __init__(
        self,
        aa_size: int,
        mod_size: int,
        stereo_size: int,
        n_term_size: int,
        c_term_size: int,
        max_length: int = 64,
        token_dim: int = 128,
        content_dim: int = 15,
        layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        occupancy_temperature: float = 0.35,
    ) -> None:
        super().__init__()
        self.config = {
            "aa_size": aa_size,
            "mod_size": mod_size,
            "stereo_size": stereo_size,
            "n_term_size": n_term_size,
            "c_term_size": c_term_size,
            "max_length": max_length,
            "token_dim": token_dim,
            "content_dim": content_dim,
            "layers": layers,
            "heads": heads,
            "dropout": dropout,
            "occupancy_temperature": occupancy_temperature,
            "length_parameterization": "repeated_scalar_logit_monotonic",
        }
        self.aa_embedding = nn.Embedding(aa_size, 64, padding_idx=0)
        self.mod_embedding = nn.Embedding(mod_size, 16, padding_idx=0)
        self.stereo_embedding = nn.Embedding(stereo_size, 8, padding_idx=0)
        self.n_term_embedding = nn.Embedding(n_term_size, 8)
        self.c_term_embedding = nn.Embedding(c_term_size, 8)
        self.input_fusion = nn.Linear(104, token_dim)
        self.encoder_position = nn.Parameter(torch.zeros(1, max_length, token_dim))
        encoder_block = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=token_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_block, num_layers=layers)
        self.to_content = nn.Linear(token_dim, content_dim)
        latent_dim = 1 + content_dim
        self.from_latent = nn.Linear(latent_dim, token_dim)
        self.decoder_position = nn.Parameter(torch.zeros(1, max_length, token_dim))
        decoder_block = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=heads,
            dim_feedforward=token_dim * 2,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
            activation="gelu",
        )
        self.decoder = nn.TransformerEncoder(decoder_block, num_layers=layers)
        self.decoder_norm = nn.LayerNorm(token_dim)
        self.aa_head = nn.Linear(token_dim, aa_size)
        self.mod_head = nn.Linear(token_dim, mod_size)
        self.stereo_head = nn.Linear(token_dim, stereo_size)
        flat_dim = max_length * latent_dim
        self.n_term_head = nn.Linear(flat_dim, n_term_size)
        self.c_term_head = nn.Linear(flat_dim, c_term_size)
        nn.init.normal_(self.encoder_position, std=0.02)
        nn.init.normal_(self.decoder_position, std=0.02)

    @property
    def latent_dim(self) -> int:
        return 1 + int(self.config["content_dim"])

    def length_to_scalar(self, attention_mask: torch.Tensor) -> torch.Tensor:
        length = attention_mask.sum(dim=1, keepdim=True).to(torch.float32)
        fraction = ((length - 0.5) / self.config["max_length"]).clamp(1e-5, 1 - 1e-5)
        return torch.logit(fraction)

    def scalar_to_continuous_length(self, scalar: torch.Tensor) -> torch.Tensor:
        return self.config["max_length"] * torch.sigmoid(scalar)

    def encode(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        length = batch["aa_ids"].shape[1]
        n_term = self.n_term_embedding(batch["n_term_id"])[:, None, :].expand(-1, length, -1)
        c_term = self.c_term_embedding(batch["c_term_id"])[:, None, :].expand(-1, length, -1)
        inputs = torch.cat(
            [
                self.aa_embedding(batch["aa_ids"]),
                self.mod_embedding(batch["mod_ids"]),
                self.stereo_embedding(batch["stereo_ids"]),
                n_term,
                c_term,
            ],
            dim=-1,
        )
        hidden = self.input_fusion(inputs) + self.encoder_position[:, :length]
        hidden = self.encoder(hidden, src_key_padding_mask=~batch["attention_mask"])
        content = torch.tanh(self.to_content(hidden))
        mask = batch["attention_mask"].unsqueeze(-1).to(content.dtype)
        scalar = self.length_to_scalar(batch["attention_mask"]).to(content.dtype)
        scalar = scalar[:, None, :].expand(-1, length, -1)
        return torch.cat([scalar, content * mask], dim=-1)

    def decode(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        scalar = z[..., :1].mean(dim=1, keepdim=True)
        continuous_length = self.scalar_to_continuous_length(scalar)
        positions = torch.arange(z.shape[1], device=z.device, dtype=z.dtype)[None, :, None]
        occupancy_score = (continuous_length - positions) / self.config["occupancy_temperature"]
        occupancy_probability = torch.sigmoid(occupancy_score)
        decoder_z = torch.cat(
            [scalar.expand(-1, z.shape[1], -1), z[..., 1:] * occupancy_probability], dim=-1
        )
        hidden = self.from_latent(decoder_z) + self.decoder_position[:, : z.shape[1]]
        hidden = self.decoder_norm(self.decoder(hidden))
        flat = decoder_z.flatten(1)
        return {
            "aa_logits": self.aa_head(hidden),
            "mod_logits": self.mod_head(hidden),
            "stereo_logits": self.stereo_head(hidden),
            "n_term_logits": self.n_term_head(flat),
            "c_term_logits": self.c_term_head(flat),
            "presence_logits": torch.cat([-occupancy_score, occupancy_score], dim=-1),
            "continuous_length": continuous_length[:, 0, 0],
            "occupancy_probability": occupancy_probability[..., 0],
        }

    def forward(self, batch: dict[str, torch.Tensor], latent_noise_std: float = 0.0) -> dict[str, torch.Tensor]:
        z = self.encode(batch)
        decoder_z = z
        if self.training and latent_noise_std > 0:
            scalar_noise = latent_noise_std * torch.randn(
                (z.shape[0], 1, 1), device=z.device, dtype=z.dtype
            )
            content_noise = latent_noise_std * torch.randn_like(z[..., 1:])
            content_noise = content_noise * batch["attention_mask"].unsqueeze(-1).to(z.dtype)
            decoder_z = torch.cat(
                [z[..., :1] + scalar_noise.expand(-1, z.shape[1], -1), z[..., 1:] + content_noise],
                dim=-1,
            )
        output = self.decode(decoder_z)
        output["z"] = z
        return output
