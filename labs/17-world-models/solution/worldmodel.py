"""A small world model for pixels, after Ha and Schmidhuber (https://worldmodels.github.io/).

Two parts, trained one after the other:

  VAE       an image (3 x 64 x 64) becomes a 32-number latent z and back.
  Dynamics  a GRU reads (z_t, action_t) and predicts z_{t+1}.

The VAE is the "V" of their paper and the GRU is the "M". They used a mixture density
network on top of the recurrent state to model a spread of possible next latents; this
lab predicts only the mean, so a prediction that cannot know what is around the next
bend comes out blurred instead of being one of several sharp futures. The brief accepts
blurry frames. It does not accept frames that ignore the action.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

LATENT = 32
HIDDEN = 256
N_ACTIONS = 5
KL_TOLERANCE = 0.5  # nats per latent dimension that cost nothing (Ha and Schmidhuber's value)


@dataclass(frozen=True)
class VaeLoss:
    total: torch.Tensor
    recon: torch.Tensor  # squared error summed over pixels, averaged over the batch
    kl: torch.Tensor  # after the free-bits floor, summed over dimensions


class VAE(nn.Module):
    """Four stride-2 convolutions to 4 x 4 x 256, then two linear layers: mu and log-variance."""

    def __init__(self, latent: int = LATENT):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU(),
            nn.Flatten(),
        )  # fmt: skip
        self.to_mu = nn.Linear(4 * 4 * 256, latent)
        self.to_logvar = nn.Linear(4 * 4 * 256, latent)
        self.from_z = nn.Linear(latent, 4 * 4 * 256)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
        )  # fmt: skip

    def encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Images in [0, 1], shape (B, 3, 64, 64), to the mean and log-variance of z."""
        h = self.encoder(x)
        return self.to_mu(h), self.to_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.from_z(z).view(-1, 256, 4, 4))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
        return self.decode(z), mu, logvar


def vae_loss(
    x: torch.Tensor, recon: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor
) -> VaeLoss:
    """The VAE loss: squared error summed over pixels, plus the KL to a unit Gaussian.

    The KL of each latent dimension is averaged over the batch, floored at KL_TOLERANCE
    nats so that dimensions are not pushed to zero for a tiny gain, and then summed over
    the dimensions. Both terms are averaged over the batch. Returns the total and its parts.
    """
    # BEGIN SOLUTION
    recon_err = ((x - recon) ** 2).flatten(1).sum(1).mean()
    kl_per_dim = -0.5 * (1 + logvar - mu**2 - logvar.exp())
    kl = kl_per_dim.mean(0).clamp(min=KL_TOLERANCE).sum()
    return VaeLoss(recon_err + kl, recon_err, kl)
    # END SOLUTION


class Dynamics(nn.Module):
    """A GRU that reads (z_t, action_t) and predicts z_{t+1}."""

    def __init__(self, latent: int = LATENT, hidden: int = HIDDEN, n_actions: int = N_ACTIONS):
        super().__init__()
        self.n_actions = n_actions
        self.gru = nn.GRU(latent + n_actions, hidden, batch_first=True)
        self.head = nn.Linear(hidden, latent)

    def forward(
        self, z: torch.Tensor, actions: torch.Tensor, h: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict the next latent after each step of a sequence.

        z is (B, T, latent), the real latents; actions is (B, T) ints, the action taken at
        each step. Returns (B, T, latent), whose entry t is the prediction of z[t + 1], and
        the final GRU state, to continue from.
        """
        # BEGIN SOLUTION
        x = torch.cat([z, F.one_hot(actions.long(), self.n_actions).to(z.dtype)], dim=-1)
        out, h = self.gru(x, h)
        return self.head(out), h
        # END SOLUTION


def imagine(
    dynamics: Dynamics,
    z_context: torch.Tensor,
    a_context: torch.Tensor,
    a_future: torch.Tensor,
) -> torch.Tensor:
    """Run the model without looking at the real frames after the context.

    z_context (B, C, latent) and a_context (B, C) are real: the GRU reads them to fill its
    state, and its prediction after the last step is the first imagined latent, the guess
    for the frame after the context. That guess is then fed back in as the input, together
    with the first of a_future (B, K - 1), to get the next guess, and so on. Returns the K
    imagined latents, (B, K, latent). The real frames after the context are never used.
    """
    # BEGIN SOLUTION
    pred, h = dynamics(z_context, a_context)
    z = pred[:, -1:]
    out = [z]
    for k in range(a_future.shape[1]):
        z, h = dynamics(z, a_future[:, k : k + 1], h)
        out.append(z)
    return torch.cat(out, dim=1)
    # END SOLUTION
