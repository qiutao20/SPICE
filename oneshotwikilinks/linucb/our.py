from __future__ import annotations

import torch

from hints import hint_prior_from_distribution


def add_hint_prior(
    base_scores: torch.Tensor,
    hint_distribution: torch.Tensor,
    *,
    lambda_hint: float,
    epsilon_prior: float,
) -> torch.Tensor:
    prior = hint_prior_from_distribution(
        hint_distribution, epsilon_prior=epsilon_prior, fallback_zero=True
    )
    return base_scores + float(lambda_hint) * prior
