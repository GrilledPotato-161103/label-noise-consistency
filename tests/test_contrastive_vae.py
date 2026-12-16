"""Contrastive geometry and finite-variance heavy-tailed VAE checks."""

import pytest
import torch

from src.models.components.cluster_vae import CIFARClusterVAE, supervised_contrastive
from src.models.phase1_module import Phase1VAELitModule


def test_contrastive_geometry_scale_invariance_and_stability() -> None:
    """Same-class neighbors lower loss; the normalization removes arbitrary latent scale."""
    embeddings = torch.tensor([[3.0, 0.0], [2.9, 0.1], [0.0, 3.0], [0.1, 2.9]], requires_grad=True)
    labels = torch.tensor([0, 0, 1, 1])
    loss = supervised_contrastive(embeddings, labels)
    assert loss < supervised_contrastive(embeddings, torch.tensor([0, 1, 0, 1]))
    torch.testing.assert_close(loss, supervised_contrastive(100 * embeddings, labels))
    loss.backward()
    assert embeddings.grad is not None and embeddings.grad.isfinite().all()
    assert supervised_contrastive(embeddings, labels, 1e-4).isfinite()
    assert supervised_contrastive(embeddings, torch.arange(4)) == 0
    assert supervised_contrastive(embeddings[:1], labels[:1]) == 0
    with pytest.raises(ValueError):
        supervised_contrastive(embeddings, labels, 0)


def test_student_posterior_variance_and_tails() -> None:
    """The t candidate relaxes tail decay while preserving exported posterior variance."""
    vae = CIFARClusterVAE(4, 4, posterior_family="student_t", student_df=8)
    mu = torch.zeros(8, 4)
    logvar = torch.full_like(mu, 0.7)
    posterior = vae.student_posterior(mu, logvar)
    torch.testing.assert_close(posterior.variance, logvar.exp())
    torch.testing.assert_close(posterior.mean, mu)
    unit = vae.student_posterior(mu, torch.zeros_like(mu))
    normal = torch.distributions.Normal(mu, torch.ones_like(mu))
    assert bool(
        (unit.log_prob(torch.full_like(mu, 5)) > normal.log_prob(torch.full_like(mu, 5))).all()
    )
    assert vae.sample_prior(mu).shape == mu.shape
    for invalid in (1.0, 2.0, float("inf")):
        with pytest.raises(ValueError):
            CIFARClusterVAE(4, 4, posterior_family="student_t", student_df=invalid)


@pytest.mark.parametrize("family", ["gaussian", "student_t"])
def test_contrastive_objective_gradients_and_checkpoint(family: str, tmp_path) -> None:
    """The replacement loss differentiates through the complete generative architecture."""
    torch.manual_seed(42)
    model = Phase1VAELitModule(
        base_channels=4, latent_dim=4, clustering_loss="contrastive", posterior_family=family
    )
    images = torch.rand(6, 3, 32, 32)
    labels = torch.tensor([0, 0, 1, 1, 2, 2])
    losses = model.objective(images, labels)
    losses["loss"].backward()
    assert all(value.isfinite() for value in losses.values())
    assert all(
        parameter.grad is None or parameter.grad.isfinite().all()
        for parameter in model.parameters()
    )
    model.eval()
    reconstruction, mu, _logvar, latent = model(images)
    torch.testing.assert_close(mu, latent)
    torch.testing.assert_close(reconstruction, model(images)[0])
    path = tmp_path / "state.pt"
    torch.save({"state_dict": model.state_dict(), "hparams": dict(model.hparams)}, path)
    state = torch.load(path, weights_only=True)
    restored = Phase1VAELitModule(**state["hparams"])
    restored.load_state_dict(state["state_dict"])
    restored.eval()
    torch.testing.assert_close(reconstruction, restored(images)[0])
