
import torch
import torch.nn.functional as F

from model.vae import VAE
from training.dataset import get_data_loaders


MODELS = {
    "Standard VAE (beta=1)": "checkpoints/vae_fashion_mnist.pth",
    "Beta-VAE (beta=2)": "checkpoints/vae_beta2.pth",
    "Beta-VAE (beta=4)": "checkpoints/vae_beta4.pth",
}


def evaluate(model, test_loader, device):

    model.eval()

    total_reconstruction = 0.0
    total_kl = 0.0
    total_images = 0

    with torch.no_grad():

        for images, _ in test_loader:

            images = images.to(device)

            # Encode into latent distribution
            mu, logvar = model.encode(images)

            # Deterministic reconstruction using latent mean
            reconstruction = model.decode(mu)

            x = images.view(images.size(0), -1)
            reconstruction = reconstruction.view(images.size(0), -1)

            # Reconstruction loss
            recon_loss = F.binary_cross_entropy(
                reconstruction,
                x,
                reduction="sum"
            )

            # KL divergence
            kl_loss = -0.5 * torch.sum(
                1 + logvar - mu.pow(2) - logvar.exp()
            )

            total_reconstruction += recon_loss.item()
            total_kl += kl_loss.item()
            total_images += images.size(0)

    avg_recon = total_reconstruction / total_images
    avg_kl = total_kl / total_images

    return avg_recon, avg_kl


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Evaluation device:", device)

    _, test_loader = get_data_loaders(batch_size=256)

    results = {}

    for name, checkpoint in MODELS.items():

        print(f"\nEvaluating {name}...")

        model = VAE(latent_dim=2).to(device)

        model.load_state_dict(
            torch.load(checkpoint, map_location=device)
        )

        recon, kl = evaluate(model, test_loader, device)

        results[name] = (recon, kl)

    print("\n" + "=" * 75)
    print("MORPH MODEL EVALUATION")
    print("=" * 75)

    print(
        f"{'Model':<27}"
        f"{'Recon/image':>16}"
        f"{'KL/image':>14}"
        f"{'Objective β=1':>18}"
    )

    for name, (recon, kl) in results.items():

        objective_beta1 = recon + kl

        print(
            f"{name:<27}"
            f"{recon:>16.2f}"
            f"{kl:>14.2f}"
            f"{objective_beta1:>18.2f}"
        )


if __name__ == "__main__":
    main()
