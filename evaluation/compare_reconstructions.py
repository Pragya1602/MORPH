
import torch
import matplotlib.pyplot as plt

from model.vae import VAE
from training.dataset import get_data_loaders


MODELS = {
    "VAE (beta=1)": "checkpoints/vae_fashion_mnist.pth",
    "VAE (beta=2)": "checkpoints/vae_beta2.pth",
    "VAE (beta=4)": "checkpoints/vae_beta4.pth"
}


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    _, test_loader = get_data_loaders(batch_size=8)

    images, labels = next(iter(test_loader))
    images = images.to(device)

    fig, axes = plt.subplots(
        4, 8, figsize=(15, 8)
    )

    # First row: original images
    for i in range(8):

        axes[0, i].imshow(
            images[i].cpu().squeeze(),
            cmap="gray"
        )

        axes[0, i].axis("off")

    axes[0, 0].set_ylabel("Original", fontsize=11)

    # Remaining rows: model reconstructions
    for row, (name, checkpoint) in enumerate(MODELS.items(), start=1):

        model = VAE(latent_dim=2).to(device)

        model.load_state_dict(
            torch.load(checkpoint, map_location=device)
        )

        model.eval()

        with torch.no_grad():

            mu, logvar = model.encode(images)

            # Deterministic reconstruction
            reconstruction = model.decode(mu)

        reconstruction = reconstruction.cpu().reshape(-1, 28, 28)

        for i in range(8):

            axes[row, i].imshow(
                reconstruction[i],
                cmap="gray"
            )

            axes[row, i].axis("off")

        axes[row, 0].set_ylabel(name, fontsize=11)

    plt.suptitle(
        "MORPH: Reconstruction Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        "model_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("Saved model_comparison.png")


if __name__ == "__main__":
    main()
