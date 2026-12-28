
import torch
import matplotlib.pyplot as plt

from model.vae import VAE
from training.dataset import get_data_loaders


def reconstruct_images():

    # Select device
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Load trained model
    model = VAE(latent_dim=2).to(device)

    model.load_state_dict(
        torch.load(
            "checkpoints/vae_fashion_mnist.pth",
            map_location=device
        )
    )

    model.eval()

    # Load test dataset
    _, test_loader = get_data_loaders(batch_size=8)

    images, labels = next(iter(test_loader))
    images = images.to(device)

    # Reconstruct images
    with torch.no_grad():

        reconstruction, mu, logvar = model(images)

    # Move tensors to CPU for plotting
    images = images.cpu()
    reconstruction = reconstruction.cpu()

    # Display original and reconstructed images
    fig, axes = plt.subplots(2, 8, figsize=(14, 4))

    for i in range(8):

        # Original image
        axes[0, i].imshow(
            images[i].squeeze(),
            cmap="gray"
        )

        axes[0, i].set_title("Original")
        axes[0, i].axis("off")

        # Reconstructed image
        axes[1, i].imshow(
            reconstruction[i].reshape(28, 28),
            cmap="gray"
        )

        axes[1, i].set_title("Reconstructed")
        axes[1, i].axis("off")

    plt.suptitle("MORPH - VAE Reconstruction Results")
    plt.tight_layout()

    plt.savefig(
        "reconstruction_results.png",
        dpi=150
    )

    plt.show()

    print("Reconstruction visualisation complete!")
    print("Saved: reconstruction_results.png")


if __name__ == "__main__":
    reconstruct_images()
