
import torch
import matplotlib.pyplot as plt
import numpy as np

from model.vae import VAE
from training.dataset import get_data_loaders


CLASSES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot"
]


def load_model(device):

    model = VAE(latent_dim=2).to(device)

    model.load_state_dict(
        torch.load(
            "checkpoints/vae_fashion_mnist.pth",
            map_location=device
        )
    )

    model.eval()

    return model


def plot_latent_space(model, test_loader, device):

    latent_points = []
    all_labels = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)

            # Encode images into latent distributions
            mu, logvar = model.encode(images)

            # Use mean for a stable visualisation
            latent_points.append(mu.cpu().numpy())
            all_labels.append(labels.numpy())

    latent_points = np.concatenate(latent_points)
    all_labels = np.concatenate(all_labels)

    plt.figure(figsize=(10, 8))

    scatter = plt.scatter(
        latent_points[:, 0],
        latent_points[:, 1],
        c=all_labels,
        cmap="tab10",
        s=5,
        alpha=0.6
    )

    plt.colorbar(scatter, ticks=range(10))

    plt.title("MORPH - 2D Latent Space")
    plt.xlabel("Latent Dimension 1")
    plt.ylabel("Latent Dimension 2")
    plt.grid(alpha=0.2)

    plt.savefig("latent_space.png", dpi=150)
    plt.show()

    print("Saved latent space plot: latent_space.png")


def generate_images(model, device):

    # Generate coordinates across the latent space
    grid_size = 15

    values = np.linspace(-3, 3, grid_size)

    figure, axes = plt.subplots(
        grid_size,
        grid_size,
        figsize=(12, 12)
    )

    with torch.no_grad():

        for i, y in enumerate(values):

            for j, x in enumerate(values):

                # Create a 2D latent vector
                z = torch.tensor(
                    [[x, y]],
                    dtype=torch.float32,
                    device=device
                )

                # Decode latent vector into an image
                generated = model.decode(z)

                image = generated.cpu().numpy().reshape(28, 28)

                axes[i, j].imshow(image, cmap="gray")
                axes[i, j].axis("off")

    plt.suptitle("MORPH - Latent Space Image Generation")
    plt.tight_layout()

    plt.savefig("generated_grid.png", dpi=150)
    plt.show()

    print("Saved generated image grid: generated_grid.png")


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    model = load_model(device)

    _, test_loader = get_data_loaders(batch_size=256)

    print("\nPlotting latent space...")
    plot_latent_space(model, test_loader, device)

    print("\nGenerating images...")
    generate_images(model, device)


if __name__ == "__main__":
    main()
