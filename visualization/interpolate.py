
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


def interpolate():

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

    # Load test data
    _, test_loader = get_data_loaders(batch_size=256)

    # We will interpolate between a T-shirt and an ankle boot
    targets = [0, 9]
    selected = {}

    # Find one example of each category
    with torch.no_grad():

        for images, labels in test_loader:

            for index, label in enumerate(labels):

                label = label.item()

                if label in targets and label not in selected:

                    image = images[index:index + 1].to(device)

                    mu, logvar = model.encode(image)

                    selected[label] = {
                        "image": image,
                        "latent": mu
                    }

            if len(selected) == 2:
                break

    if len(selected) != 2:
        raise RuntimeError("Could not find both target classes.")

    # Get latent endpoints
    z_start = selected[0]["latent"]
    z_end = selected[9]["latent"]

    # Generate 11 interpolation points
    steps = 11

    interpolated_images = []

    with torch.no_grad():

        for t in np.linspace(0, 1, steps):

            z = (1 - t) * z_start + t * z_end

            generated = model.decode(z)

            image = generated.cpu().numpy().reshape(28, 28)

            interpolated_images.append((t, image))

    # Plot the transition
    fig, axes = plt.subplots(
        1, steps,
        figsize=(18, 3)
    )

    for i, (t, image) in enumerate(interpolated_images):

        axes[i].imshow(image, cmap="gray")
        axes[i].set_title(f"t={t:.1f}")
        axes[i].axis("off")

    plt.suptitle(
        "MORPH - Latent Space Interpolation\n"
        "T-shirt → Ankle boot"
    )

    plt.tight_layout()

    plt.savefig(
        "interpolation.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()

    print("Interpolation complete!")
    print("Saved: interpolation.png")


if __name__ == "__main__":
    interpolate()
