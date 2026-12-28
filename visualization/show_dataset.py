
import matplotlib.pyplot as plt  # pyright: ignore[reportMissingModuleSource]
from training.dataset import get_data_loaders

# Fashion-MNIST class names
classes = [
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


def show_images():

    # Load our dataset
    train_loader, _ = get_data_loaders(batch_size=16)

    # Get one batch
    images, labels = next(iter(train_loader))

    # Create a 4x4 grid
    fig, axes = plt.subplots(4, 4, figsize=(8, 8))

    for i, ax in enumerate(axes.flat):

        # Display image
        ax.imshow(images[i].squeeze(), cmap="gray")

        # Display corresponding label
        ax.set_title(classes[labels[i].item()])

        ax.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    show_images()
