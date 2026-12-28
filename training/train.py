
import torch
import os

from model.vae import VAE, vae_loss
from training.dataset import get_data_loaders


def train():

    # -------------------------
    # CONFIGURATION
    # -------------------------

    BATCH_SIZE = 128
    EPOCHS = 20
    LEARNING_RATE = 0.001

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Training on:", DEVICE)

    # -------------------------
    # LOAD DATA
    # -------------------------

    train_loader, test_loader = get_data_loaders(BATCH_SIZE)

    # -------------------------
    # INITIALISE MODEL
    # -------------------------

    model = VAE(latent_dim=2).to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Create checkpoint directory
    os.makedirs("checkpoints", exist_ok=True)

    # -------------------------
    # TRAINING LOOP
    # -------------------------

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        total_reconstruction = 0
        total_kl = 0

        for images, _ in train_loader:

            images = images.to(DEVICE)

            # Clear previous gradients
            optimizer.zero_grad()

            # Forward pass
            reconstruction, mu, logvar = model(images)

            # Calculate losses
            loss, recon_loss, kl_loss = vae_loss(
                reconstruction,
                images,
                mu,
                logvar
            )

            # Backpropagation
            loss.backward()

            # Update model parameters
            optimizer.step()

            total_loss += loss.item()
            total_reconstruction += recon_loss.item()
            total_kl += kl_loss.item()

        # Average loss per image
        dataset_size = len(train_loader.dataset)

        avg_loss = total_loss / dataset_size
        avg_recon = total_reconstruction / dataset_size
        avg_kl = total_kl / dataset_size

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Total: {avg_loss:.4f} | "
            f"Reconstruction: {avg_recon:.4f} | "
            f"KL: {avg_kl:.4f}"
        )

        # Save checkpoint
        torch.save(
            model.state_dict(),
            "checkpoints/vae_fashion_mnist.pth"
        )

    print("\nTraining completed!")

    return model


if __name__ == "__main__":
    train()
