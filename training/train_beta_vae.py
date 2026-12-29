
import torch
import os

from model.vae import VAE, vae_loss
from training.dataset import get_data_loaders


def train():

    BATCH_SIZE = 128
    EPOCHS = 20
    LEARNING_RATE = 0.001

    # Our experimental beta value
    BETA = 4.0

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)
    print("Beta:", BETA)

    train_loader, _ = get_data_loaders(BATCH_SIZE)

    model = VAE(latent_dim=2).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    os.makedirs("checkpoints", exist_ok=True)

    history = []

    for epoch in range(EPOCHS):

        model.train()

        total_loss = 0
        total_recon = 0
        total_kl = 0

        for images, _ in train_loader:

            images = images.to(device)

            optimizer.zero_grad()

            reconstruction, mu, logvar = model(images)

            loss, recon, kl = vae_loss(
                reconstruction,
                images,
                mu,
                logvar,
                beta=BETA
            )

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_recon += recon.item()
            total_kl += kl.item()

        n = len(train_loader.dataset)

        avg_loss = total_loss / n
        avg_recon = total_recon / n
        avg_kl = total_kl / n

        history.append({
            "total": avg_loss,
            "reconstruction": avg_recon,
            "kl": avg_kl
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Total: {avg_loss:.2f} | "
            f"Recon: {avg_recon:.2f} | "
            f"KL: {avg_kl:.2f}"
        )

    torch.save(
        model.state_dict(),
        "checkpoints/vae_beta4.pth"
    )

    print("\nBeta-VAE training completed!")

    return history


if __name__ == "__main__":
    train()
