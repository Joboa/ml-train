import os
import time
import csv
import random
import logging
from tqdm import tqdm

import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

from datasets import CFDNPYDataset
from model import Autoencoder


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def train_autoencoder(input_h,
                      input_w,
                      latent_vector_size,
                      npy_dir,
                      sample_size=None,
                      n_epochs=50,
                      batch_size=8,
                      lr=1e-3,
                      mode="uv",
                      skip=True):

    # Logger setup
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    input_channels = 2 if mode == "uv" else 1
    output_channels = input_channels

    # Model
    autoencoder = Autoencoder(
        input_h=input_h,
        input_w=input_w,
        latent_size=latent_vector_size,
        input_channels=input_channels,
        output_channels=output_channels,
        skip=skip
    ).to(device)

    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(autoencoder.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=20, min_lr=1e-6)

    # Dataset
    dataset = CFDNPYDataset(npy_dir=npy_dir, train=True, mode=mode)
    dataset = Subset(dataset, list(range(sample_size))
                     ) if sample_size is not None else dataset
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size])
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Folder setup
    base_dir = f"training_results/latent_{latent_vector_size}_{sample_size}_{mode}"
    recon_dir = os.path.join(base_dir, "reconstructed")
    loss_dir = os.path.join(base_dir, "loss_plots")
    os.makedirs(recon_dir, exist_ok=True)
    os.makedirs(loss_dir, exist_ok=True)

    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    start_time = time.time()
    for epoch in tqdm(range(1, n_epochs + 1), desc="Training", unit="epoch"):
        # Training
        autoencoder.train()
        running_loss = 0.0
        for velocity_field, _ in train_loader:
            velocity_field = velocity_field.to(device)
            optimizer.zero_grad()
            outputs = autoencoder(velocity_field)
            loss = loss_fn(outputs, velocity_field)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * velocity_field.size(0)

        train_loss = running_loss / len(train_loader.dataset)
        train_losses.append(train_loss)

        # Validation
        autoencoder.eval()
        val_loss_total = 0.0
        with torch.no_grad():
            for velocity_field, _ in val_loader:
                velocity_field = velocity_field.to(device)
                val_loss_total += loss_fn(autoencoder(velocity_field),
                                          velocity_field).item() * velocity_field.size(0)

        val_loss = val_loss_total / len(val_loader.dataset)
        val_losses.append(val_loss)
        scheduler.step(val_loss)

        # logging.info(f"Epoch {epoch}/{n_epochs} | Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}")
        tqdm.write(
            f"Epoch {epoch}: Train Loss={train_loss:.6f}, Val Loss={val_loss:.6f}")

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = autoencoder.state_dict()
        else:
            patience_counter += 1
            if patience_counter >= 50:
                logging.info("Early stopping triggered!")
                break

        # Save reconstructed batch every 50 epochs (optional)
        if epoch % 50 == 0:
            with torch.no_grad():
                sample_inputs = next(iter(val_loader))[0].to(device)
                reconstructed = autoencoder(sample_inputs).cpu().numpy()
                np.save(os.path.join(
                    recon_dir, f"reconstructed_epoch_{epoch}.npy"), reconstructed)

    # Save best model in base folder
    torch.save(best_model_state, os.path.join(base_dir, "autoencoder.pth"))
    logging.info(f"Best model saved in {base_dir}")

    # Save loss and accuracy curves
    plt.figure()
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train Loss")
    plt.plot(range(1, len(val_losses) + 1),
             val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(os.path.join(loss_dir, "loss_curve.png"))
    plt.close()

    # Save metrics CSV
    loss_csv_path = os.path.join(loss_dir, "metrics.csv")
    with open(loss_csv_path, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Epoch", "Train Loss", "Validation Loss"])
        for epoch, (t_loss, v_loss) in enumerate(zip(train_losses, val_losses), start=1):
            writer.writerow([epoch, t_loss, v_loss])
    logging.info(f"Metrics CSV saved at {loss_csv_path}")

    end_time = time.time()
    logging.info(f"Training completed in {end_time - start_time:.2f} seconds")
