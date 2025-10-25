import os
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import logging

from model import Autoencoder
from datasets import CFDNPYDataset


def run_inference(input_h, input_w, latent_size, sample_size, npy_dir="test_images",
                  model_dir="training_results", batch_size=32, mode="uv", skip=True):
    """
    Run inference using trained autoencoder models on CFD NPY datasets.
    Saves reconstructed snapshots as .npy files.
    """
    logging.info(f"Running inference on device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(npy_dir, exist_ok=True)

    # Determine input/output channels
    input_channels = 2 if mode == "uv" else 1
    output_channels = input_channels

 
    logging.info(f"Running inference for latent vector size: {latent_size} {sample_size}, mode: {mode}")

    # Load trained model
    model_path = os.path.join(model_dir, f"latent_{latent_size}_{sample_size}_{mode}", "autoencoder.pth")

    autoencoder = Autoencoder(
        input_h=input_h,
        input_w=input_w,
        latent_size=latent_size,
        input_channels=input_channels,
        output_channels=output_channels,
        skip=skip
    ).to(device)

    autoencoder.load_state_dict(torch.load(model_path,weights_only=True, map_location=device))
    autoencoder.eval()

    # Load test dataset
    dataset = CFDNPYDataset(npy_dir=npy_dir, train=False, mode=mode)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    reconstructed_snapshots = []

    with torch.no_grad():
        for velocity_field, _ in tqdm(dataloader, desc=f"Inference Latent {latent_size} {sample_size}", unit="batch"):
            velocity_field = velocity_field.to(device)
            outputs = autoencoder(velocity_field)
            reconstructed_snapshots.append(outputs.cpu().numpy())

    reconstructed_snapshots = np.concatenate(reconstructed_snapshots, axis=0)

    # Save reconstructed fields
    save_dir = os.path.join(npy_dir, f"reconstructed_latent_{latent_size}_{sample_size}_{mode}")
    os.makedirs(save_dir, exist_ok=True)

    if mode == "uv":
        np.save(os.path.join(save_dir, f"reconstructed_u.npy"), reconstructed_snapshots[:, 0, :, :])
        np.save(os.path.join(save_dir, f"reconstructed_v.npy"), reconstructed_snapshots[:, 1, :, :])

    logging.info(f"Saved reconstructed fields for latent size {latent_size} {sample_size} in {mode} mode at {save_dir}")
