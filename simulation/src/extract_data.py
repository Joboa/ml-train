import os
import torch
import logging
from tqdm import tqdm
import numpy as np
from pathlib import Path
from datasets import CFDWakeDataset

logging.basicConfig(
    level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class CFDDataSplitterGPU:
    """
    GPU-accelerated version of CFD data splitter.
    Keeps tensors on GPU until saving to disk.
    """

    def __init__(
            self,
            npz_file,
            train_dir="train_images",
            test_dir="test_images",
            test_size=0.2,
            random_state=42,
            mode="uv",
            device="cuda"
    ):
        self.npz_file = Path(npz_file)
        self.train_dir = Path(train_dir)
        self.test_dir = Path(test_dir)
        self.test_size = test_size
        self.random_state = random_state
        self.mode = mode
        self.device = device

        if device == "cuda" and not torch.cuda.is_available():
            logger.info(
                "WARNING: CUDA requested but not available. Falling back to CPU.")
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            logger.info(f"Using GPU: {torch.cuda.get_device_name(0)}")
            logger.info(
                f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            logger.info("Using CPU")

        # os.makedirs(self.train_dir, exist_ok=True)
        # os.makedirs(self.test_dir, exist_ok=True)
        self.train_dir.mkdir(parents=True, exist_ok=True)
        self.test_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        self.dataset = CFDWakeDataset(npz_file, mode=self.mode)
        self.n_snapshots = len(self.dataset)

    def extract_uv(self):
        torch.manual_seed(self.random_state)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(self.random_state)

        logger.info(
            f"\nProcessing {self.n_snapshots} snapshots on {self.device}...")

        u_list, v_list, u_min_list, u_max_list, v_min_list, v_max_list, labels_list = [
        ], [], [], [], [], [], []

        for idx in tqdm(range(self.n_snapshots), desc="Loading snapshots", unit="snapshot"):
            field_norm, min_vals, max_vals, label = self.dataset[idx]

            # Convert to tensors and move to GPU
            if not isinstance(field_norm, torch.Tensor):
                field_norm = torch.from_numpy(field_norm)
            if not isinstance(min_vals, torch.Tensor):
                min_vals = torch.from_numpy(min_vals)
            if not isinstance(max_vals, torch.Tensor):
                max_vals = torch.from_numpy(max_vals)
            if not isinstance(label, torch.Tensor):
                label = torch.from_numpy(label) if isinstance(
                    label, np.ndarray) else torch.tensor(label)

            # Move tensors to GPU
            field_norm = field_norm.to(self.device)
            min_vals = min_vals.to(self.device)
            max_vals = max_vals.to(self.device)

            u_list.append(field_norm[0])
            v_list.append(field_norm[1])
            u_min_list.append(min_vals[0])
            u_max_list.append(max_vals[0])
            v_min_list.append(min_vals[1])
            v_max_list.append(max_vals[1])
            labels_list.append(label.to(self.device))

        logger.info(f"Stacking tensors on {self.device}...")
        u_tensor = torch.stack(u_list)
        v_tensor = torch.stack(v_list)
        labels_tensor = torch.stack(labels_list).float()
        u_min_tensor = torch.stack(u_min_list)
        u_max_tensor = torch.stack(u_max_list)
        v_min_tensor = torch.stack(v_min_list)
        v_max_tensor = torch.stack(v_max_list)

        # Clear lists to free memory
        del u_list, v_list, u_min_list, u_max_list, v_min_list, v_max_list, labels_list
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        logger.info(
            f"Splitting data (train: {1-self.test_size:.0%}, test: {self.test_size:.0%})...")
        # Train/test split using torch.randperm for GPU
        n_train = int(self.n_snapshots * (1 - self.test_size))
        indices = torch.randperm(self.n_snapshots, device=self.device)
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]

        # Index tensors
        train_u, test_u = u_tensor[train_idx], u_tensor[test_idx]
        train_v, test_v = v_tensor[train_idx], v_tensor[test_idx]
        train_labels, test_labels = labels_tensor[train_idx], labels_tensor[test_idx]
        train_u_min, test_u_min = u_min_tensor[train_idx], u_min_tensor[test_idx]
        train_u_max, test_u_max = u_max_tensor[train_idx], u_max_tensor[test_idx]
        train_v_min, test_v_min = v_min_tensor[train_idx], v_min_tensor[test_idx]
        train_v_max, test_v_max = v_max_tensor[train_idx], v_max_tensor[test_idx]

        logger.info(
            f"Saving data to disk (converting from {self.device} to CPU)...")
        # Save all as NumPy arrays (GPU to CPU)

        def save_np(path, tensor):
            npy = tensor.detach().cpu().numpy()
            return np.save(path, npy)

        save_np(self.train_dir / "train_data_u.npy", train_u)
        save_np(self.test_dir / "test_data_u.npy", test_u)
        save_np(self.train_dir / "train_data_v.npy", train_v)
        save_np(self.test_dir / "test_data_v.npy", test_v)
        save_np(self.train_dir / "train_labels.npy", train_labels)
        save_np(self.test_dir / "test_labels.npy", test_labels)
        save_np(self.train_dir / "train_u_min.npy", train_u_min)
        save_np(self.test_dir / "test_u_min.npy", test_u_min)
        save_np(self.train_dir / "train_u_max.npy", train_u_max)
        save_np(self.test_dir / "test_u_max.npy", test_u_max)
        save_np(self.train_dir / "train_v_min.npy", train_v_min)
        save_np(self.test_dir / "test_v_min.npy", test_v_min)
        save_np(self.train_dir / "train_v_max.npy", train_v_max)
        save_np(self.test_dir / "test_v_max.npy", test_v_max)

        logger.info("\nCFD data split complete!")
        logger.info(
            f"   Train: {train_u.shape[0]} samples | Test: {test_u.shape[0]} samples")
        logger.info(
            f"   Data saved to: {self.train_dir}/ and {self.test_dir}/")

        return (train_u, train_v, train_labels), (test_u, test_v, test_labels)


if __name__ == "__main__":
    import sys

    current_dir = Path.cwd()
    train_path = current_dir / "train_images"
    test_path = current_dir / "test_images"

    def is_empty_or_missing(path: Path) -> bool:
        return not path.exists() or not any(path.iterdir())

    if is_empty_or_missing(train_path) or is_empty_or_missing(test_path):
        logger.info("Running split train/test...")
        npz_file = current_dir / "PIV_050_GAP_50_FINAL.npz"
        try:
            splitter = CFDDataSplitterGPU(npz_file)
            (train_u, train_v, train_labels), (test_u,
                                               test_v, test_labels) = splitter.extract_uv()
        except Exception as e:
            logger.error(f"Error during data splitting: {e}")
            sys.exit(1)
    else:
        logger.info("Train and test images already exist. Exiting..")
        sys.exit(0)
