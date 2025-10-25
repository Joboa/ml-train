import os
import torch
from tqdm import tqdm
import numpy as np
from datasets import CFDWakeDataset


class CFDDataSplitterGPU:
    """
    GPU-accelerated version of CFD data splitter.
    Keeps tensors on GPU until saving to disk.
    """

    def __init__(self, npz_file, train_dir="train_images", test_dir="test_images",
                 test_size=0.2, random_state=42, mode="uv", device="cuda"):
        self.npz_file = npz_file
        self.train_dir = train_dir
        self.test_dir = test_dir
        self.test_size = test_size
        self.random_state = random_state
        self.mode = mode

        if device == "cuda" and not torch.cuda.is_available():
            print("WARNING: CUDA requested but not available. Falling back to CPU.")
            self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cuda":
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")
            print(
                f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        else:
            print("Using CPU")

        os.makedirs(self.train_dir, exist_ok=True)
        os.makedirs(self.test_dir, exist_ok=True)

        # Load dataset
        self.dataset = CFDWakeDataset(npz_file, mode=self.mode)
        self.n_snapshots = len(self.dataset)

    def extract_uv(self):
        torch.manual_seed(self.random_state)
        if self.device.type == "cuda":
            torch.cuda.manual_seed(self.random_state)

        print(f"\nProcessing {self.n_snapshots} snapshots on {self.device}...")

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

        print(f"Stacking tensors on {self.device}...")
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

        print(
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

        print(f"Saving data to disk (converting from {self.device} to CPU)...")
        # Save all as NumPy arrays (GPU to CPU)

        def save_np(path, tensor):
            npy = tensor.detach().cpu().numpy()
            return np.save(path, npy)

        save_np(os.path.join(self.train_dir, "train_data_u.npy"), train_u)
        save_np(os.path.join(self.test_dir, "test_data_u.npy"), test_u)
        save_np(os.path.join(self.train_dir, "train_data_v.npy"), train_v)
        save_np(os.path.join(self.test_dir, "test_data_v.npy"), test_v)
        save_np(os.path.join(self.train_dir, "train_labels.npy"), train_labels)
        save_np(os.path.join(self.test_dir, "test_labels.npy"), test_labels)
        save_np(os.path.join(self.train_dir, "train_u_min.npy"), train_u_min)
        save_np(os.path.join(self.test_dir, "test_u_min.npy"), test_u_min)
        save_np(os.path.join(self.train_dir, "train_u_max.npy"), train_u_max)
        save_np(os.path.join(self.test_dir, "test_u_max.npy"), test_u_max)
        save_np(os.path.join(self.train_dir, "train_v_min.npy"), train_v_min)
        save_np(os.path.join(self.test_dir, "test_v_min.npy"), test_v_min)
        save_np(os.path.join(self.train_dir, "train_v_max.npy"), train_v_max)
        save_np(os.path.join(self.test_dir, "test_v_max.npy"), test_v_max)

        print("\nCFD data split complete!")
        print(
            f"   Train: {train_u.shape[0]} samples | Test: {test_u.shape[0]} samples")
        print(f"   Data saved to: {self.train_dir}/ and {self.test_dir}/")

        return (train_u, train_v, train_labels), (test_u, test_v, test_labels)


if __name__ == "__main__":
    npz_file = "./PIV_PCW_2000.npz"
    splitter = CFDDataSplitterGPU(npz_file)
    (train_u, train_v, train_labels), (test_u,
                                       test_v, test_labels) = splitter.extract_uv()
