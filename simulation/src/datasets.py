import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import numpy as np

# -------------------------------
# CFD Dataset
# -------------------------------


class CFDWakeDataset(Dataset):
    """
    Dataset for CFD wake flow from a single .npz file containing all snapshots.

    Parameters
    ----------
    npz_file : str
        Path to the single .npz file.
    transform : callable, optional
        Transform to apply on the velocity/pressure fields.
    mode : str
        Variables to include: "uv", "uvw", "uvp", "all"
    """

    def __init__(self, npz_file, transform=None, mode="uv"):
        self.transform = transform
        self.mode = mode.lower()

        try:
            self.data = np.load(npz_file)
        except Exception as e:
            raise IOError(f"Failed to load file '{npz_file}': {e}")

        if 'u' not in self.data:
            raise KeyError("Missing 'u' field in .npz file")

        u_array = self.data['u']
        if u_array.ndim != 2:
            raise ValueError(
                f"'u' must be 2D with shape (N_points, N_snapshots), got {u_array.shape}")

        self.n_snapshots = u_array.shape[1]

    def __len__(self):
        return self.n_snapshots

    def __getitem__(self, idx):
        x = self.data['x']
        y = self.data['y']
        u = self.data['u'][:, idx]
        v = self.data['v'][:, idx]
        w = self.data['w'][:, idx] if "w" in self.data.keys() else None
        p = self.data['p'][:, idx] if "p" in self.data.keys() else None

        # Grid shape
        I = len(np.unique(x))
        J = len(np.unique(y))

        # Reshape
        u_grid = u.reshape(J, I)
        v_grid = v.reshape(J, I)
        w_grid = w.reshape(J, I) if w is not None else None
        p_grid = p.reshape(J, I) if p is not None else None

        # Original min/max from unnormalized data
        u_min, u_max = np.nanmin(u_grid), np.nanmax(u_grid)
        v_min, v_max = np.nanmin(v_grid), np.nanmax(v_grid)
        w_min, w_max = np.nanmin(w_grid), np.nanmax(
            w_grid) if w_grid is not None else None
        p_min, p_max = np.nanmin(p_grid), np.nanmax(
            p_grid) if p_grid is not None else None

        def minmax_norm(field):
            valid = ~np.isnan(field)
            # norm_field = np.full_like(field, np.nan)
            field_min = np.nanmin(field)
            field_max = np.nanmax(field)  # ignores NaNs
            norm_field = np.zeros_like(field)
            norm_field[valid] = (field[valid] - field_min) / \
                (field_max - field_min + 1e-12)
            return norm_field

        u_norm = minmax_norm(u_grid)
        v_norm = minmax_norm(v_grid)
        w_norm = minmax_norm(w_grid) if w_grid is not None else None
        p_norm = minmax_norm(p_grid) if p_grid is not None else None

        # Select mode
        if self.mode == "uv":
            field_norm = np.stack([u_norm, v_norm], axis=0)
            min_vals = np.array([u_min, v_min])
            max_vals = np.array([u_max, v_max])
        elif self.mode == "uvw":
            field_norm = np.stack([u_norm, v_norm, w_norm], axis=0)
            min_vals = np.array([u_min, v_min, w_min])
            max_vals = np.array([u_max, v_max, w_max])
        elif self.mode == "uvp":
            field_norm = np.stack([u_norm, v_norm, p_norm], axis=0)
            min_vals = np.array([u_min, v_min, p_min])
            max_vals = np.array([u_max, v_max, p_max])
        elif self.mode == "all":
            field_norm = np.stack([u_norm, v_norm, w_norm, p_norm], axis=0)
            min_vals = np.array([u_min, v_min, w_min, p_min])
            max_vals = np.array([u_max, v_max, w_max, p_max])
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

        # Apply transform if any
        if self.transform:
            field_norm = self.transform(field_norm)
        else:
            field_norm = torch.tensor(field_norm, dtype=torch.float32)

        label = torch.tensor(idx, dtype=torch.long)
        return field_norm, min_vals, max_vals, label

    @staticmethod
    def get_adaptive_transform(target_size=(250, 500)):
        """
        Resize fields to target size using bilinear interpolation.
        """
        def transform(field):
            if isinstance(field, np.ndarray):
                field = torch.tensor(field, dtype=torch.float32)
            field = field.unsqueeze(0)  # (1, C, H, W)
            resized = F.interpolate(
                field, size=target_size, mode="bilinear", align_corners=False)
            return resized.squeeze(0)
        return transform


class CFDNPYDataset(Dataset):
    def __init__(self, npy_dir, train=True, mode="uv", transform=None):
        data_type = "train" if train else "test"
        self.mode = mode
        self.transform = transform

        # Load normalized data
        self.u_data = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_data_u.npy")), dtype=torch.float32)
        self.v_data = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_data_v.npy")), dtype=torch.float32)
        self.label = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_labels.npy")), dtype=torch.long)

        # Optional: load actual min/max if needed for reconstruction
        self.u_min = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_u_min.npy")), dtype=torch.float32)
        self.u_max = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_u_max.npy")), dtype=torch.float32)
        self.v_min = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_v_min.npy")), dtype=torch.float32)
        self.v_max = torch.tensor(np.load(os.path.join(
            npy_dir, f"{data_type}_v_max.npy")), dtype=torch.float32)

    def __len__(self):
        return len(self.u_data)

    def __getitem__(self, idx):
        if self.mode == "uv":
            velocity_field = torch.stack(
                [self.u_data[idx], self.v_data[idx]], dim=0)
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        if self.transform:
            velocity_field = self.transform(velocity_field)

        label = self.label[idx]
        return velocity_field, label


if __name__ == "__main__":
    import torch
    import matplotlib.pyplot as plt

    npz_file = r"D:\datasets\LES_050_GAP_PRESSURE_500.npz"

    dataset = CFDWakeDataset(npz_file=npz_file, mode="uv")

    print(f"Number of samples: {len(dataset)}")

    sample_idx = 0
    field, _, _, label = dataset[sample_idx]

    print(f"Sample index: {label.item()}")
    print(f"Field shape: {field.shape}")  # Should be (4, J, I) for mode="all"
    print(f"Field dtype: {field.dtype}")
    print(f"Field min/max per channel:")
    for i, name in enumerate(["u", "v"]):
        ch = field[i].numpy()
        ch_min = np.nanmin(ch)
        ch_max = np.nanmax(ch)
        print(f"  {name}: min={ch_min:.4f}, max={ch_max:.4f}")

    # Optional: visualize the fields
    fig, axes = plt.subplots(1, 2, figsize=(20, 5))
    for i, name in enumerate(["u", "v"]):
        axes[i].imshow(field[i].numpy(), cmap="jet", origin="lower")
        axes[i].set_title(f"{name}-velocity")
        axes[i].axis("off")
    plt.tight_layout()
    plt.show()
