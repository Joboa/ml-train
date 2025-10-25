import argparse

# Default config for CFD velocity field data
CONFIG = {
    "latent_vector_sizes": [8, 16, 32, 64, 128],
    "datasets": {
        "file_path": "./",
        "npy_dir": "train_images",
        "num_snapshots": 100,
        "input_h": 150,
        "input_w": 200,
        "data_type": "CFD",
        "sample_sizes": [1600, 3200, 6400],
    },
    "hyperparameters": {
        "learning_rate": 0.001,
        "epochs": 400,
        "batch_size": 32,
        "weight_decay": 1e-4
    },
    "operation": "both",                     # Options: "train", "inference", "both"
    "mode": "uv",
    "skip": True
    # Only 'uv' for CFD
}


def get_args():
    parser = argparse.ArgumentParser(
        description="Train and/or run inference on autoencoder for CFD data."
    )

    # Operation mode
    parser.add_argument(
        "--operation", type=str, choices=["train", "inference", "both"],
        default=CONFIG["operation"], help="Choose 'train', 'inference', or 'both'."
    )

    # Mode (only uv)
    parser.add_argument("--data_mode", type=str, choices=["uv"],
                        default="uv", help="Type of velocity data to use")

    # Dataset info
    parser.add_argument("--data_path", type=str,
                        default=CONFIG["datasets"]["file_path"])
    parser.add_argument("--npy_dir", type=str,
                        default=CONFIG["datasets"]["npy_dir"])
    parser.add_argument("--num_snapshots", type=int,
                        default=CONFIG["datasets"]["num_snapshots"])
    parser.add_argument("--h", type=int, default=CONFIG["datasets"]["input_h"])
    parser.add_argument("--w", type=int, default=CONFIG["datasets"]["input_w"])
    parser.add_argument("--data_type", type=str,
                        default=CONFIG["datasets"]["data_type"])
    parser.add_argument("--sample_sizes", type=int, nargs="+",
                        default=CONFIG["datasets"]["sample_sizes"])

    # Training hyperparameters
    parser.add_argument("--latent_sizes", type=int, nargs="+",
                        default=CONFIG["latent_vector_sizes"])
    parser.add_argument("--num_epochs", type=int,
                        default=CONFIG["hyperparameters"]["epochs"])
    parser.add_argument("--batch_size", type=int,
                        default=CONFIG["hyperparameters"]["batch_size"])
    parser.add_argument("--learning_rate", type=float,
                        default=CONFIG["hyperparameters"]["learning_rate"])
    parser.add_argument("--weight_decay", type=float,
                        default=CONFIG["hyperparameters"]["weight_decay"])

    # Model options
    parser.add_argument("--skip", action="store_true",
                        help="Use skip connections if available.")

    return parser.parse_args()
