import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import logging
from config import get_args

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 14

args = get_args()
plot_dir = "plot_results"
os.makedirs(plot_dir, exist_ok=True)
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s')


def plot_velocity_fields(latent_sizes, sample_sizes, mode="uv"):
    """
    Plot actual vs reconstructed u and v velocity fields and error fields for CFD data.
    Saves contour plots for each snapshot.
    """
    actual_u = np.load("test_images/test_data_u.npy")
    actual_v = np.load("test_images/test_data_v.npy")

    contour_cmap = "viridis"
    error_cmap = "viridis"

    # Plot dimensions
    H, W = actual_u.shape[1], actual_u.shape[2]
    diameter = 0.05
    shift_x, shift_y = 0.34, 1.08
    x_min, x_max = 0.0007442295901 / diameter, 0.14433676 / diameter
    y_min, y_max = 0.0008755642339 / diameter, 0.1080446243 / diameter
    x_min += shift_x
    x_max += shift_x
    y_min -= shift_y
    y_max -= shift_y

    u_min, u_max = actual_u.min(), actual_u.max()
    v_min, v_max = actual_v.min(), actual_v.max()

    for latent_size in latent_sizes:
        for sample_size in sample_sizes:
            u_file = f"test_images/reconstructed_latent_{latent_size}_{sample_size}_{mode}/reconstructed_u.npy"
            v_file = f"test_images/reconstructed_latent_{latent_size}_{sample_size}_{mode}/reconstructed_v.npy"

            if not os.path.exists(u_file) or not os.path.exists(v_file):
                logging.warning(
                    f"Skipping latent {latent_size}, sample size {sample_size}: reconstructed files missing")
                continue

            reconstructed_u = np.load(u_file)
            reconstructed_v = np.load(v_file)
            error_u = actual_u - reconstructed_u
            error_v = actual_v - reconstructed_v
            error_min, error_max = -0.4, 0.4

            save_folder = os.path.join(
                "contour_plots", f"latent_{latent_size}_{sample_size}_{mode}")
            os.makedirs(save_folder, exist_ok=True)

            for i in range(args.num_snapshots):
                # Plot u component
                fig_u, axes_u = plt.subplots(1, 3, figsize=(15, 5))
                ax1, ax2, ax3 = axes_u
                ax1.imshow(actual_u[i], cmap=contour_cmap, origin='lower',
                           extent=[x_min, x_max, y_min, y_max], vmin=u_min, vmax=u_max)
                ax1.set_ylabel("y/d", fontsize=14, fontstyle="italic")
                ax1.set_title(f"Actual u (Snapshot {i+1})")

                ax2.imshow(reconstructed_u[i], cmap=contour_cmap, origin='lower',
                           extent=[x_min, x_max, y_min, y_max], vmin=u_min, vmax=u_max)
                ax2.set_title(f"Reconstructed u (Snapshot {i+1})")

                ax3.imshow(error_u[i], cmap=error_cmap, origin='lower',
                           extent=[x_min, x_max, y_min, y_max], vmin=error_min, vmax=error_max)
                ax3.set_title(f"Error u (Snapshot {i+1})")

                cbar_ax_u = fig_u.add_axes([0.15, 0.88, 0.7, 0.02])
                fig_u.colorbar(
                    ax1.images[0], cax=cbar_ax_u, orientation="horizontal", label="Velocity")
                fig_u.tight_layout()
                fig_u.savefig(os.path.join(
                    save_folder, f"u_snapshot_{i+1}.png"), dpi=300)
                plt.close(fig_u)

                # Plot v component
                fig_v, axes_v = plt.subplots(1, 3, figsize=(15, 5))
                ax4, ax5, ax6 = axes_v
                ax4.imshow(actual_v[i], cmap=contour_cmap, origin='lower',
                           extent=[x_min, x_max, y_min, y_max], vmin=v_min, vmax=v_max)
                ax4.set_ylabel("y/d", fontsize=14, fontstyle="italic")
                ax4.set_title(f"Actual v (Snapshot {i+1})")

                ax5.imshow(reconstructed_v[i], cmap=contour_cmap, origin='lower',
                           extent=[x_min, x_max, y_min, y_max], vmin=v_min, vmax=v_max)
                ax5.set_title(f"Reconstructed v (Snapshot {i+1})")

                ax6.imshow(error_v[i], cmap=error_cmap, origin='lower',
                           extent=[x_min, x_max, y_min, y_max], vmin=error_min, vmax=error_max)
                ax6.set_title(f"Error v (Snapshot {i+1})")

                cbar_ax_v = fig_v.add_axes([0.15, 0.88, 0.7, 0.02])
                fig_v.colorbar(
                    ax4.images[0], cax=cbar_ax_v, orientation="horizontal", label="Velocity")
                fig_v.tight_layout()
                fig_v.savefig(os.path.join(
                    save_folder, f"v_snapshot_{i+1}.png"), dpi=300)
                plt.close(fig_v)

                logging.info(
                    f"Saved snapshots for latent {latent_size}, sample size {sample_size}, snapshot {i+1}")


def compare_reconstruction_quality(latent_sizes, mode="uv"):
    """
    Compare reconstruction quality (MSE and MAE) for u and v components.
    """
    actual_u = np.load("test_images/test_data_u.npy")
    actual_v = np.load("test_images/test_data_v.npy")

    results = []
    for latent_size in latent_sizes:
        u_file = f"test_images/U-CAE_reconstructed_u_{latent_size}_{mode}.npy"
        v_file = f"test_images/U-CAE_reconstructed_v_{latent_size}_{mode}.npy"
        if not os.path.exists(u_file) or not os.path.exists(v_file):
            continue
        reconstructed_u = np.load(u_file)
        reconstructed_v = np.load(v_file)

        mse_u = np.mean((actual_u - reconstructed_u) ** 2)
        mse_v = np.mean((actual_v - reconstructed_v) ** 2)
        mae_u = np.mean(np.abs(actual_u - reconstructed_u))
        mae_v = np.mean(np.abs(actual_v - reconstructed_v))

        results.append({"latent_size": latent_size, "mse_u": mse_u, "mse_v": mse_v,
                        "mae_u": mae_u, "mae_v": mae_v})

    # Save CSV
    csv_path = os.path.join(plot_dir, "reconstruction_metrics_uv.csv")
    with open(csv_path, "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["Latent Size", "MSE (u)",
                        "MSE (v)", "MAE (u)", "MAE (v)"])
        for r in results:
            writer.writerow([r["latent_size"], r["mse_u"],
                            r["mse_v"], r["mae_u"], r["mae_v"]])
    logging.info(f"Saved CSV metrics at {csv_path}")

    # Plot metrics
    for metric_key_u, metric_key_v, ylabel, filename in [
        ("mse_u", "mse_v", "MSE", "mse_vs_latent_uv.png"),
        ("mae_u", "mae_v", "MAE", "mae_vs_latent_uv.png")
    ]:
        plt.figure(figsize=(8, 6))
        latent_plot = [r["latent_size"] for r in results]
        metric_u = [r[metric_key_u] for r in results]
        metric_v = [r[metric_key_v] for r in results]
        plt.plot(latent_plot, metric_u, marker='o', label='u component')
        plt.plot(latent_plot, metric_v, marker='s', label='v component')
        plt.xlabel("Latent Size")
        plt.ylabel(ylabel)
        plt.title(f"{ylabel} vs Latent Size (Mode: {mode})")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, filename), dpi=300)
        plt.close()
        logging.info(f"Saved plot: {filename}")


if __name__ == "__main__":
    latent_sizes = [128]
    plot_velocity_fields(latent_sizes=latent_sizes, mode="uv")
    compare_reconstruction_quality(latent_sizes=latent_sizes, mode="uv")
