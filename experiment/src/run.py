import time
import logging
from config import get_args
from experiment.src.train import train_autoencoder, set_seed
from inference import run_inference
from experiment.src.visualize import plot_velocity_fields, compare_reconstruction_quality


def training_metrics(latent_size, sample_size, total_train, total_inference_time):
    metrics_file = "training_metrics.txt"
    with open(metrics_file, 'a') as f:
        f.write(f"latent size: {latent_size} sample size: {sample_size}\n")
        f.write(f"training time: {total_train:.2f} seconds\n")
        f.write(f"inference time: {total_inference_time:.2f} seconds\n\n")
    logging.info(f"Metrics logged in {metrics_file}")


if __name__ == "__main__":
    # Logger setup
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s")

    args = get_args()
    set_seed(42)

    operations = [args.operation] if args.operation != "both" else [
        "train", "inference"]

    for latent_size in args.latent_sizes:
        for sample_size in args.sample_sizes:
            if "train" in operations:
                logging.info(
                    f"[TRAIN] Latent size: {latent_size} | Sample size: {sample_size} | Data mode: {args.data_mode} | Skip: {args.skip}")
                start_train = time.time()

                train_autoencoder(
                    input_h=args.h,
                    input_w=args.w,
                    latent_vector_size=latent_size,
                    npy_dir=args.npy_dir,
                    sample_size=sample_size,
                    n_epochs=args.num_epochs,
                    batch_size=args.batch_size,
                    lr=args.learning_rate,
                    mode=args.data_mode,
                    skip=args.skip
                )

                end_train = time.time()
                duration = end_train - start_train
                logging.info(f"Training time: {duration:.2f}s")
                training_metrics(latent_size, sample_size, duration, 0)

            if "inference" in operations:
                logging.info(
                    f"[INFERENCE] Latent size: {latent_size} | Data mode: {args.data_mode} | Skip: {args.skip}")
                start_inference = time.time()

                run_inference(
                    input_h=args.h,
                    input_w=args.w,
                    latent_size=latent_size,
                    sample_size=sample_size,
                    mode=args.data_mode,
                    skip=args.skip
                )

                end_inference = time.time()
                duration = end_inference - start_inference
                logging.info(f"Inference time: {duration:.2f}s")
                training_metrics(latent_size, sample_size, 0, duration)

    # Plot velocity fields if inference was run
    if "inference" in operations or args.operation == "both":
        plot_velocity_fields(args.latent_sizes, args.sample_sizes)
        # compare_reconstruction_quality(args.latent_sizes, mode=[args.data_mode])
