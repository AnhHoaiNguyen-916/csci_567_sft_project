import copy, csv, torch
from pathlib import Path

from dataset import get_loaders
from model import load_base_model, set_trainable_blocks, count_trainable_params
from train import train_one_run


def run_experiments(
    data_dir: str = "data/CIFAR-10-C",
    corruption: str = "defocus_blur",
    output_csv_location: str = "results/results.csv",
    n_list: list[int] | None = None,
    seeds: list[int] | None = None,
    epochs: int = 15,
    lr: float = 1e-3,
) -> None:
    """
    Sweep across retraining set sizes `n_list`, tuning methods, and random seeds.

    Before every single (n_train, method, seed) run, restore the original pretrained
    `base_state` so earlier runs never contaminate later ones.

    Args:
        data_dir: Root directory of the CIFAR-10-C dataset. Expected to contain
            one `.npy` file per corruption plus the `labels.npy` file.
        corruption: Name of the corruption for the pretrained model to adapt to (e.g. "defocus_blur").
            Selects which `<corruption>.npy` file is loaded from `data_dir`.
        output_csv_location: Path of the CSV where results are written, one row per
            (n_train, method, seed) run. Parent directories are created if missing.
        n_list: Retraining set sizes (number of corrupted samples used for
            adaptation) to sweep over. If None, a default list defined inside
            the function is used.
        seeds: Random seeds to repeat each (n_train, method) configuration with,
            used for subset sampling and training randomness. If None, a default
            list defined inside the function is used.
        epochs: Number of training epochs per run.
        lr: Learning rate for the Adam optimizer.

    Returns:
        None. Results are written to `output_csv_location` csv file (Not returned).
    """

    if n_list is None: n_list = [100, 250, 500, 1000, 2500]
    if seeds is None: seeds = [0, 1, 2] # to see whether the fine-tuning results are stable or not

    methods = {
        "FFT (all)": ["all"],
        "1-Input-Layer SFT (block1)": ["block1"],
        "1-Output-Layer SFT (fc)": ["fc"],
        "2-Layer SFT (block1+fc)": ["block1", "fc"],
    }

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    print(f"Running on device: {device}")

    # Load the pretrained Wide-ResNet model, then save an deep &
    # untouched copy of its initial parameters:
    base_ResNet_model = load_base_model()
    base_model_state = copy.deepcopy(base_ResNet_model.state_dict())

    # Create the output directory if needed, especially on Jetstream2:
    Path(output_csv_location).parent.mkdir(parents=True, exist_ok=True)

    # Open `output.csv` in write mode and then we write all its header row:
    with open(Path(output_csv_location), mode="w", newline="") as csv_file:
        output_csv_writer = csv.writer(csv_file)
        output_csv_writer.writerow(["corruption", "method", "n_train", "seed", "trainable_params", "val_acc", "test_acc"])
        
        for retrain_size in n_list:
            for seed in seeds:
                splitted_dataset = get_loaders(
                        data_dir=data_dir,
                        corruption=corruption,
                        n_train=retrain_size,
                        seed=seed
                    )

                for method_name, block_names in methods.items():
                    # Reset parameters to OG pretrained cached checkpoint, if we don't do it
                    # the accumulated updated parameters will be used for each new fine-tuning method
                    base_ResNet_model.load_state_dict(copy.deepcopy(base_model_state))
                    set_trainable_blocks(base_ResNet_model, block_names) # freeze/unfreeze parameters
                    num_trainable_params = count_trainable_params(base_ResNet_model)

                    val_acc, test_acc = train_one_run(
                        model=base_ResNet_model,
                        loaders=splitted_dataset,
                        lr=lr,
                        epochs=epochs,
                        device=device
                    )

                    # Write the result row into CSV output file:
                    output_csv_writer.writerow([corruption, method_name, retrain_size, seed, num_trainable_params, val_acc, test_acc])
                    csv_file.flush() # force buffered data to write immediately into file, so we don't lose data if the program crashes

                    # Testing purpose:
                    print(f"Done | N={retrain_size} seed={seed} {method_name:28s} | val={val_acc:.3f} test={test_acc:.3f}")


# Running the full sweep on Jetstream2 A100 GPU:
if __name__ == "__main__":
    for lr_label, lr_val in [("1e-4", 1e-4), ("1e-5", 1e-5)]:
        print(f"\n===== Starting sweep for lr={lr_label} =====")
        run_experiments(
            output_csv_location=f"results/mean_test_acc_lr_{lr_label}.csv",
            n_list=[50, 100, 250, 500, 1000, 2500],
            seeds=[0, 1, 2],
            epochs=16,
            lr=lr_val,
        )
