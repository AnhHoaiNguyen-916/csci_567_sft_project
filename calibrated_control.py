"""Run the three-placement, 6,410-parameter control on the original repo splits."""

import argparse
import copy
import csv
import hashlib
import importlib.metadata
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.data import DataLoader, TensorDataset

from dataset import get_loaders
from train import _evaluate


N_TRAIN = 500
SEEDS = (0, 1, 2)
BATCH_SIZE = 16
EPOCHS = 16
WEIGHT_DECAY = 1e-4
RATES = (1e-3, 1e-4, 1e-5)
MASK_SEED = 567
PLACEMENTS = {"early": (6410, 0), "head": (0, 6410), "split": (3205, 3205)}
BASELINE_FIELDS = ("seed", "n_test", "blur_accuracy", "remapped_accuracy")
RESULT_FIELDS = (
    "seed", "method", "trainable_params", "early_params", "head_params", "lr", "best_epoch",
    "val_accuracy", "test_accuracy", "n_test",
)
VALIDATION_FIELDS = ("seed", "method", "lr", "best_epoch", "val_accuracy")


class SelectedWeights(nn.Module):
    """Train absolute weights so Adam weight decay acts on the pretrained values."""

    def __init__(self, original, positions):
        super().__init__()
        indices = torch.as_tensor(positions, dtype=torch.long, device=original.device)
        self.register_buffer("indices", indices)
        self.values = nn.Parameter(original.detach().flatten()[indices].clone())

    def forward(self, original):
        return original.flatten().scatter(0, self.indices, self.values).reshape_as(original)


def coordinates(weights, count, seed):
    """Select a deterministic prefix so the split arm nests inside early-only."""
    total = sum(getattr(module, name).numel() for module, name in weights)
    if not 0 <= count <= total:
        raise ValueError(f"Cannot select {count} coordinates from {total} weights.")
    # Draw the same order at both budgets, then sort only the retained indices.
    chosen = np.sort(np.random.default_rng(seed).permutation(total)[:count])
    start = 0
    for module, name in weights:
        stop = start + getattr(module, name).numel()
        left, right = np.searchsorted(chosen, (start, stop))
        if right > left:
            yield module, name, chosen[left:right] - start
        start = stop


def select_weights(weights, count, seed):
    # Resolve tensor locations before parametrization changes the modules.
    for module, name, positions in list(coordinates(weights, count, seed)):
        parametrize.register_parametrization(
            module, name, SelectedWeights(getattr(module, name), positions)
        )


def trainable_count(module):
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def configure_arm(model, method):
    model.requires_grad_(False)
    early_count, head_count = PLACEMENTS[method]
    if early_count:
        convolutions = [
            (layer, "weight") for layer in model.block1.modules() if isinstance(layer, nn.Conv2d)
        ]
        select_weights(convolutions, early_count, MASK_SEED)
    if method == "head":
        model.fc.requires_grad_(True)
    elif head_count:
        head = [(model.fc, name) for name, _ in model.fc.named_parameters(recurse=False)]
        select_weights(head, head_count, MASK_SEED + 1)
    actual = (trainable_count(model.block1), trainable_count(model.fc))
    if actual != (early_count, head_count) or trainable_count(model) != sum(actual):
        raise RuntimeError(f"Unexpected trainable parameters for {method}: {actual}.")
    return model.eval()


def write_rows(path, fields, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_rows(path):
    if not path.exists():
        return []
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def file_sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_protocol(args, scores_dir, base):
    model_file = args.model_dir / "cifar10" / "corruptions" / "Standard.pt"
    if model_file.is_file():
        fingerprint = {"kind": "checkpoint file", "sha256": file_sha256(model_file)}
    else:
        # Keep a verifiable fingerprint if RobustBench changes the on-disk layout.
        digest = hashlib.sha256()
        for name, tensor in sorted(base.state_dict().items()):
            array = tensor.detach().cpu().contiguous().numpy()
            digest.update(f"{name}:{array.dtype}:{array.shape}\n".encode())
            digest.update(array.tobytes())
        fingerprint = {"kind": "loaded state_dict", "sha256": digest.hexdigest()}
    sources = {name: file_sha256(Path(__file__).with_name(name)) for name in ("dataset.py", "model.py", "train.py")}
    protocol = {
        "n_train": N_TRAIN, "seeds": list(SEEDS), "n_validation": 500, "n_test": 2000,
        "condition": "defocus_blur severity 5 and label reversal",
        "checkpoint": "RobustBench CIFAR-10 Standard (corruptions)",
        "checkpoint_fingerprint": fingerprint,
        "data_sha256": {name: file_sha256(args.data_dir / name) for name in ("defocus_blur.npy", "labels.npy")},
        "original_source_sha256": sources, "runner_sha256": file_sha256(Path(__file__)),
        "batch_size": BATCH_SIZE, "epochs": EPOCHS, "weight_decay": WEIGHT_DECAY,
        "optimizer": "Adam", "learning_rates": list(RATES), "mask_seed": MASK_SEED,
        "placements": {key: list(values) for key, values in PLACEMENTS.items()},
        "selection": "Highest validation accuracy. Ties prefer the earliest epoch within a rate, then the first rate in the listed grid.",
    }
    path = scores_dir / "protocol.json"
    if path.exists() and json.loads(path.read_text())["protocol"] != protocol:
        raise ValueError("The saved run uses a different protocol, dataset, checkpoint, or source. Use a new output directory.")
    previous = json.loads(path.read_text())["environments"] if path.exists() else []
    environment = {name: importlib.metadata.version(name) for name in ("numpy", "torch", "torchvision", "robustbench")}
    environment["gpu"] = torch.cuda.get_device_name() if torch.cuda.is_available() else "CPU"
    if environment not in previous:
        previous.append(environment)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps({"protocol": protocol, "environments": previous}, indent=2) + "\n")
    temporary.replace(path)


def verify_original_split(loaders, labels, seed):
    """Confirm original proportions, row order and labels for every real split."""
    ids = np.random.default_rng(seed).permutation(10_000)
    split = {"train": ids[:N_TRAIN], "val": ids[5000:5500], "test": ids[5500:7500]}
    if len(np.unique(np.concatenate(list(split.values())))) != N_TRAIN + 500 + 2000:
        raise RuntimeError(f"Overlapping data within seed {seed}.")
    for name, indices in split.items():
        observed = loaders[name].dataset.labels.cpu().numpy()
        if not np.array_equal(observed, 9 - labels[indices]):
            raise RuntimeError(f"The original {name} label order changed for seed {seed}.")
    return {name: indices.tolist() for name, indices in split.items()}


@torch.no_grad()
def frozen_reference(base, test, device):
    raw_correct = remapped_correct = 0
    for images, shifted in test:
        shifted = shifted.to(device)
        prediction = base(images.to(device)).argmax(dim=1)
        raw_correct += (prediction == 9 - shifted).sum().item()
        remapped_correct += (9 - prediction == shifted).sum().item()
    if raw_correct != remapped_correct:
        raise RuntimeError("The frozen label permutation changed the accuracy.")
    n_test = len(test.dataset)
    return {"n_test": n_test, "blur_accuracy": raw_correct / n_test, "remapped_accuracy": remapped_correct / n_test}


@torch.no_grad()
def cache_head_inputs(base, datasets, device):
    features = []

    def capture(_module, inputs):
        features.append(inputs[0].detach().cpu())

    handle = base.fc.register_forward_pre_hook(capture)
    try:
        cached = {}
        for name, dataset in datasets.items():
            features.clear()
            for images, _ in DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False):
                logits = base(images.to(device))
                if len(features) == 1:
                    # Calling the module here would invoke the hook again.
                    reconstructed = F.linear(features[0].to(device), base.fc.weight, base.fc.bias)
                    torch.testing.assert_close(reconstructed, logits)
            # Use the source dataset order so shuffling uses the same example IDs.
            embeddings = torch.cat(features)
            if len(embeddings) != len(dataset):
                raise RuntimeError(f"Expected one classifier embedding per {name} example.")
            cached[name] = TensorDataset(embeddings, dataset.labels)
        return cached
    finally:
        handle.remove()


def fitted_model(base, method):
    # The head sees cached embeddings of this exact frozen network.
    if method == "head":
        return copy.deepcopy(base.fc).requires_grad_(True).eval()
    return configure_arm(copy.deepcopy(base), method)


def verify_initial_logits(base, dataset, device):
    inputs, _ = next(iter(DataLoader(dataset, batch_size=BATCH_SIZE)))
    inputs = inputs.to(device)
    with torch.no_grad():
        expected = base(inputs)
        for method in PLACEMENTS:
            profiled = configure_arm(copy.deepcopy(base), method)
            torch.testing.assert_close(profiled(inputs), expected)


def training_trial(base, method, train_data, valid, seed, lr, epochs, device):
    model = fitted_model(base, method)
    trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if sum(parameter.numel() for parameter in trainable.values()) != sum(PLACEMENTS[method]):
        raise RuntimeError(f"Wrong budget for {method}.")
    optimizer = torch.optim.Adam(trainable.values(), lr=lr, weight_decay=WEIGHT_DECAY)
    generator = torch.Generator().manual_seed(seed)
    shuffled = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, generator=generator)
    best_accuracy = -1.0
    best_epoch, best_weights = 0, None
    for epoch in range(1, epochs + 1):
        for inputs, labels in shuffled:
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(inputs), labels)
            if not torch.isfinite(loss).item():
                raise RuntimeError(f"Nonfinite training loss: seed={seed}, arm={method}, lr={lr:g}, epoch={epoch}.")
            loss.backward()
            optimizer.step()
        accuracy = _evaluate(model, valid, device)
        if accuracy > best_accuracy:
            best_accuracy, best_epoch = accuracy, epoch
            best_weights = {name: value.detach().cpu().clone() for name, value in trainable.items()}
        print(f"seed {seed} | {method:5s} | lr {lr:g} | epoch {epoch:2d}/{epochs} | val {100 * accuracy:.1f}%", flush=True)
    return best_accuracy, best_epoch, best_weights


def evaluate_placement(base, method, datasets, seed, device, rates=RATES, epochs=EPOCHS):
    valid = DataLoader(datasets["val"], batch_size=BATCH_SIZE)
    winner, trials = None, []
    for rate in rates:
        accuracy, epoch, weights = training_trial(base, method, datasets["train"], valid, seed, rate, epochs, device)
        record = {"seed": seed, "method": method, "lr": rate, "best_epoch": epoch, "val_accuracy": accuracy}
        trials.append(record)
        if winner is None or accuracy > winner[0]["val_accuracy"]:
            winner = record, weights
    record, weights = winner
    model = fitted_model(base, method)
    with torch.no_grad():
        for name, value in model.named_parameters():
            if value.requires_grad:
                value.copy_(weights[name].to(device))
    test = DataLoader(datasets["test"], batch_size=BATCH_SIZE)
    test_accuracy = _evaluate(model, test, device)
    early_count, head_count = PLACEMENTS[method]
    result = dict(
        record, trainable_params=early_count + head_count, early_params=early_count,
        head_params=head_count, test_accuracy=test_accuracy, n_test=len(test.dataset),
    )
    return result, trials


def synthetic_smoke_test():
    """Exercise real PyTorch masks, Adam, caching and one validation-selected epoch."""

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block1 = nn.Conv2d(3, 256, 3, padding=1)
            self.features = nn.Linear(256, 640)
            self.fc = nn.Linear(640, 10)

        def forward(self, inputs):
            return self.fc(self.features(self.block1(inputs).mean((2, 3))))

    class TinyDataset(TensorDataset):
        def __init__(self):
            self.labels = torch.arange(8) % 10
            super().__init__(torch.rand(8, 3, 8, 8), self.labels)

    torch.manual_seed(0)
    device = torch.device("cpu")
    base = TinyModel().requires_grad_(False).eval()
    datasets = {name: TinyDataset() for name in ("train", "val", "test")}
    verify_initial_logits(base, datasets["train"], device)
    test = DataLoader(datasets["test"], batch_size=BATCH_SIZE)
    frozen_reference(base, test, device)
    want = {method: set() for method in ("early", "split")}
    for method in want:
        model = configure_arm(copy.deepcopy(base), method)
        mask = model.block1.parametrizations.weight[0]
        want[method].update(mask.indices.tolist())
        original = base.block1.weight.detach().flatten()
        old_values = mask.values.detach().clone()
        optimizer = torch.optim.Adam([mask.values], lr=RATES[0], weight_decay=WEIGHT_DECAY)
        mask.values.grad = torch.zeros_like(mask.values)
        optimizer.step()
        unselected = torch.ones(len(original), dtype=torch.bool)
        unselected[mask.indices] = False
        assert torch.equal(model.block1.weight.detach().flatten()[unselected], original[unselected])
        assert not torch.equal(mask.values, old_values)
    assert want["split"] < want["early"]
    for method in PLACEMENTS:
        inputs = cache_head_inputs(base, datasets, device) if method == "head" else datasets
        result, _ = evaluate_placement(base, method, inputs, 0, device, rates=RATES[:1], epochs=1)
        assert result["trainable_params"] == 6410 and 0 <= result["test_accuracy"] <= 1
    print("Synthetic smoke test passed. No dataset or checkpoint was downloaded.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--baseline-only", action="store_true")
    action.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        synthetic_smoke_test()
        return
    if None in (args.data_dir, args.model_dir, args.out_dir):
        parser.error("Real runs require --data-dir, --model-dir and --out-dir.")
    from model import load_base_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base = load_base_model(ckpt_dir=str(args.model_dir)).to(device).requires_grad_(False).eval()
    if sum(parameter.numel() for parameter in base.fc.parameters()) != 6410:
        raise RuntimeError("The original checkpoint should have 6,410 classifier parameters.")
    if sum(parameter.numel() for parameter in base.block1.parameters()) != 1640672:
        raise RuntimeError("The original checkpoint should have 1,640,672 early-block parameters.")
    save_protocol(args, args.out_dir, base)

    baseline_file = args.out_dir / "permutation_baseline.csv"
    results_file = args.out_dir / "matched_results.csv"
    trials_file = args.out_dir / "validation_trials.csv"
    baselines = {int(row["seed"]): row for row in read_rows(baseline_file)}
    results = {(int(row["seed"]), row["method"]): row for row in read_rows(results_file)}
    trials = read_rows(trials_file)
    labels = np.load(args.data_dir / "labels.npy", allow_pickle=False)[40_000:50_000]
    per_seed = {}
    for seed in SEEDS:
        loaders = get_loaders(
            data_dir=str(args.data_dir), corruption="defocus_blur", severity=5,
            n_train=N_TRAIN, batch_size=BATCH_SIZE, seed=seed,
        )
        per_seed[seed] = loaders
        indices = verify_original_split(loaders, labels, seed)
        (args.out_dir / f"split_seed_{seed}.json").write_text(json.dumps(indices) + "\n")
        if seed not in baselines:
            baselines[seed] = dict(seed=seed, **frozen_reference(base, loaders["test"], device))
            write_rows(baseline_file, BASELINE_FIELDS, baselines.values())
        baseline = float(baselines[seed]["remapped_accuracy"])
        print(f"seed {seed} | frozen label permutation {100 * baseline:.2f}%", flush=True)
    if args.baseline_only:
        return

    verify_initial_logits(base, per_seed[SEEDS[0]]["train"].dataset, device)
    for seed, loaders in per_seed.items():
        datasets = {name: loader.dataset for name, loader in loaders.items()}
        for method in PLACEMENTS:
            key = seed, method
            if key in results:
                print(f"Resuming: seed {seed} | {method} already complete", flush=True)
                continue
            selected_data = cache_head_inputs(base, datasets, device) if method == "head" else datasets
            result, new_trials = evaluate_placement(base, method, selected_data, seed, device)
            trials = [row for row in trials if (int(row["seed"]), row["method"]) != key]
            trials.extend(new_trials)
            write_rows(trials_file, VALIDATION_FIELDS, trials)
            results[key] = result
            write_rows(results_file, RESULT_FIELDS, results.values())
            print(f"seed {seed} | {method} | test {100 * result['test_accuracy']:.2f}%", flush=True)


if __name__ == "__main__":
    main()
