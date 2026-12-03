import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ShiftedCIFAR10(Dataset):
    """PyTorch Dataset for CIFAR-10-C images with optional CIFAR-FLIP labels."""

    def __init__(self, images: np.ndarray, labels: np.ndarray, flip_labels: bool = True):
        """
        Args:
            images: NumPy array of shape (N, 32, 32, 3), dtype uint8, pixel range [0, 255].
            labels: NumPy array of shape (N,), integer class IDs in 0..9.
            flip_labels: If True, apply output-level shift y -> 9 - y.
        """
        # Rearrange images from (N, H, W, C) to PyTorch's (N, C, H, W)
        RGB_images = np.transpose(images, (0, 3, 1, 2))
        # Convert images to torch.float32 and scale pixels to [0.0, 1.0]
        self.images = torch.from_numpy(RGB_images).float() / 255.0

        # If flip_labels is True, transform labels via (9 - labels).
        if flip_labels: labels = 9 - labels
        self.labels = torch.from_numpy(labels).long()
        

    def __len__(self) -> int:
        """Return total number of samples in this split."""
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return one tuple (image, label) pair at idx

        Returns:
            image: torch.Tensor of shape (3, 32, 32), dtype torch.float32.
            label: torch.Tensor scalar (), dtype torch.int64.
        """
        return self.images[idx], self.labels[idx]


def get_loaders(
    data_dir: str = "data/CIFAR-10-C",
    corruption: str = "defocus_blur",
    severity: int = 5,
    n_train: int = 100,
    batch_size: int = 16,
    seed: int = 912,
) -> dict[str, DataLoader]:
    
    """
    Load CIFAR-10-C + CIFAR-FLIP and return train/val/test DataLoaders.

    Each .npy file in CIFAR-10-C has 50,000 samples (5 severities x 10,000).
    Therefore, severity-level s occupies indices [(s - 1) * 10000 : s * 10000].
    """
    assert 1 <= severity <= 5, "Severity must be in 1..5"
    assert 1 <= n_train <= 5000, "Keep n_train <= 5000 -> non-overlap val/test set"

    # Slice the dataset based on their given severity level:
    input_corrupted_imgs = np.load(f"{data_dir}/{corruption}.npy")[(severity-1)*10000 : severity*10000]
    raw_labels = np.load(f"{data_dir}/labels.npy")[(severity-1)*10000 : severity*10000]

    # Create a reproducible permutation from [0, 9999]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(10000)

    # Split indices for training/validation/testing set without overlap:
    train_idx, val_idx, test_idx = perm[ : n_train], perm[5000 : 5500], perm[5500 : 7500]

    # Build a ShiftedCIFAR10 object for each train/val/test set:
    train_dataset = ShiftedCIFAR10(input_corrupted_imgs[train_idx], raw_labels[train_idx])
    val_dataset = ShiftedCIFAR10(input_corrupted_imgs[val_idx], raw_labels[val_idx])
    test_dataset = ShiftedCIFAR10(input_corrupted_imgs[test_idx], raw_labels[test_idx])

    return {
        "train": DataLoader(train_dataset, batch_size = batch_size, shuffle = True),
        "val": DataLoader(val_dataset, batch_size = batch_size, shuffle = False),
        "test": DataLoader(test_dataset, batch_size = batch_size, shuffle = False)
    }

# Testing out the dataset.py
if __name__ == "__main__":
    loaders = get_loaders(n_train=100, batch_size=16, seed=0)
    assert len(loaders["train"].dataset) == 100
    assert len(loaders["val"].dataset) == 500
    assert len(loaders["test"].dataset) == 2000

    x, y = next(iter(loaders["train"]))
    assert x.shape == (16, 3, 32, 32) and x.dtype == torch.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert y.shape == (16,) and y.dtype == torch.int64
    assert 0 <= y.min() and y.max() <= 9
    print("dataset.py sanity check PASSED!", x.shape, y[:5])