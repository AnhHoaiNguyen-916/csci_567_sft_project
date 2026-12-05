import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


def _evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """
    Compute classification accuracy (in [0.0, 1.0]) on a DataLoader.

    Args:
        model: PyTorch model on given `device`.
        loader: Validation/Test set DataLoader from dataset.py.
        device: torch.device("cuda") or torch.device("mps") or torch.device("cpu").

    Returns: Classification accuracy as a float in [0.0, 1.0].
    """
    # Set model to evaluation mode: 
    # WideResnet has many BatchNorm & Dropout layers, so we need to lock BatchNorm
    # statistics & turn Dropout off to make predictions stable and deterministic
    model.eval()
    class_correct, total_samples = 0, 0

    # Speed up evaluation by disabling gradient computation:
    with torch.no_grad():
        for x,y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x) # compute raw class-scores
            pred_classes = logits.argmax(dim=1) # predicted class index per image
            class_correct += (pred_classes == y).sum().item()
            total_samples += y.size(0)

    return class_correct / total_samples if total_samples > 0 else 0.0


def train_one_run(
    model: nn.Module,
    loaders: dict[str, DataLoader],
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    epochs: int = 15,
    device: torch.device | None = None,
    freeze_bn: bool = True,
) -> tuple[float, float]:
    """
    Fine-tune `model` on `loaders['train']` with early stopping on `loaders['val']`.

    Args:
        model: Pretrained WideResNet model with `requires_grad` already set by `set_trainable_blocks` function in model.py
        loaders: Train/Validation/Test set DataLoader from dataset.py.
        lr: Learning rate for Adam.
        weight_decay: L2 weight decay for (Adam + l2) optimizer
        epochs: Number of fine-tuning epochs.
        device: Target device; auto-detects CUDA if None.
        freeze_bn: If True, we can keep `model.eval()` during training so BatchNorm 
                   running statistics cannot drift on small target sets.

    Returns:
        (best_val_acc, best_test_acc): 
        Best validation & test accuracy recorded at that exact best-validation epoch.
    """
    if device is None:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")

    model = model.to(device)

    # Filter frozen weights such that Adam optimizer can only optimize with unfrozen parameters:
    trainable_params = [params for params in model.parameters() if params.requires_grad]
    Adam_optimizer = torch.optim.Adam(trainable_params, lr=lr, weight_decay=weight_decay)

    best_val_acc, best_test_acc = -1.0, 0.0

    for _ in range(epochs):
        model.eval() if freeze_bn else model.train()

        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            Adam_optimizer.zero_grad() # clear old gradients

            logits = model(x) # forward pass
            loss = F.cross_entropy(logits, y) # compute loss
            loss.backward() # backward pass
            Adam_optimizer.step() # update weights

        curr_val_acc = _evaluate(model, loaders["val"], device)

        if curr_val_acc > best_val_acc:
            best_val_acc = curr_val_acc
            best_test_acc = _evaluate(model, loaders["test"], device)

    return (best_val_acc, best_test_acc)


# Testing out the train.py workflow:
if __name__ == "__main__":
    # Sanity check: verify frozen weights stay 100% unchanged after 1 epoch of tuning fc-block only.
    from dataset import get_loaders
    from model import load_base_model, set_trainable_blocks

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    loaders = get_loaders(n_train=32, batch_size=16, seed=0)
    model = load_base_model().to(device)
    set_trainable_blocks(model, ["fc"])

    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    val_acc, test_acc = train_one_run(model, loaders, epochs=1, device=device)

    changed = [
        k for k, v in model.state_dict().items()
        if not torch.equal(before[k], v.detach().cpu())
    ]
    assert changed and all(k.startswith("fc.") for k in changed), f"Unexpected weights changed: {changed}"
    print(f"train.py sanity check PASSED! val_acc={val_acc:.3f}, test_acc={test_acc:.3f}")