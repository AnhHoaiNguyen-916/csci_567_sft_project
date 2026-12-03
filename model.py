import torch.nn as nn
from robustbench.model_zoo.enums import ThreatModel
from robustbench.utils import load_model


def load_base_model(ckpt_dir: str = "checkpoints") -> nn.Module:
    """
    Load the pretrained Standard WideResNet-28-10 for CIFAR-10 from RobustBench.
    
    If we run this function at first, RobustBench downloads automatically `Standard.pt` (~140 MB)
    into `ckpt_dir` and caches it for future runs (Standard.pt stores the model weights).

    Args:
        ckpt_dir: Folder where the pretrained checkpoint will be saved/loaded.

    Returns:
        Pretrained WideResNet-28-10 as `nn.Module` on CPU.
    """
    ResNet_model = load_model(model_name="Standard", model_dir=ckpt_dir, dataset="cifar10", threat_model=ThreatModel.corruptions)
    return ResNet_model


def set_trainable_blocks(model: nn.Module, blocks: list[str]) -> None:
    """
    Freeze all weights in `model`, then unfreeze only the blocks which are listed in blocks -> Surgical Fine-tuning

    Inside WideResNet-28-10 architecture from RobustBench, it has these top-level blocks:
        input-side:(`conv1`, `block1`); middle:(`block2`, `block3`); output-side:(`bn1`, `fc`).
    
    If `all` is in `blocks`, then we unfreeze the entire model -> Full Fine-tuning

    Args:
        model: The pretrained WideResNet-28-10 model.
        blocks: Block names to unfreeze stored in the list, e.g. ["block1"], ["block1", "fc"], or ["all"].
    """
    # Freeze the whole model's parameters/weights:
    for param in model.parameters():
        param.requires_grad = False

    # Full Fine-tuning:
    if "all" in blocks:
        for param in model.parameters():
            param.requires_grad = True

        return

    # Otherwise, we do Surgical Fine-tuning for some block(s):
    for block_name in blocks:
        # If the model doesn't have the block, raise an error
        if not hasattr(model, block_name): raise ValueError(f"Unknown block: {block_name}")

        # We get that specific block_name from ResNet model
        block = getattr(model, block_name)

        for block_param in block.parameters():
            block_param.requires_grad = True


def count_trainable_params(model: nn.Module) -> int:
    """
    Return the total number of trainable weights (`requires_grad == True`).

    `p.numel()` returns the total number of weights inside tensor `p`.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

# Testing out the model.py workflow:
if __name__ == "__main__":
    model = load_base_model()
    print("Top-level blocks:", [name for name, _ in model.named_children()])

    configs = [["fc"], ["block1"], ["block1", "fc"], ["all"]]
    counts = {}
    for cfg in configs:
        set_trainable_blocks(model, cfg)
        n_params = count_trainable_params(model)
        counts[tuple(cfg)] = n_params
        print(f"blocks={str(cfg):20s} -> trainable_params={n_params:,}")

    assert 0 < counts[("fc",)] < counts[("block1",)] < counts[("all",)]
    assert counts[("block1", "fc")] == counts[("block1",)] + counts[("fc",)]
    print("model.py sanity check PASSED!")