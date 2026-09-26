import torch
import numpy as np
import random
import pandas as pd
import os
import csv
from torch import nn, optim
from pathlib import Path
from typing import Dict, Tuple


def set_random_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # for multi-GPU setups
    np.random.seed(seed)
    random.seed(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False  # might slow down training, but increases reproducibility

def parse_regions(region_string):
    regions = region_string.split(',')
    label_array = []
    for region in regions:
        start, end = map(int, region.split('_')[0:2])
        label_array.append((start, end))
    return label_array

def create_label(sequence, regions):
    label = [0] * len(sequence)  # Initialize label array with zeros
    for start, end in regions:
        for i in range(start, end + 1):
            if i < len(label):  # Ensure the index is within the sequence length
                label[i] = 1
    return label

def load_data(filepath):
    # Read TSV file specifying the tab delimiter
    data = pd.read_csv(filepath, header=None, sep='\t')
    sequences = data[0].values
    region_strings = data[1].values
    labels = [create_label(seq, parse_regions(reg)) for seq, reg in zip(sequences, region_strings)]
    # Extract all columns except the first one (sequences)
    info = data.iloc[:, 1:].values
    return sequences, labels, info

def one_hot_encode(seq):
    # Map each character to a one-hot encoded tensor
    mapping = {'A': [1, 0, 0, 0], 'C': [0, 1, 0, 0], 'G': [0, 0, 1, 0], 'T': [0, 0, 0, 1], 'N': [0, 0, 0, 0]}
    return torch.tensor([mapping.get(base, [0, 0, 0, 0]) for base in seq], dtype=torch.float32)

def save_results_to_tsv(results, performance_file):
    # Check if the file exists to write headers only once
    file_exists = os.path.isfile(performance_file)

    with open(performance_file, 'a', newline='') as file:
        fieldnames = list(results.keys())
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter='\t')

        if not file_exists:
            writer.writeheader()  # Write header only once

        writer.writerow(results)

# --------------------------------------------------------------------------- #
#  Fully-deterministic save / load helpers
# --------------------------------------------------------------------------- #

def save_checkpoint(
    path,
    epoch,
    model,
    optimizer,
    scheduler=None,
    scaler=None,
    dataloader=None,   # pass your *training* DataLoader here only if it has a generator
    extra=None,
):
    """Save every state needed to resume training bit-for-bit."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    checkpoint = {
        "epoch": epoch,
        "model": (
            model.module.state_dict() if hasattr(model, "module")
            else model.state_dict()
        ),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
        # ---------- RNG -------------------------------------------------------
        "torch_rng": torch.get_rng_state().cpu(),
        "cuda_rng": [s.cpu() for s in torch.cuda.get_rng_state_all()],
        "np_rng":   np.random.get_state(),
        "py_rng":   random.getstate(),
    }

    # Save DataLoader shuffle RNG only if it exists and was seeded explicitly
    if (
        dataloader is not None
        and hasattr(dataloader, "generator")
        and dataloader.generator is not None
    ):
        checkpoint["dataloader_rng"] = dataloader.generator.get_state()

    if extra:
        checkpoint.update(extra)

    torch.save(checkpoint, path)
    print(f"🔸 Checkpoint saved → {path}")


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    dataloader=None,   # same DataLoader object you pass to training loop
    map_location="cpu",
    model_only=False
):
    """Restore model / optimiser / scheduler / scaler / RNG state."""
    ckpt = torch.load(path, map_location=map_location)
    state_dict = ckpt['model']

    # Normalize keys: if we're wrapped but keys lack 'module.', add it;
    # if we're unwrapped but keys have 'module.', strip it.
    def fix_keys(sd, add_module):
        if add_module:
            return {f"module.{k}": v for k, v in sd.items()}
        else:
            return {k[len("module."):]: v for k, v in sd.items()}

    first_key = next(iter(state_dict))
    # Check if model is wrapped (DDP or DataParallel)
    needs_module = hasattr(model, 'module')
    has_module = first_key.startswith("module.")

    if needs_module and not has_module:
        state_dict = fix_keys(state_dict, add_module=True)
    elif not needs_module and has_module:
        state_dict = fix_keys(state_dict, add_module=False)

    # Load weights
    model.load_state_dict(state_dict)

    if model_only:
        return

    # Load others
    if optimizer is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])

    # ------------- RNG -------------------------------------------------------
    torch.set_rng_state(ckpt["torch_rng"].cpu())

    if torch.cuda.is_available():
        gpu_states = [s.cpu() for s in ckpt["cuda_rng"]]
        torch.cuda.set_rng_state_all(gpu_states)

    np.random.set_state(ckpt["np_rng"])
    random.setstate(ckpt["py_rng"])

    if (
        dataloader is not None
        and hasattr(dataloader, "generator")
        and dataloader.generator is not None
        and "dataloader_rng" in ckpt
    ):
        dataloader.generator.set_state(ckpt["dataloader_rng"].cpu())

    return ckpt.get("epoch", 0)

def freeze_all_layers_but_last_n(model: nn.Module, n: int) -> None:
    """Freeze every parameter **except** those in the last *n* layers."""
    # Handle DDP wrapper
    actual_model = model.module if hasattr(model, 'module') else model

    all_layers = []
    all_layers.append(actual_model.initial_conv)
    all_layers.append(actual_model.skip_conv)
    connection_idx = 0
    for i in range(len(actual_model.residual_blocks)):
        all_layers.append(actual_model.residual_blocks[i])
        if (i + 1) % 4 == 0 or (i + 1) == len(actual_model.W):
            all_layers.append(actual_model.skip_connections[connection_idx])
            connection_idx += 1
    all_layers.append(actual_model.exon_output_conv)
    all_layers.append(actual_model.ss_output_conv)
    # Freeze all layers
    for layer in all_layers:
        for param in layer.parameters():
            param.requires_grad = False

    # Unfreeze the last n layers (fixed off-by-one error)
    layers_to_unfreeze = all_layers[-n:] if n > 0 else []
    for layer in layers_to_unfreeze:
        for param in layer.parameters():
            param.requires_grad = True

    print('Trainable Layers')
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"{name}: {'Trainable' if param.requires_grad else 'Frozen'}", end='\t\t')
    print('')

def adjust_hyperparameters(initial_batch_size, initial_learning_rate, initial_num_workers, num_gpus):
    """
    Adjusts batch size and learning rate based on the number of GPUs.

    Args:
    initial_batch_size (int): The batch size for a single GPU.
    initial_learning_rate (float): The learning rate for a single GPU.
    num_gpus (int): The number of available GPUs.

    Returns:
    tuple: A tuple containing the adjusted batch size and learning rate.
    """
    if num_gpus == 0:
        print('On CPU, using initial batch size and learning rate')
        num_gpus = 1
    adjusted_batch_size = initial_batch_size * num_gpus
    adjusted_learning_rate = initial_learning_rate * num_gpus
    adjusted_num_workers = initial_num_workers * num_gpus

    return adjusted_batch_size, adjusted_learning_rate, adjusted_num_workers