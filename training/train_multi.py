import torch
from torch import nn, optim
from torch.utils.data import DataLoader, Subset, ConcatDataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from model_step import STEP_Multi
from dataset import STEPSeqTextMultiDataset
from loss import build_exon_loss, build_splice_site_loss
import time
from evaluate_multi import evaluate, print_selected_metrics, compute_metrics_from_counts
import argparse
import os
import yaml
import datetime
from utils import *

SMOOTH_REG = True

def setup_ddp():
    """Initialize the distributed environment."""
    dist.init_process_group(backend='nccl')
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    return local_rank, dist.get_rank(), dist.get_world_size()

def cleanup_ddp():
    """Clean up the distributed environment."""
    if dist.is_initialized():
        dist.destroy_process_group()

def _build_param_groups(model, lr, weight_decay, ss_lr_fixed=None):
    """Build optimizer param groups with an optional separate LR for the SS head."""
    if ss_lr_fixed is None:
        return [{'params': list(filter(lambda p: p.requires_grad, model.parameters())),
                 'lr': lr, 'weight_decay': weight_decay}]

    actual = model.module if hasattr(model, 'module') else model
    ss_param_ids = set()
    for p in actual.ss_output_conv.parameters():
        ss_param_ids.add(id(p))

    main_params, ss_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (ss_params if id(p) in ss_param_ids else main_params).append(p)

    groups = [{'params': main_params, 'lr': lr, 'weight_decay': weight_decay}]
    if ss_params:
        groups.append({'params': ss_params, 'lr': ss_lr_fixed,
                       'weight_decay': weight_decay, 'ss_head': True})
    return groups


def parse_unfreeze_schedule(s):
    """Parse progressive unfreeze schedule string.

    Format: "layers:epochs[:lr] layers:epochs[:lr] ..."
    Returns: (schedule_dict, total_epochs) or (None, None) if s is falsy.
    """
    if not s:
        return None, None
    items = s.replace(',', ' ').split()
    schedule = {}
    cur_epoch = 0
    for item in items:
        parts = item.strip().split(':')
        if len(parts) == 2:
            layers, num_ep = parts
            lr = None
        elif len(parts) == 3:
            layers, num_ep, lr = parts
            lr = float(lr)
        else:
            raise ValueError(f"Invalid schedule item {item!r}.")
        schedule[cur_epoch] = {"layers": int(layers), "lr": lr}
        cur_epoch += int(num_ep)
    return schedule, cur_epoch


def train(model, train_loader, optimizer, device, config, rank=0, anchor_weights=None):
    """
    Trains the model for one epoch using the updated dataset and model:
      - The dataset returns: inputs, raw exon labels, and raw splice site labels.
      - The model returns two outputs: exon_output and ss_output.

    For the exon segmentation head, raw labels are converted to binary targets and
    per-element loss weights are computed based on config['loss_weights'].
    For the splice site head, raw labels (assumed to be class indices, e.g., 0,1,2) are
    used to compute a cross-entropy loss.
    Both losses are weighted and combined.
    """
    model.train()
    total_data_loading_time = 0
    start_epoch = time.time()
    total_loss = 0
    total_loss_exon = 0.0
    total_loss_ss = 0.0
    total_loss_l2 = 0.0
    num_batches = 0
    l2_anchor_weight = float(config.get('l2_anchor_weight', 0))

    loss_cfg = config.get('loss', {})
    exon_loss_cfg = loss_cfg.get('exon', {})
    splice_loss_cfg = loss_cfg.get('splice_site', {})

    exon_loss_type = exon_loss_cfg.get('type', 'weighted_cross_entropy').lower()
    exon_loss_fn = build_exon_loss(exon_loss_cfg)
    splice_site_loss_fn = build_splice_site_loss(splice_loss_cfg)

    use_exon_weights = exon_loss_type == "weighted_cross_entropy"
    # Loss weight dictionary for exon segmentation (maps label as string to weight)
    # First check if weights are in the exon config, otherwise fall back to top-level
    loss_weight_dict = exon_loss_cfg.get('loss_weights', config.get('loss_weights', {}))

    start_data_loading = time.time()
    for inputs, exon_targets, ss_targets in train_loader:
        end_data_loading = time.time()
        data_loading_time = end_data_loading - start_data_loading
        total_data_loading_time += data_loading_time

        # Move inputs and targets to the proper device.
        inputs = inputs.to(device)
        exon_targets = exon_targets.to(device)  # raw exon labels (e.g., 0, 5, 6, 7, etc.)
        ss_targets = ss_targets.to(device)      # raw splice site labels (e.g., 0,1,2)

        optimizer.zero_grad()

        # Forward pass: model returns two outputs: exon_output and ss_output.
        exon_outputs, ss_outputs = model(inputs)
        # For the exon head, squeeze to shape [batch, L] (from [batch, 1, L]).
        exon_outputs = exon_outputs.squeeze(dim=1)

        # ---- Exon Segmentation Loss ----
        # Convert raw exon labels to binary targets: positive (1) if label != 0.
        binary_exon_targets = (exon_targets != 0).float()

        if use_exon_weights:
            loss_weights = torch.ones_like(exon_targets, dtype=torch.float32, device=exon_targets.device)
            for label_str, weight in loss_weight_dict.items():
                label_val = float(label_str)
                # Create weight tensor once outside torch.where
                weight_tensor = torch.tensor(weight, device=exon_targets.device, dtype=torch.float32)
                loss_weights = torch.where(
                    exon_targets == label_val,
                    weight_tensor,
                    loss_weights,
                )
            loss_exon = exon_loss_fn(exon_outputs, binary_exon_targets, weight=loss_weights, raw_targets=exon_targets)
        else:
            loss_exon = exon_loss_fn(exon_outputs, binary_exon_targets, raw_targets=exon_targets)

        # Optional smoothness regularization on exon predictions.
        if config.get('smooth_reg', False):
            preds = torch.sigmoid(exon_outputs)
            diffs = preds[:, 1:] - preds[:, :-1]
            smoothness_loss = torch.mean(torch.abs(diffs))
            loss_exon = loss_exon + smoothness_loss * config.get('smooth_factor', 1.0)

        # ---- Splice Site Loss ----
        # For splice site prediction, assume raw labels indicate class indices (0, 1, or 2).
        # Convert to integer type.
        ss_targets_int = ss_targets.long()
        # ss_outputs is of shape [batch, 3, L]. Transpose to [batch, L, 3] and flatten to [-1, 3].
        ss_logits = ss_outputs.transpose(1, 2).reshape(-1, 3)
        ss_targets_flat = ss_targets_int.reshape(-1)
        loss_ss = splice_site_loss_fn(ss_logits, ss_targets_flat)

        # ---- Combine Losses ----
        exon_loss_weight = config.get('exon_loss_weight', 1.0)
        ss_loss_weight = config.get('ss_loss_weight', 1.0)
        loss_total = exon_loss_weight * loss_exon + ss_loss_weight * loss_ss

        # L2 anchor regularization (anti-catastrophic forgetting)
        loss_l2 = torch.tensor(0.0, device=device)
        if anchor_weights is not None and l2_anchor_weight > 0:
            actual = model.module if hasattr(model, 'module') else model
            l2_sum = 0.0
            n_params = 0
            for name, p in actual.named_parameters():
                if p.requires_grad and name in anchor_weights:
                    l2_sum = l2_sum + ((p - anchor_weights[name]) ** 2).sum()
                    n_params += p.numel()
            if n_params > 0:
                loss_l2 = l2_anchor_weight * l2_sum / n_params
                loss_total = loss_total + loss_l2

        loss_total.backward()
        optimizer.step()

        total_loss += loss_total.item()
        total_loss_exon += loss_exon.item()
        total_loss_ss += loss_ss.item()
        total_loss_l2 += loss_l2.item()
        num_batches += 1
        start_data_loading = time.time()

    average_data_loading_time = total_data_loading_time / len(train_loader)
    if rank == 0:
        print(f'Average Data Loading Time:\t{average_data_loading_time:.4f} seconds')
        print(f'Total Data Loading Time:\t{total_data_loading_time:.4f} seconds')
        print(f'Total Epoch Time:\t\t{time.time() - start_epoch:.4f} seconds')

    n = max(num_batches, 1)
    return {
        'loss': total_loss / n,
        'loss_exon': total_loss_exon / n,
        'loss_ss': total_loss_ss / n,
        'loss_l2': total_loss_l2 / n,
    }

def get_args():
    parser = argparse.ArgumentParser(description="PyTorch Model Training")
    parser.add_argument('--working-dir', type=str, required=True,
                        help='Working directory containing training data and where outputs will be saved')
    parser.add_argument('--epochs', type=int, default=None, help='training epoch number')
    parser.add_argument('--finetune-last-n-layers', type=int, default=0, help='Number of last layers to train only (0 = train all layers)')
    parser.add_argument("--resume", type=str, default=None, help="Path to full checkpoint to *resume* training")
    parser.add_argument("--pretrained", type=str, default=None, help="Path to model weights to *finetune* from")
    parser.add_argument('--test2-dataset', type=str, default=None,
                        help="Path to the test2 dataset file (typically pretrain's test set for finetuning, and finetune's test set for pretrain).")
    parser.add_argument('--lr', type=float, default=None,
                    help="Learning rate to be used for training. If not provided, a default from config will be used.")
    parser.add_argument('--config', type=str, default='./config.yaml',
                    help="config file path")
    parser.add_argument('--run-id', type=str, default='NA',
                    help="this run's id in order to label the run and avoid conflict")
    parser.add_argument('--replay-dataset', type=str, default=None,
                        help='Path to a training file (e.g. gencode train.txt) to mix in for replay.')
    parser.add_argument('--replay-ratio', type=float, default=0.3,
                        help='Replay samples as fraction of main training samples (default: 0.3).')
    parser.add_argument('--unfreeze-schedule', type=str, default=None,
                        help='Progressive unfreezing: "layers:epochs[:lr]" per phase.')
    args = parser.parse_args()
    return args

def main():
    args = get_args()
    # Initialize DDP
    local_rank, rank, world_size = setup_ddp()
    device = torch.device(f'cuda:{local_rank}')

    # print time
    now = datetime.datetime.now()
    current_date_time = now.strftime("%Y-%m-%d %H:%M:%S")
    if rank == 0:
        print("Current Date and Time =", current_date_time)

    # Load hyperparameters from YAML file
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Use working directory from command line argument
    working_dir = args.working_dir
    if rank == 0:
        print(f"Working directory: {working_dir}")
        # Ensure working directory exists
        os.makedirs(working_dir, exist_ok=True)

    set_random_seed(config['random_seed'] + rank)  # Different seed per rank for data shuffling

    if rank == 0:
        print(f"Device: {device}")
        print(f'World Size (Total GPUs): {world_size}')

    loaders = {}
    samplers = {}

    initial_batch_size = config['initial_batch_size']
    initial_learning_rate = args.lr if args.lr is not None else config['initial_learning_rate']
    initial_num_workers = config['initial_num_workers']

    # Separate SS head LR (optional)
    ss_lr_fixed_raw = config.get('ss_lr_fixed', None)
    ss_lr_fixed = float(ss_lr_fixed_raw) * world_size if ss_lr_fixed_raw is not None else None

    # Progressive unfreezing schedule (optional)
    unfreeze_schedule, sched_total_epochs = parse_unfreeze_schedule(args.unfreeze_schedule)
    finetune_n = args.finetune_last_n_layers
    if unfreeze_schedule is not None:
        finetune_n = unfreeze_schedule.get(0, {}).get("layers", args.finetune_last_n_layers)
        # Check if any phase specifies an LR
        schedule_has_lr = any(v.get("lr") is not None for v in unfreeze_schedule.values())
        if schedule_has_lr:
            phase0_lr = unfreeze_schedule.get(0, {}).get("lr")
            if phase0_lr is not None:
                initial_learning_rate = phase0_lr
        if rank == 0:
            print(f"Progressive unfreeze schedule: {unfreeze_schedule} "
                  f"(total {sched_total_epochs} epochs)")
    else:
        schedule_has_lr = False

    # For DDP, batch_size is per GPU
    batch_size = initial_batch_size
    learning_rate = initial_learning_rate * world_size  # Scale learning rate with world size
    num_workers = initial_num_workers

    if rank == 0:
        print('batch size per GPU: ', batch_size)
        print('learning rate (scaled): ', learning_rate)
        print('num workers: ', num_workers)

    # Process datasets from config (works for both pretraining and finetuning)
    for dataset in config['datasets']:
        # Skip 'test2' dataset if args.test2_dataset is provided
        if dataset == 'test2' and args.test2_dataset is not None:
            if rank == 0:
                print("Skipping reading 'test2' dataset from config because a test2 dataset argument is provided.")
            continue

        if rank == 0:
            print(f'Start reading {dataset} dataset file...')
        dataset_path = os.path.join(working_dir, 'training', f'{dataset}.txt')

        # Skip test2 if file doesn't exist and no argument provided
        if dataset == 'test2' and not os.path.exists(dataset_path):
            if rank == 0:
                print(f"Skipping 'test2' dataset because file does not exist: {dataset_path}")
            continue

        # Dataset always returns RAW labels; train/evaluate convert as needed
        curr_dataset = STEPSeqTextMultiDataset(dataset_path)
        if rank == 0:
            print(f'Dataset path: {dataset_path}, reading done.')

        if config['subset_size'] is not None:
            subset_indices = list(range(config['subset_size']))
            curr_dataset = Subset(curr_dataset, subset_indices)

        if dataset == 'train':
            train_dataset = curr_dataset
        else:
            # Create DistributedSampler for validation/test sets
            sampler = DistributedSampler(curr_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            samplers[dataset] = sampler
            loaders[dataset] = DataLoader(
                curr_dataset, batch_size=batch_size, sampler=sampler,
                num_workers=num_workers, pin_memory=config['pin_memory']
            )

    # Replay: mix in samples from another dataset to prevent forgetting
    if args.replay_dataset and 'train_dataset' in locals():
        import random as _random
        replay_rng = _random.Random(config['random_seed'])
        if rank == 0:
            print(f'Loading replay dataset: {args.replay_dataset}')
        replay_full = STEPSeqTextMultiDataset(args.replay_dataset)
        n_main = len(train_dataset)
        n_replay = min(int(n_main * args.replay_ratio), len(replay_full))
        replay_indices = replay_rng.sample(range(len(replay_full)), n_replay)
        replay_subset = Subset(replay_full, replay_indices)
        train_dataset = ConcatDataset([train_dataset, replay_subset])
        if rank == 0:
            print(f'Replay: {n_main} main + {n_replay} replay = {len(train_dataset)} total '
                  f'(ratio={args.replay_ratio}, actual={n_replay/n_main:.2f})')

    # Create DataLoader for the training dataset (if available).
    train_gen = torch.Generator()
    train_gen.manual_seed(config['random_seed'])          # same seed every run

    if 'train_dataset' in locals():
        # Create DistributedSampler for training set with shuffle=True
        train_sampler = DistributedSampler(train_dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=config['random_seed'])
        samplers['train'] = train_sampler
        loaders['train'] = DataLoader(
            train_dataset, batch_size=batch_size, sampler=train_sampler,
            num_workers=num_workers, pin_memory=config['pin_memory']
        )
    else:
        raise RuntimeError("No training dataset is available.")

    # Load the test2 dataset if provided
    if args.test2_dataset:
        if not os.path.exists(args.test2_dataset):
            if rank == 0:
                print(f"Warning: test2 dataset file does not exist: {args.test2_dataset}. Skipping test2 evaluation.")
        else:
            if rank == 0:
                print(f'Start reading test2 dataset file {args.test2_dataset} ...')
            test2_dataset = STEPSeqTextMultiDataset(args.test2_dataset)
            if rank == 0:
                print('test2 reading done.')
            test2_sampler = DistributedSampler(test2_dataset, num_replicas=world_size, rank=rank, shuffle=False)
            samplers['test2'] = test2_sampler
            loaders['test2'] = DataLoader(
                test2_dataset, batch_size=batch_size, sampler=test2_sampler,
                num_workers=num_workers, pin_memory=config['pin_memory']
            )

    # model setting -------------------------------------------------------
    L = config['L']
    W = config['W']
    AR = config['AR']
    if rank == 0:
        print('L', L)
        print('W', W)
        print('AR', AR)
    model = STEP_Multi(L=L, W=W, AR=AR)
    model.to(device)

    # Wrap model with DDP
    # Progressive unfreezing freezes backbone params, requiring find_unused_parameters=True
    _ddp_find_unused = unfreeze_schedule is not None
    model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=_ddp_find_unused)

    # model setting -------------------------------------------------------

    start_epoch = 0
    # Use microseconds + PID to prevent timestamp collisions between simultaneous runs
    timestamp_suffix = now.strftime("_%Y%m%d_%H%M%S") + f"_{now.microsecond:06d}_pid{os.getpid()}"
    learning_rate_str = str(initial_learning_rate).split('.')[-1]
    learning_rate_suffix = f"_lr{learning_rate_str}"
    run_id_suffix = f"_run_{args.run_id}"

    # Load model weights if specified
    anchor_weights = None
    if args.resume:                           # FULL checkpoint → resume
        # Create optimizer before loading checkpoint (it will be overwritten by checkpoint state)
        optimizer = optim.AdamW(_build_param_groups(model, learning_rate, config['weight_decay'], ss_lr_fixed))
        start_epoch = load_checkpoint(args.resume, model, optimizer, dataloader=loaders['train'], map_location=device)
        curr_run_weights_dir_name = args.resume.split('/')[-2]
        if rank == 0:
            print('Resume training and save weights in ', curr_run_weights_dir_name)

        # L2 anchor: if --pretrained is also given, load those weights as anchor
        l2_anchor_weight = float(config.get('l2_anchor_weight', 0))
        if l2_anchor_weight > 0 and args.pretrained:
            anchor_model = STEP_Multi(L=L, W=W, AR=AR).to(device)
            anchor_ckpt = torch.load(args.pretrained, map_location=device)
            anchor_model.load_state_dict(anchor_ckpt['model'])
            anchor_weights = {n: p.clone().detach() for n, p in anchor_model.named_parameters()}
            del anchor_model, anchor_ckpt
            if rank == 0:
                print(f"L2 anchor regularization enabled from pretrained (weight={l2_anchor_weight})")
    elif args.pretrained:                     # WEIGHTS ONLY → finetune
        load_checkpoint(args.pretrained, model, map_location=device, model_only=True)

        # Capture anchor weights for L2 regularization (before any freezing)
        l2_anchor_weight = float(config.get('l2_anchor_weight', 0))
        if l2_anchor_weight > 0:
            actual_model = model.module if hasattr(model, 'module') else model
            anchor_weights = {n: p.clone().detach() for n, p in actual_model.named_parameters()}
            if rank == 0:
                print(f"L2 anchor regularization enabled (weight={l2_anchor_weight})")

        # ft naming
        if unfreeze_schedule:
            freeze_suffix = "_sched"
        else:
            freeze_suffix = f"_f{args.finetune_last_n_layers}" if args.finetune_last_n_layers > 0 else ""
        curr_run_weights_dir_name = f'ft{freeze_suffix}{learning_rate_suffix}{run_id_suffix}{timestamp_suffix}'
        if rank == 0:
            print(f"Finetuning from pretrained weights: {args.pretrained}")

        # Freeze layers BEFORE creating optimizer
        if unfreeze_schedule:
            # Progressive unfreezing: apply phase 0 freeze
            actual_model = model.module if hasattr(model, 'module') else model
            actual_model.set_trainable_layers(finetune_n)
            if rank == 0:
                print(f"[Schedule] Phase 0: {finetune_n} trainable backbone layers")
        elif args.finetune_last_n_layers > 0:
            freeze_all_layers_but_last_n(model, args.finetune_last_n_layers)

        # Create optimizer AFTER freezing (only trainable params will be included)
        optimizer = optim.AdamW(_build_param_groups(model, learning_rate, config['weight_decay'], ss_lr_fixed))
    else:
        curr_run_weights_dir_name = f'pt{learning_rate_suffix}{run_id_suffix}{timestamp_suffix}'
        if rank == 0:
            print("Training from scratch")
        # Create optimizer for training from scratch
        optimizer = optim.AdamW(_build_param_groups(model, learning_rate, config['weight_decay'], ss_lr_fixed))

    # Determine total epochs
    if sched_total_epochs is not None:
        epochs = sched_total_epochs
    elif args.epochs is not None:
        epochs = args.epochs
    else:
        epochs = config['num_epochs']

    # Save config snapshot before training (only rank 0)
    if args.replay_dataset:
        config['replay_dataset'] = args.replay_dataset
        config['replay_ratio'] = args.replay_ratio
    if rank == 0:
        ckpt_dir = os.path.join(working_dir, 'model_weights', curr_run_weights_dir_name)
        os.makedirs(ckpt_dir, exist_ok=True)
        config_save_path = os.path.join(ckpt_dir, 'config_snapshot.yaml')
        with open(config_save_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        print(f"Config snapshot saved -> {config_save_path}")

    # Progressive unfreezing state
    _current_unfreeze_n = finetune_n
    _current_base_lr = initial_learning_rate
    phase_ckpt = config.get('phase_ckpt', 'best')
    best_val_metric = -float('inf')
    best_epoch_in_phase = -1

    # Cosine LR scheduler (not compatible with progressive unfreezing)
    lr_schedule = config.get('lr_schedule', 'constant')
    scheduler = None
    if lr_schedule == 'cosine' and unfreeze_schedule is None:
        warmup_epochs = int(config.get('warmup_epochs', 0))
        min_lr_val = float(config.get('min_lr', 0.0))
        min_lr_scaled = min_lr_val * world_size
        total_sched_epochs = epochs

        if warmup_epochs > 0:
            warmup_sched = LinearLR(optimizer, start_factor=0.1, end_factor=1.0,
                                    total_iters=warmup_epochs)
            cosine_sched = CosineAnnealingLR(optimizer,
                                             T_max=max(total_sched_epochs - warmup_epochs, 1),
                                             eta_min=min_lr_scaled)
            scheduler = SequentialLR(optimizer,
                                     schedulers=[warmup_sched, cosine_sched],
                                     milestones=[warmup_epochs])
        else:
            scheduler = CosineAnnealingLR(optimizer, T_max=total_sched_epochs,
                                          eta_min=min_lr_scaled)

        # Restore scheduler state if resuming from a checkpoint
        if args.resume and start_epoch > 0:
            ckpt = torch.load(args.resume, map_location='cpu')
            if ckpt.get('scheduler') is not None:
                scheduler.load_state_dict(ckpt['scheduler'])
                if rank == 0:
                    print(f"Restored scheduler state from checkpoint (epoch {start_epoch})")
            else:
                # Fallback for old checkpoints without scheduler state
                for _ in range(start_epoch):
                    scheduler.step()
                if rank == 0:
                    print(f"Fast-forwarded scheduler {start_epoch} steps (no saved state)")
            del ckpt

        if rank == 0:
            print(f"Cosine LR scheduler: warmup={warmup_epochs}, min_lr={min_lr_val}, "
                  f"total_epochs={total_sched_epochs}")

    for epoch in range(start_epoch, epochs):
        # Set epoch for DistributedSampler to ensure proper shuffling
        if 'train' in samplers:
            samplers['train'].set_epoch(epoch)

        # --- Progressive unfreezing: phase transition ---
        if unfreeze_schedule and epoch in unfreeze_schedule:
            phase = unfreeze_schedule[epoch]
            n_layers = phase.get("layers", _current_unfreeze_n)
            phase_lr = phase.get("lr", _current_base_lr)
            desired_scaled_lr = phase_lr * world_size

            # Load best or last checkpoint from previous phase
            if epoch > start_epoch:  # skip for the very first phase
                if phase_ckpt == 'best' and best_epoch_in_phase > 0:
                    best_epoch_tensor = torch.tensor([best_epoch_in_phase], dtype=torch.long, device=device)
                    dist.broadcast(best_epoch_tensor, src=0)
                    best_ep = best_epoch_tensor.item()
                    best_ckpt_path = os.path.join(ckpt_dir, f'ckpt_epoch_{best_ep}.pth')
                    dist.barrier()
                    load_checkpoint(best_ckpt_path, model, map_location=device, model_only=True)
                    if rank == 0:
                        print(f"[Schedule] Loaded best checkpoint from epoch {best_ep}")
                else:
                    if rank == 0:
                        print(f"[Schedule] Using last epoch weights (epoch {epoch})")

            # Reset phase tracking
            best_val_metric = -float('inf')
            best_epoch_in_phase = -1

            if n_layers != _current_unfreeze_n:
                actual_model = model.module if hasattr(model, 'module') else model
                actual_model.set_trainable_layers(n_layers)
                dist.barrier()
                model = DDP(actual_model, device_ids=[local_rank], output_device=local_rank,
                            find_unused_parameters=_ddp_find_unused)
                optimizer = optim.AdamW(_build_param_groups(model, desired_scaled_lr,
                                                            config['weight_decay'], ss_lr_fixed))
                _current_unfreeze_n = n_layers
                _current_base_lr = phase_lr
                learning_rate = desired_scaled_lr
                if rank == 0:
                    print(f"[Schedule] Epoch {epoch}: unfreezing {n_layers} layers, LR -> {phase_lr}")
            elif schedule_has_lr and phase_lr != _current_base_lr:
                for pg in optimizer.param_groups:
                    if pg.get('ss_head'):
                        pg['lr'] = ss_lr_fixed if ss_lr_fixed is not None else desired_scaled_lr
                    else:
                        pg['lr'] = desired_scaled_lr
                _current_base_lr = phase_lr
                learning_rate = desired_scaled_lr
                if rank == 0:
                    print(f"[Schedule] Epoch {epoch}: LR -> {phase_lr}")

        train_losses = train(model, loaders['train'], optimizer, device, config, rank,
                             anchor_weights=anchor_weights)

        # Step cosine LR scheduler (after training, before evaluation)
        if scheduler is not None:
            scheduler.step()
            # Restore SS head fixed LR (scheduler modifies all param groups)
            if ss_lr_fixed is not None:
                for pg in optimizer.param_groups:
                    if pg.get('ss_head'):
                        pg['lr'] = ss_lr_fixed

        # Only rank 0 saves checkpoints and logs performance
        if rank == 0:
            # Ensure model_weights directory exists
            ckpt_dir = os.path.join(working_dir, 'model_weights', curr_run_weights_dir_name)
            os.makedirs(ckpt_dir, exist_ok=True)
            save_path = os.path.join(ckpt_dir, f'ckpt_epoch_{epoch+1}.pth')
            performance_file = os.path.join(ckpt_dir, f'performance{run_id_suffix}{timestamp_suffix}.tsv')
            save_checkpoint(save_path,
                            epoch+1, model, optimizer, scheduler=scheduler,
                            dataloader=loaders['train'])
            l2_str = f' l2={train_losses["loss_l2"]:.6f}' if train_losses["loss_l2"] > 0 else ''
            lr_str = f' lr={optimizer.param_groups[0]["lr"]/world_size:.6f}' if scheduler is not None else ''
            print(f'Epoch {epoch+1}, Loss: {train_losses["loss"]:.4f} '
                  f'exon={train_losses["loss_exon"]:.4f} ss={train_losses["loss_ss"]:.4f}{l2_str}{lr_str}')

        # Evaluate on all ranks (for proper distributed evaluation)
        # CRITICAL: With DistributedSampler, each GPU only evaluates a subset of the data.
        # We must aggregate RAW COUNTS (not metrics) across all ranks to get correct performance.
        for split in ('val', 'test', 'test2'):
            if split not in loaders:
                continue

            # Get raw counts from each rank
            raw_counts = evaluate(model, loaders[split], device, return_raw_counts=True)

            # Aggregate raw counts across all ranks using all_reduce
            # For scalar counts (TP, FP, TN, FN, etc.)
            scalar_keys = ['exon_tp', 'exon_fp', 'exon_tn', 'exon_fn', 'seg_tp', 'seg_fp', 'seg_fn']
            scalar_values = torch.tensor([raw_counts[k] for k in scalar_keys], dtype=torch.float64, device=device)
            dist.all_reduce(scalar_values, op=dist.ReduceOp.SUM)

            # Update raw_counts with aggregated scalars
            for i, k in enumerate(scalar_keys):
                raw_counts[k] = scalar_values[i].item()

            # Aggregate per-label exon counts across ranks
            plc = raw_counts.get('per_label_counts', {})
            if plc:
                per_label_values = []
                per_label_keys = []
                for label in sorted(plc.keys()):
                    for metric in ('tp', 'fp', 'tn', 'fn'):
                        per_label_keys.append((label, metric))
                        per_label_values.append(plc[label][metric])
                pl_tensor = torch.tensor(per_label_values, dtype=torch.float64, device=device)
                dist.all_reduce(pl_tensor, op=dist.ReduceOp.SUM)
                for idx, (label, metric) in enumerate(per_label_keys):
                    plc[label][metric] = int(pl_tensor[idx].item())

            # For confusion matrix (9 values flattened from 3x3)
            ss_confusion_tensor = torch.tensor(raw_counts['ss_confusion'], dtype=torch.float64, device=device)
            dist.all_reduce(ss_confusion_tensor, op=dist.ReduceOp.SUM)
            raw_counts['ss_confusion'] = ss_confusion_tensor.cpu().numpy().tolist()

            # For PRAUC data, we need to gather from all ranks (only on rank 0)
            # Since PRAUC data can be large, we'll skip gathering and just use rank 0's subsample
            # (This is a compromise - for truly accurate PRAUC, we'd need to gather all data)
            # Alternatively, we could use dist.gather() to collect all PRAUC data on rank 0

            # Only rank 0 computes final metrics, prints, and saves results
            if rank == 0:
                # Compute final metrics from aggregated counts
                aggregated_res = compute_metrics_from_counts(raw_counts)
                print_selected_metrics(split, aggregated_res)
                res_row = {"Epoch": epoch+1, "Dataset": split}
                res_row.update(aggregated_res)
                save_results_to_tsv(res_row, performance_file)

                # Track best val metric for progressive unfreezing phase checkpoints
                if unfreeze_schedule and split == 'val':
                    val_metric = aggregated_res.get('Exon_MCC_bw', 0)
                    if val_metric > best_val_metric:
                        best_val_metric = val_metric
                        best_epoch_in_phase = epoch + 1
                        print(f"[Schedule] New best val Exon_MCC_bw: {val_metric:.4f} at epoch {epoch+1}")

    # Cleanup DDP
    cleanup_ddp()

if __name__ == "__main__":
    main()
