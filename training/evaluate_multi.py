
import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score, mean_squared_error,
    mean_absolute_error, matthews_corrcoef, average_precision_score, f1_score, precision_score, recall_score
)
import os
from collections import defaultdict


def iou_score(targets, predictions):
    # Ensure the arrays are boolean
    predictions_binary = (predictions >= 0.5).astype(np.bool_)
    targets_binary = targets.astype(np.bool_)

    # Calculate intersection and union
    # print(predictions_binary.shape)
    # print(targets_binary.shape)
    intersection = np.logical_and(predictions_binary, targets_binary).sum()
    union = np.logical_or(predictions_binary, targets_binary).sum()
    # print(intersection.shape)
    # print(union.shape)

    # Initialize IoU array
    iou = np.zeros_like(intersection, dtype=np.float32)

    # Avoid division by zero
    nonzero_union = union != 0
    iou[nonzero_union] = intersection[nonzero_union] / union[nonzero_union]

    return iou

def _process_batch_segments_worker(args):
    """
    Worker function for multiprocessing segment evaluation.
    Must be at module level to be picklable.
    """
    batch_data, minimal_gap_length, exon_length_threshold, mode, overlap_thresh, iou_thresh = args

    batch_seg = {"TP": 0, "FP": 0, "FN": 0}
    exon_probs = batch_data['exon_probs'].numpy()
    exon_targets = batch_data['exon_targets'].numpy()

    for i in range(exon_probs.shape[0]):
        coords = np.arange(len(exon_targets[i]))
        gt_binary = exon_targets[i].astype(bool)
        pred_binary = (exon_probs[i] >= 0.5)

        gt_segs = chain_gt_segments(gt_binary, coords)
        pred_segs = chain_predicted_segments(
            pred_binary, coords,
            minimal_gap=minimal_gap_length,
            min_length=exon_length_threshold
        )

        cm = segment_confusion_matrix(gt_segs, pred_segs, mode=mode,
                                    overlap_thresh=overlap_thresh, iou_thresh=iou_thresh)

        batch_seg['TP'] += cm["TP"]
        batch_seg['FP'] += cm["FP"]
        batch_seg['FN'] += cm["FN"]

    return batch_seg

def evaluate_nonagg(model, loader, device, output_dir=None, minimal_gap_length=50, exon_length_threshold=25, mode='iou', overlap_thresh=25, iou_thresh=0.5):
    # old one, without aggregation
    model.eval()
    if output_dir:
        tables_dir = os.path.join(output_dir, 'tables')
        os.makedirs(tables_dir, exist_ok=True)
        tsv_file = os.path.join(tables_dir, 'results.tsv')
        f = open(tsv_file, 'w')

    # Metrics for Exon Segmentation (regression + binary classification)
    total_samples = 0
    total_mse = 0
    total_rmse = 0
    total_mae = 0
    total_iou = 0
    total_bw_samples = 0
    total_bw_accuracy = 0
    total_bw_f1 = 0
    total_bw_precision = 0
    total_bw_recall = 0
    total_bw_mcc = 0
    total_bw_prauc = 0
    # Segment
    total_seg = {"TP":0, "FP":0, "FN":0, "IoU":0,
        "Precision": 0,
        "Recall": 0,
        "F1": 0}

    # Metrics for Splice Site Prediction (multi-class classification)
    total_ss_samples = 0
    total_ss_accuracy = 0
    total_ss_f1 = 0
    total_ss_precision = 0
    total_ss_recall = 0
    total_ss_mcc = 0
    total_ss_prauc = 0


    with torch.no_grad():
        for inputs, exon_targets, ss_targets in loader:
            inputs = inputs.to(device)
            exon_targets = exon_targets.to(device)
            ss_targets = ss_targets.to(device)

            # Forward pass: model returns two outputs: exon_output and ss_output.
            exon_outputs, ss_outputs = model(inputs)
            # For the exon head, squeeze out the channel dimension: shape becomes [batch, L]
            exon_outputs = exon_outputs.squeeze(dim=1)

            # --- Exon Segmentation Evaluation ---
            exon_predictions = torch.sigmoid(exon_outputs).detach().cpu().numpy()
            exon_actuals = exon_targets.detach().cpu().numpy()

            # --- Splice Site Evaluation ---
            # For the splice site head, compute softmax probabilities.
            ss_probabilities = torch.softmax(ss_outputs, dim=1).detach().cpu().numpy()  # shape: [batch, 3, L]
            ss_actuals = ss_targets.detach().cpu().numpy()

            # Process each sample in the batch for exon metrics.
            for i in range(exon_actuals.shape[0]):
                sample_exon_actuals = exon_actuals[i]  # shape: [L]
                sample_exon_predictions = exon_predictions[i]  # shape: [L]
                binary_exon_predictions = (sample_exon_predictions >= 0.5).astype(int)

                # Bitwise
                mse = mean_squared_error(sample_exon_actuals, sample_exon_predictions)
                rmse = np.sqrt(mse)
                mae = mean_absolute_error(sample_exon_actuals, sample_exon_predictions)
                iou = iou_score(sample_exon_actuals, sample_exon_predictions)

                if np.any(sample_exon_actuals == 0) and np.any(sample_exon_actuals == 1):
                    bw_accuracy = accuracy_score(sample_exon_actuals, binary_exon_predictions)
                    bw_f1 = f1_score(sample_exon_actuals, binary_exon_predictions, average='macro')
                    bw_precision = precision_score(sample_exon_actuals, binary_exon_predictions, average='macro', zero_division=0)
                    bw_recall = recall_score(sample_exon_actuals, binary_exon_predictions, average='macro', zero_division=0)
                    bw_mcc = matthews_corrcoef(sample_exon_actuals, binary_exon_predictions)
                    bw_prauc = average_precision_score(sample_exon_actuals, sample_exon_predictions)
                    total_bw_accuracy += bw_accuracy
                    total_bw_f1 += bw_f1
                    total_bw_precision += bw_precision
                    total_bw_recall += bw_recall
                    total_bw_mcc += bw_mcc
                    total_bw_prauc += bw_prauc
                    total_bw_samples += 1
                total_mse += mse
                total_rmse += rmse
                total_mae += mae
                total_iou += iou

                # Segment level
                coords = np.arange(len(exon_actuals[i]))
                gt_binary = exon_actuals[i].astype(bool)
                pred_binary = (exon_predictions[i] >= 0.5)

                # 1) ground-truth segments (contiguous 1’s)
                gt_segs = chain_gt_segments(gt_binary, coords)

                # 2) predicted segments (with gap‐merge + length filter)
                pred_segs = chain_predicted_segments(
                    pred_binary, coords,
                    minimal_gap=minimal_gap_length,
                    min_length=exon_length_threshold
                )

                # 3) compute segment‐level stats
                cm = segment_confusion_matrix(gt_segs, pred_segs, mode=mode, overlap_thresh=overlap_thresh, iou_thresh=iou_thresh)

                # 4) accumulate into your totals
                total_seg['TP'] += cm["TP"]
                total_seg['FP']  += cm["FP"]
                total_seg['FN']  += cm["FN"]
                # total_seg['IoU'] += seg_stats["IoU"]

                total_samples += 1

            # Process each sample in the batch for splice site metrics.
            # For each sample, ss_probabilities has shape [3, L] and ss_actuals has shape [L].
            for i in range(ss_actuals.shape[0]):
                sample_ss_actuals = ss_actuals[i]  # shape: [L]
                sample_ss_prob = ss_probabilities[i]  # shape: [3, L]
                sample_ss_pred_classes = np.argmax(sample_ss_prob, axis=0)  # shape: [L]
                # Convert actual labels to int.
                sample_ss_actuals_int = sample_ss_actuals.astype(int)

                if len(np.unique(sample_ss_actuals_int)) > 1:
                    ss_accuracy = accuracy_score(sample_ss_actuals_int, sample_ss_pred_classes)
                    ss_f1 = f1_score(sample_ss_actuals_int, sample_ss_pred_classes, average='macro')
                    ss_precision = precision_score(sample_ss_actuals_int, sample_ss_pred_classes, average='macro', zero_division=0)
                    ss_recall = recall_score(sample_ss_actuals_int, sample_ss_pred_classes, average='macro', zero_division=0)
                    ss_mcc = matthews_corrcoef(sample_ss_actuals_int, sample_ss_pred_classes)
                    try:
                        ss_prauc = average_precision_score(sample_ss_actuals_int, sample_ss_prob.T, average='macro')
                    except Exception:
                        ss_prauc = 0
                    total_ss_accuracy += ss_accuracy
                    total_ss_f1 += ss_f1
                    total_ss_precision += ss_precision
                    total_ss_recall += ss_recall
                    total_ss_mcc += ss_mcc
                    total_ss_prauc += ss_prauc
                    total_ss_samples += 1

            if output_dir:
                for idx, (pred, act) in enumerate(zip(exon_predictions, exon_actuals)):
                    pred_str = ",".join(map(str, pred.flatten()))
                    act_str = ",".join(map(str, act.flatten()))
                    info_str = f'{total_samples - 1}_{idx}'
                    f.write(f"{pred_str}\t{act_str}\t{info_str}\n")

    # Average metrics for exon segmentation.
    avg_mse = total_mse / total_samples
    avg_rmse = total_rmse / total_samples
    avg_mae = total_mae / total_samples
    avg_iou = total_iou / total_samples
    avg_bw_accuracy = total_bw_accuracy / total_bw_samples if total_bw_samples > 0 else 0
    avg_bw_f1 = total_bw_f1 / total_bw_samples if total_bw_samples > 0 else 0
    avg_bw_precision = total_bw_precision / total_bw_samples if total_bw_samples > 0 else 0
    avg_bw_recall = total_bw_recall / total_bw_samples if total_bw_samples > 0 else 0
    avg_bw_mcc = total_bw_mcc / total_bw_samples if total_bw_samples > 0 else 0
    avg_bw_prauc = total_bw_prauc / total_bw_samples if total_bw_samples > 0 else 0
    # Segment Level
    avg_seg_f1, avg_seg_precision, avg_seg_recall = segment_performance_metrics(
        total_seg['TP'],
        total_seg['FP'],
        total_seg['FN'],
    )

    # Average metrics for splice site prediction.
    avg_bw_ss_accuracy = total_ss_accuracy / total_ss_samples if total_ss_samples > 0 else 0
    avg_bw_ss_f1 = total_ss_f1 / total_ss_samples if total_ss_samples > 0 else 0
    avg_bw_ss_precision = total_ss_precision / total_ss_samples if total_ss_samples > 0 else 0
    avg_bw_ss_recall = total_ss_recall / total_ss_samples if total_ss_samples > 0 else 0
    avg_bw_ss_mcc = total_ss_mcc / total_ss_samples if total_ss_samples > 0 else 0
    avg_bw_ss_prauc = total_ss_prauc / total_ss_samples if total_ss_samples > 0 else 0

    metrics = {
        # 'Exon_MSE': avg_mse,
        # 'Exon_RMSE': avg_rmse,
        # 'Exon_MAE': avg_mae,
        # 'Exon_IoU': avg_iou,
        'Exon_F1_seg': avg_seg_f1,
        'Exon_Precision_seg': avg_seg_precision,
        'Exon_Recall_seg': avg_seg_recall,
        # 'Exon_IoU_seg': avg_seg_iou,
        'Exon_Accuracy_bw': avg_bw_accuracy,
        'Exon_MCC_bw': avg_bw_mcc,
        'Exon_PRAUC_bw': avg_bw_prauc,
        'Exon_F1_bw': avg_bw_f1,
        'Exon_Precision_bw': avg_bw_precision,
        'Exon_Recall_bw': avg_bw_recall,
        'SS_Accuracy_bw': avg_bw_ss_accuracy,
        'SS_F1_bw': avg_bw_ss_f1,
        'SS_Precision_bw': avg_bw_ss_precision,
        'SS_Recall_bw': avg_bw_ss_recall,
        'SS_MCC_bw': avg_bw_ss_mcc,
        'SS_PRAUC_bw': avg_bw_ss_prauc,
    }

    return metrics

def evaluate(model, loader, device, output_dir=None, minimal_gap_length=50,
                      exon_length_threshold=25, mode='iou', overlap_thresh=25, iou_thresh=0.5, rank=0,
                      return_raw_counts=False):
    """
    Evaluate the model on the given data loader.

    Args:
        model: The model to evaluate
        loader: DataLoader for evaluation data
        device: Device to run evaluation on
        output_dir: Directory to save output files (only rank 0 writes)
        minimal_gap_length: Minimum gap length for segment merging
        exon_length_threshold: Minimum exon length threshold
        mode: Segment matching mode ('iou' or 'overlap')
        overlap_thresh: Overlap threshold for segment matching
        iou_thresh: IoU threshold for segment matching
        rank: Process rank for DDP (default: 0, only rank 0 writes output files)
        return_raw_counts: If True, return raw counts for DDP aggregation instead of final metrics

    Returns:
        If return_raw_counts=False: Dictionary of evaluation metrics
        If return_raw_counts=True: Dictionary of raw counts (TP, FP, TN, FN, confusion matrices, etc.)
    """
    model.eval()

    # Pre-allocate lists for better memory efficiency
    all_exon_predictions = []
    all_exon_targets = []
    all_ss_predictions = []
    all_ss_targets = []

    # Store raw outputs for later CPU processing
    raw_outputs_for_segments = []

    # Phase 1: GPU inference only (keep GPU busy)
    with torch.no_grad():
        for batch_idx, (inputs, exon_targets, ss_targets) in enumerate(loader):
            print(f"Processing batch {batch_idx+1}/{len(loader)}", end='\r')
            inputs = inputs.to(device)
            exon_targets = exon_targets.to(device)
            ss_targets = ss_targets.to(device)

            # Forward pass
            exon_outputs, ss_outputs = model(inputs)
            exon_outputs = exon_outputs.squeeze(dim=1)

            # Apply activation functions on GPU
            exon_probs = torch.sigmoid(exon_outputs)
            ss_probs = torch.softmax(ss_outputs, dim=1)

            # Convert RAW exon targets to BINARY for evaluation metrics
            # (exon_targets are raw: 0, 5, 6, 7, etc.)
            binary_exon_targets = (exon_targets != 0).float()

            # Move to CPU immediately to avoid GPU memory accumulation
            exon_probs_cpu = exon_probs.cpu()
            raw_exon_targets_cpu = exon_targets.cpu()  # Store RAW exon targets for TSV output
            binary_exon_targets_cpu = binary_exon_targets.cpu()
            ss_probs_cpu = ss_probs.cpu()
            ss_targets_cpu = ss_targets.cpu()

            # Store CPU tensors for aggregated metrics
            all_exon_predictions.append(exon_probs_cpu)
            all_exon_targets.append(binary_exon_targets_cpu)  # Store BINARY exon targets for metrics
            all_ss_predictions.append(ss_probs_cpu)
            all_ss_targets.append(ss_targets_cpu)

            # Store for segment processing later (reuse same tensors, no duplication)
            raw_outputs_for_segments.append({
                'exon_probs': exon_probs_cpu,
                'exon_targets_raw': raw_exon_targets_cpu,  # Store RAW exon targets for TSV output
                'exon_targets': binary_exon_targets_cpu,  # Store BINARY exon targets for segment metrics
                'ss_probs': ss_probs_cpu,
                'ss_targets': ss_targets_cpu,
                'batch_idx': batch_idx
            })

    # Phase 2: Compute aggregated metrics efficiently using incremental confusion matrices
    # Instead of concatenating everything, compute confusion matrix components incrementally

    # Exon metrics - accumulate confusion matrix components
    exon_tp, exon_fp, exon_tn, exon_fn = 0, 0, 0, 0
    exon_prauc_targets = []
    exon_prauc_preds = []

    # Splice site metrics - accumulate confusion matrix for 3 classes
    ss_confusion = np.zeros((3, 3), dtype=np.int64)
    ss_prauc_targets = []
    ss_prauc_preds = []

    # Per-label exon metrics (labels 5=internal-CDS, 6=internal-nonCDS, 7=terminal)
    # Mask: only evaluate positions where GT is the target label or 0 (background)
    exon_label_names = {5: 'intCDS', 6: 'intNonCDS', 7: 'terminal'}
    per_label_counts = {label: {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0} for label in exon_label_names}

    for batch_idx_ph2, (exon_probs_batch, exon_targets_batch, ss_probs_batch, ss_targets_batch) in enumerate(zip(
        all_exon_predictions, all_exon_targets, all_ss_predictions, all_ss_targets
    )):
        # Exon confusion matrix components (batch-level)
        # exon_probs_batch: [batch_size, L], exon_targets_batch: [batch_size, L]
        exon_probs_np = exon_probs_batch.numpy().flatten()
        exon_targets_np = exon_targets_batch.numpy().flatten()
        exon_preds_np = (exon_probs_np >= 0.5).astype(int)

        # Per-label evaluation using raw exon targets
        raw_exon_targets_np = raw_outputs_for_segments[batch_idx_ph2]['exon_targets_raw'].numpy().flatten()
        for label in exon_label_names:
            # Mask: only positions where GT is this label or 0 (background)
            mask = (raw_exon_targets_np == label) | (raw_exon_targets_np == 0)
            if not np.any(mask):
                continue
            masked_gt = (raw_exon_targets_np[mask] == label).astype(int)  # 1 where GT is this label
            masked_pred = exon_preds_np[mask]
            per_label_counts[label]['tp'] += int(np.sum((masked_pred == 1) & (masked_gt == 1)))
            per_label_counts[label]['fp'] += int(np.sum((masked_pred == 1) & (masked_gt == 0)))
            per_label_counts[label]['tn'] += int(np.sum((masked_pred == 0) & (masked_gt == 0)))
            per_label_counts[label]['fn'] += int(np.sum((masked_pred == 0) & (masked_gt == 1)))

        # Accumulate confusion matrix
        exon_tp += np.sum((exon_preds_np == 1) & (exon_targets_np == 1))
        exon_fp += np.sum((exon_preds_np == 1) & (exon_targets_np == 0))
        exon_tn += np.sum((exon_preds_np == 0) & (exon_targets_np == 0))
        exon_fn += np.sum((exon_preds_np == 0) & (exon_targets_np == 1))

        # For PRAUC, we need to keep some samples (subsample if dataset is huge)
        if len(exon_prauc_targets) < 1000000:  # Keep at most 1M samples for PRAUC
            exon_prauc_targets.append(exon_targets_np)
            exon_prauc_preds.append(exon_probs_np)

        # Splice site confusion matrix
        # ss_probs_batch: [batch_size, 3, L], ss_targets_batch: [batch_size, L]
        ss_probs_np = ss_probs_batch.numpy()  # [batch_size, 3, L]
        ss_targets_np = ss_targets_batch.numpy()  # [batch_size, L]
        ss_preds_np = np.argmax(ss_probs_np, axis=1)  # [batch_size, L]

        # Flatten for confusion matrix computation
        ss_targets_flat = ss_targets_np.flatten()
        ss_preds_flat = ss_preds_np.flatten()

        # Accumulate confusion matrix for splice sites
        for true_label in range(3):
            for pred_label in range(3):
                ss_confusion[true_label, pred_label] += np.sum(
                    (ss_targets_flat == true_label) & (ss_preds_flat == pred_label)
                )

        # For PRAUC, keep some samples
        if len(ss_prauc_targets) < 1000000:
            ss_prauc_targets.append(ss_targets_flat)
            # Reshape probs for PRAUC: [batch_size, 3, L] -> [batch_size*L, 3]
            ss_probs_for_prauc = ss_probs_np.transpose(0, 2, 1).reshape(-1, 3)  # [batch_size*L, 3]
            ss_prauc_preds.append(ss_probs_for_prauc)

    # Compute exon metrics from confusion matrix
    exon_accuracy = (exon_tp + exon_tn) / (exon_tp + exon_tn + exon_fp + exon_fn)
    exon_precision = exon_tp / (exon_tp + exon_fp) if (exon_tp + exon_fp) > 0 else 0
    exon_recall = exon_tp / (exon_tp + exon_fn) if (exon_tp + exon_fn) > 0 else 0
    exon_f1 = 2 * exon_precision * exon_recall / (exon_precision + exon_recall) if (exon_precision + exon_recall) > 0 else 0

    # MCC from confusion matrix (use float64 to prevent overflow)
    exon_tp_f = np.float64(exon_tp)
    exon_fp_f = np.float64(exon_fp)
    exon_tn_f = np.float64(exon_tn)
    exon_fn_f = np.float64(exon_fn)

    mcc_numerator = (exon_tp_f * exon_tn_f) - (exon_fp_f * exon_fn_f)
    mcc_denominator = np.sqrt((exon_tp_f + exon_fp_f) * (exon_tp_f + exon_fn_f) * (exon_tn_f + exon_fp_f) * (exon_tn_f + exon_fn_f))
    exon_mcc = float(mcc_numerator / mcc_denominator) if mcc_denominator > 0 else 0.0

    # PRAUC (compute on subsampled data if needed)
    exon_prauc_targets_flat = np.concatenate(exon_prauc_targets) if exon_prauc_targets else np.array([])
    exon_prauc_preds_flat = np.concatenate(exon_prauc_preds) if exon_prauc_preds else np.array([])
    try:
        exon_prauc = average_precision_score(exon_prauc_targets_flat, exon_prauc_preds_flat) if len(exon_prauc_targets_flat) > 0 else 0
    except Exception:
        exon_prauc = 0

    exon_metrics = {
        'Exon_Accuracy_bw': exon_accuracy,
        'Exon_F1_bw': exon_f1,
        'Exon_Precision_bw': exon_precision,
        'Exon_Recall_bw': exon_recall,
        'Exon_MCC_bw': exon_mcc,
        'Exon_PRAUC_bw': exon_prauc,
    }

    # Per-label exon metrics
    for label, name in exon_label_names.items():
        c = per_label_counts[label]
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        exon_metrics[f'Exon_F1_bw_{name}'] = f1
        exon_metrics[f'Exon_Precision_bw_{name}'] = prec
        exon_metrics[f'Exon_Recall_bw_{name}'] = rec

    # Compute splice site metrics from confusion matrix
    ss_accuracy = np.trace(ss_confusion) / np.sum(ss_confusion) if np.sum(ss_confusion) > 0 else 0

    # Per-class precision, recall, f1
    ss_precisions = []
    ss_recalls = []
    ss_f1s = []
    for i in range(3):
        precision = ss_confusion[i, i] / np.sum(ss_confusion[:, i]) if np.sum(ss_confusion[:, i]) > 0 else 0
        recall = ss_confusion[i, i] / np.sum(ss_confusion[i, :]) if np.sum(ss_confusion[i, :]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        ss_precisions.append(precision)
        ss_recalls.append(recall)
        ss_f1s.append(f1)

    ss_precision_macro = np.mean(ss_precisions)
    ss_recall_macro = np.mean(ss_recalls)
    ss_f1_macro = np.mean(ss_f1s)

    # MCC for multi-class (from confusion matrix)
    # Use sklearn on confusion matrix directly is faster
    ss_prauc_targets_flat = np.concatenate(ss_prauc_targets) if ss_prauc_targets else np.array([])
    ss_prauc_preds_flat = np.vstack(ss_prauc_preds) if ss_prauc_preds else np.array([]).reshape(0, 3)

    try:
        # For MCC, we need actual predictions, reconstruct from confusion matrix efficiently
        ss_targets_for_mcc = []
        ss_preds_for_mcc = []
        for i in range(3):
            for j in range(3):
                count = int(ss_confusion[i, j])
                if count > 0:
                    ss_targets_for_mcc.extend([i] * count)
                    ss_preds_for_mcc.extend([j] * count)
        ss_mcc = matthews_corrcoef(ss_targets_for_mcc, ss_preds_for_mcc) if len(ss_targets_for_mcc) > 0 else 0
    except Exception:
        ss_mcc = 0

    try:
        ss_prauc = average_precision_score(ss_prauc_targets_flat, ss_prauc_preds_flat, average='macro') if len(ss_prauc_targets_flat) > 0 else 0
    except Exception:
        ss_prauc = 0

    ss_metrics = {
        'SS_Accuracy_bw': ss_accuracy,
        'SS_F1_bw': ss_f1_macro,
        'SS_Precision_bw': ss_precision_macro,
        'SS_Recall_bw': ss_recall_macro,
        'SS_MCC_bw': ss_mcc,
        'SS_PRAUC_bw': ss_prauc,
    }

    # Phase 3: CPU-intensive segment processing
    total_seg = {"TP": 0, "FP": 0, "FN": 0}

    # Process segments - can use multiprocessing if dataset is large
    # For smaller datasets or to avoid serialization overhead, use sequential processing
    # Disabled ProcessPoolExecutor to prevent OOM in DDP training:
    # fork() inherits the full process memory (~10GB datasets + eval buffers),
    # and with N DDP processes × 4 PPool workers = massive memory spike.
    # Sequential segment processing is fast enough and avoids this issue.
    use_multiprocessing = False

    if use_multiprocessing:
        try:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing as mp

            # Prepare arguments for each batch
            batch_args = [
                (batch_data, minimal_gap_length, exon_length_threshold, mode, overlap_thresh, iou_thresh)
                for batch_data in raw_outputs_for_segments
            ]

            # Use at most 4 workers or number of CPUs available
            max_workers = min(4, mp.cpu_count())
            with ProcessPoolExecutor(max_workers=max_workers) as executor:
                results = executor.map(_process_batch_segments_worker, batch_args)

                for batch_seg in results:
                    total_seg['TP'] += batch_seg['TP']
                    total_seg['FP'] += batch_seg['FP']
                    total_seg['FN'] += batch_seg['FN']
        except Exception as e:
            # Fallback to sequential processing if multiprocessing fails
            print(f"Multiprocessing failed ({e}), falling back to sequential processing")
            use_multiprocessing = False

    if not use_multiprocessing:
        # Sequential processing (more reliable, less overhead for small datasets)
        for batch_data in raw_outputs_for_segments:
            exon_probs = batch_data['exon_probs'].numpy()
            exon_targets = batch_data['exon_targets'].numpy()

            for i in range(exon_probs.shape[0]):
                coords = np.arange(len(exon_targets[i]))
                gt_binary = exon_targets[i].astype(bool)
                pred_binary = (exon_probs[i] >= 0.5)

                gt_segs = chain_gt_segments(gt_binary, coords)
                pred_segs = chain_predicted_segments(
                    pred_binary, coords,
                    minimal_gap=minimal_gap_length,
                    min_length=exon_length_threshold
                )

                cm = segment_confusion_matrix(gt_segs, pred_segs, mode=mode,
                                            overlap_thresh=overlap_thresh, iou_thresh=iou_thresh)

                total_seg['TP'] += cm["TP"]
                total_seg['FP'] += cm["FP"]
                total_seg['FN'] += cm["FN"]

    # Compute segment-level metrics
    seg_f1, seg_precision, seg_recall = segment_performance_metrics(
        total_seg['TP'], total_seg['FP'], total_seg['FN']
    )

    # Phase 4: Write to file if needed (do this last)
    # Only rank 0 writes output files in DDP setting
    if output_dir and rank == 0:
        tables_dir = os.path.join(output_dir, 'tables')
        os.makedirs(tables_dir, exist_ok=True)
        tsv_file = os.path.join(tables_dir, 'results.tsv')

        with open(tsv_file, 'w') as f:
            # Write header
            f.write("sample_idx\tposition\texon_prob\texon_target\tprob_neither\tprob_acceptor\tprob_donor\tss_pred_class\tss_true_class\n")

            sample_idx = 0
            for batch_data in raw_outputs_for_segments:
                exon_probs = batch_data['exon_probs'].numpy()  # [batch_size, L]
                exon_targets_raw = batch_data['exon_targets_raw'].numpy()  # [batch_size, L] - RAW labels (0, 5, 6, 7)
                ss_probs = batch_data['ss_probs'].numpy()  # [batch_size, 3, L]
                ss_targets = batch_data['ss_targets'].numpy()  # [batch_size, L]

                batch_size, num_classes, seq_len = ss_probs.shape

                for sample in range(batch_size):
                    for pos in range(seq_len):
                        exon_prob = exon_probs[sample, pos]
                        exon_target = int(exon_targets_raw[sample, pos])  # Use RAW exon targets, not binary
                        prob_neither = ss_probs[sample, 0, pos]
                        prob_acceptor = ss_probs[sample, 1, pos]
                        prob_donor = ss_probs[sample, 2, pos]
                        ss_pred_class = np.argmax(ss_probs[sample, :, pos])
                        ss_true_class = int(ss_targets[sample, pos])

                        f.write(f"{sample_idx}\t{pos}\t{exon_prob:.6f}\t{exon_target}\t{prob_neither:.6f}\t{prob_acceptor:.6f}\t{prob_donor:.6f}\t{ss_pred_class}\t{ss_true_class}\n")

                    sample_idx += 1

    # If return_raw_counts is True, return raw counts for DDP aggregation
    if return_raw_counts:
        raw_counts = {
            # Exon bitwise confusion matrix components
            'exon_tp': exon_tp,
            'exon_fp': exon_fp,
            'exon_tn': exon_tn,
            'exon_fn': exon_fn,
            # Exon segment counts
            'seg_tp': total_seg['TP'],
            'seg_fp': total_seg['FP'],
            'seg_fn': total_seg['FN'],
            # Splice site confusion matrix (flattened 3x3 = 9 values)
            'ss_confusion': ss_confusion.flatten().tolist(),  # Convert to list for easier serialization
            # PRAUC data (subsampled) - we'll concatenate across ranks
            'exon_prauc_targets': exon_prauc_targets_flat.tolist() if len(exon_prauc_targets_flat) > 0 else [],
            'exon_prauc_preds': exon_prauc_preds_flat.tolist() if len(exon_prauc_preds_flat) > 0 else [],
            'ss_prauc_targets': ss_prauc_targets_flat.tolist() if len(ss_prauc_targets_flat) > 0 else [],
            'ss_prauc_preds': ss_prauc_preds_flat.tolist() if len(ss_prauc_preds_flat) > 0 else [],
            # Per-label exon counts for DDP aggregation
            'per_label_counts': {label: per_label_counts[label] for label in per_label_counts},
        }
        return raw_counts

    # Otherwise, compute and return final metrics
    # Combine all metrics
    metrics = {
        'Exon_F1_seg': seg_f1,
        'Exon_Precision_seg': seg_precision,
        'Exon_Recall_seg': seg_recall,
        **exon_metrics,
        **ss_metrics
    }

    return metrics


def compute_iou(y_true, y_pred, threshold=0.5):
    """
    Computes the Intersection over Union (IoU) for each sample.

    Args:
        y_true (np.ndarray): Ground truth binary labels.
        y_pred (np.ndarray): Predicted probabilities.
        threshold (float): Threshold to binarize predictions.

    Returns:
        float: Average IoU over all samples.
    """
    y_pred_bin = (y_pred >= threshold).astype(int)
    intersection = np.logical_and(y_true, y_pred_bin).sum(axis=1)
    union = np.logical_or(y_true, y_pred_bin).sum(axis=1)
    iou = np.where(union == 0, 1.0, intersection / union)
    return np.mean(iou)

def chain_gt_segments(binary_gt, coords):
    """
    Turn a boolean GT array into a list of (start,end) segments
    by grouping contiguous True values.
    """
    segments = []
    curr = None
    for flag, x in zip(binary_gt, coords):
        if flag:
            if curr is None:
                curr = [x, x]
            else:
                curr[1] = x
        else:
            if curr is not None:
                segments.append(tuple(curr))
                curr = None
    if curr is not None:
        segments.append(tuple(curr))
    return segments

def chain_predicted_segments(binary_arr, coords, minimal_gap=1, min_length=1):
    """
    Turn a boolean array of length L into a list of (start, end) segments.
    - coords: array of length L giving the genomic coordinate of each base.
    - minimal_gap: if two segments are separated by < minimal_gap bases, they get merged.
    - min_length: discard any segment shorter than this (in coordinate space).
    """
    segments = []
    curr = None
    for b, x in zip(binary_arr, coords):
        if b:
            if curr is None:
                curr = [x, x]
            else:
                curr[1] = x
        else:
            if curr is not None:
                segments.append(tuple(curr))
                curr = None
    if curr is not None:
        segments.append(tuple(curr))
    # merge small gaps
    if not segments:
        return []
    chained = []
    s0, e0 = segments[0]
    for s, e in segments[1:]:
        if s - e0 < minimal_gap:
            e0 = e
        else:
            if e0 - s0 + 1 >= min_length:
                chained.append((s0, e0))
            s0, e0 = s, e
    if e0 - s0 + 1 >= min_length:
        chained.append((s0, e0))
    return chained

# def segment_confusion_matrix(gt_segs,
#                              pred_segs,
#                              mode='iou',
#                              iou_thresh=0.5,
#                              overlap_thresh=25):
#     def seg_iou(a, b):
#         inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
#         union = (a[1]-a[0]+1) + (b[1]-b[0]+1) - inter
#         return inter / union if union > 0 else 0

#     # compute all IoUs
#     iou_mat = np.zeros((len(gt_segs), len(pred_segs)), dtype=float)
#     for i, g in enumerate(gt_segs):
#         for j, p in enumerate(pred_segs):
#             iou_mat[i,j] = seg_iou(g, p)

#     # greedy matching: for each gt, find best pred
#     gt_matched = set()
#     pred_matched = set()
#     matches = []
#     for i, j in zip(*np.where(iou_mat >= iou_thresh)):
#         matches.append((i, j, iou_mat[i,j]))
#     # sort by IoU descending
#     matches.sort(key=lambda x: -x[2])
#     true_iou = []
#     for i, j, iou in matches:
#         if i not in gt_matched and j not in pred_matched:
#             gt_matched.add(i)
#             pred_matched.add(j)
#             true_iou.append(iou)

#     TP = len(true_iou)
#     FP = len(pred_segs) - TP
#     FN = len(gt_segs)   - TP
#     # avg_iou   = float(np.mean(true_iou)) if true_iou else 0

#     return {
#         "TP": TP, "FP": FP, "FN": FN,
#         # "IoU": avg_iou
#     }

def segment_confusion_matrix(gt_segs,
                             pred_segs,
                             mode='iou',
                             iou_thresh=0.5,
                             overlap_thresh=25):
    """
    Compute TP/FP/FN between ground-truth and predicted segments.

    Parameters
    ----------
    gt_segs : list of (start, end)
    pred_segs : list of (start, end)
    mode : 'iou' or 'overlap'
      - 'iou': count matches when IoU >= iou_thresh
      - 'overlap': count matches when overlap length >= overlap_thresh (bp)
    iou_thresh : float
      minimum IoU for a TP (used if mode='iou')
    overlap_thresh : int
      minimum base‐pair overlap for a TP (used if mode='overlap')

    Returns
    -------
    dict
      TP, FP, FN, precision, recall, f1, avg_score
      (where avg_score is mean IoU or mean overlap among matched pairs)
    """
    def seg_iou(a, b):
        inter = max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)
        union = (a[1]-a[0]+1) + (b[1]-b[0]+1) - inter
        return inter / union if union > 0 else 0

    def overlap_len(a, b):
        return max(0, min(a[1], b[1]) - max(a[0], b[0]) + 1)

    # build score matrix
    n_gt, n_pred = len(gt_segs), len(pred_segs)
    score_mat = np.zeros((n_gt, n_pred), dtype=float)
    for i, g in enumerate(gt_segs):
        for j, p in enumerate(pred_segs):
            score_mat[i, j] = (seg_iou(g, p) if mode == 'iou'
                               else overlap_len(g, p))

    # thresholding
    thresh = iou_thresh if mode == 'iou' else overlap_thresh
    # collect all candidate matches (gt_idx, pred_idx, score)
    candidates = [(i, j, score_mat[i,j])
                  for i, j in zip(*np.where(score_mat >= thresh))]
    # sort by descending score, so best overlaps/ious get matched first
    candidates.sort(key=lambda x: -x[2])

    gt_matched = set()
    pred_matched = set()
    matched_scores = []
    for i, j, score in candidates:
        # if i not in gt_matched and j not in pred_matched: # Strict mode, need to change FP as well, relax mode: comment this line
        gt_matched.add(i)
        pred_matched.add(j)
        matched_scores.append(score)

    TP = min(len(gt_matched), len(pred_matched)) # Relax Mode: count each GT and pred at most once
    FP = n_pred - len(pred_matched) # Relax Mode
    FN = n_gt   - len(gt_matched) # Relax Mode
    # FP = n_pred - TP # Strict Mode
    # FN = n_gt   - TP # Strict Mode

    return {
        "TP": TP,
        "FP": FP,
        "FN": FN,
        # "precision": precision,
        # "recall": recall,
        # "f1": f1,
        # "avg_score": avg_score
    }


def segment_performance_metrics(TP, FP, FN):
    precision = TP / (TP+FP) if TP+FP>0 else 0
    recall    = TP / (TP+FN) if TP+FN>0 else 0
    f1        = 2*precision*recall/(precision+recall) if precision+recall>0 else 0
    return f1, precision, recall


def compute_metrics_from_counts(raw_counts):
    """
    Compute final evaluation metrics from aggregated raw counts.
    This should be called after aggregating raw_counts across all DDP ranks.

    Args:
        raw_counts: Dictionary containing aggregated raw counts from all ranks

    Returns:
        metrics: Dictionary of computed evaluation metrics
    """
    # Extract exon bitwise confusion matrix components
    exon_tp = raw_counts['exon_tp']
    exon_fp = raw_counts['exon_fp']
    exon_tn = raw_counts['exon_tn']
    exon_fn = raw_counts['exon_fn']

    # Compute exon bitwise metrics
    exon_accuracy = (exon_tp + exon_tn) / (exon_tp + exon_tn + exon_fp + exon_fn) if (exon_tp + exon_tn + exon_fp + exon_fn) > 0 else 0
    exon_precision = exon_tp / (exon_tp + exon_fp) if (exon_tp + exon_fp) > 0 else 0
    exon_recall = exon_tp / (exon_tp + exon_fn) if (exon_tp + exon_fn) > 0 else 0
    exon_f1 = 2 * exon_precision * exon_recall / (exon_precision + exon_recall) if (exon_precision + exon_recall) > 0 else 0

    # Compute MCC from confusion matrix (use float64 to prevent overflow)
    exon_tp_f = np.float64(exon_tp)
    exon_fp_f = np.float64(exon_fp)
    exon_tn_f = np.float64(exon_tn)
    exon_fn_f = np.float64(exon_fn)

    mcc_numerator = (exon_tp_f * exon_tn_f) - (exon_fp_f * exon_fn_f)
    mcc_denominator = np.sqrt((exon_tp_f + exon_fp_f) * (exon_tp_f + exon_fn_f) * (exon_tn_f + exon_fp_f) * (exon_tn_f + exon_fn_f))
    exon_mcc = float(mcc_numerator / mcc_denominator) if mcc_denominator > 0 else 0.0

    # Compute PRAUC for exon if data is available
    exon_prauc_targets = np.array(raw_counts.get('exon_prauc_targets', []))
    exon_prauc_preds = np.array(raw_counts.get('exon_prauc_preds', []))
    try:
        exon_prauc = average_precision_score(exon_prauc_targets, exon_prauc_preds) if len(exon_prauc_targets) > 0 else 0
    except Exception:
        exon_prauc = 0

    # Extract and compute segment metrics
    seg_tp = raw_counts['seg_tp']
    seg_fp = raw_counts['seg_fp']
    seg_fn = raw_counts['seg_fn']
    seg_f1, seg_precision, seg_recall = segment_performance_metrics(seg_tp, seg_fp, seg_fn)

    # Extract splice site confusion matrix
    ss_confusion = np.array(raw_counts['ss_confusion']).reshape(3, 3)

    # Compute splice site metrics
    ss_accuracy = np.trace(ss_confusion) / np.sum(ss_confusion) if np.sum(ss_confusion) > 0 else 0

    # Per-class precision, recall, f1 for macro averaging
    ss_precisions = []
    ss_recalls = []
    ss_f1s = []
    for i in range(3):
        precision = ss_confusion[i, i] / np.sum(ss_confusion[:, i]) if np.sum(ss_confusion[:, i]) > 0 else 0
        recall = ss_confusion[i, i] / np.sum(ss_confusion[i, :]) if np.sum(ss_confusion[i, :]) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        ss_precisions.append(precision)
        ss_recalls.append(recall)
        ss_f1s.append(f1)

    ss_precision_macro = np.mean(ss_precisions)
    ss_recall_macro = np.mean(ss_recalls)
    ss_f1_macro = np.mean(ss_f1s)

    # Compute MCC for splice sites from confusion matrix
    try:
        ss_targets_for_mcc = []
        ss_preds_for_mcc = []
        for i in range(3):
            for j in range(3):
                count = int(ss_confusion[i, j])
                if count > 0:
                    ss_targets_for_mcc.extend([i] * count)
                    ss_preds_for_mcc.extend([j] * count)
        ss_mcc = matthews_corrcoef(ss_targets_for_mcc, ss_preds_for_mcc) if len(ss_targets_for_mcc) > 0 else 0
    except Exception:
        ss_mcc = 0

    # Compute PRAUC for splice sites if data is available
    ss_prauc_targets = np.array(raw_counts.get('ss_prauc_targets', []))
    ss_prauc_preds = np.array(raw_counts.get('ss_prauc_preds', [])).reshape(-1, 3) if len(raw_counts.get('ss_prauc_preds', [])) > 0 else np.array([]).reshape(0, 3)
    try:
        ss_prauc = average_precision_score(ss_prauc_targets, ss_prauc_preds, average='macro') if len(ss_prauc_targets) > 0 else 0
    except Exception:
        ss_prauc = 0

    # Per-label exon metrics from aggregated counts
    per_label_metrics = {}
    exon_label_names = {5: 'intCDS', 6: 'intNonCDS', 7: 'terminal'}
    plc = raw_counts.get('per_label_counts', {})
    for label, name in exon_label_names.items():
        # Keys may be int or str depending on serialization
        c = plc.get(label, plc.get(str(label), {'tp': 0, 'fp': 0, 'tn': 0, 'fn': 0}))
        tp, fp, fn = c['tp'], c['fp'], c['fn']
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        per_label_metrics[f'Exon_F1_bw_{name}'] = f1
        per_label_metrics[f'Exon_Precision_bw_{name}'] = prec
        per_label_metrics[f'Exon_Recall_bw_{name}'] = rec

    # Combine all metrics
    metrics = {
        'Exon_F1_seg': seg_f1,
        'Exon_Precision_seg': seg_precision,
        'Exon_Recall_seg': seg_recall,
        'Exon_Accuracy_bw': exon_accuracy,
        'Exon_F1_bw': exon_f1,
        'Exon_Precision_bw': exon_precision,
        'Exon_Recall_bw': exon_recall,
        'Exon_MCC_bw': exon_mcc,
        'Exon_PRAUC_bw': exon_prauc,
        **per_label_metrics,
        'SS_Accuracy_bw': ss_accuracy,
        'SS_F1_bw': ss_f1_macro,
        'SS_Precision_bw': ss_precision_macro,
        'SS_Recall_bw': ss_recall_macro,
        'SS_MCC_bw': ss_mcc,
        'SS_PRAUC_bw': ss_prauc,
    }

    return metrics


def print_selected_metrics(label, metrics):
    # Define metrics (only names, we'll reconstruct full keys)
    metric_names = ['MCC_bw', 'PRAUC_bw', 'F1_bw', 'Precision_bw', 'Recall_bw']
    metirc_names_seg = ['F1_seg', 'Precision_seg', 'Recall_seg',
                        # 'IoU_seg'
                        ]

    # Extract values or fill with 'N/A'
    exon_vals = []
    ss_vals = []

    for name in metric_names:
        exon_key = f"Exon_{name}"
        ss_key = f"SS_{name}"

        exon_val = f"{metrics[exon_key]:.4f}" if exon_key in metrics else "N/A"
        ss_val = f"{metrics[ss_key]:.4f}" if ss_key in metrics else "N/A"

        exon_vals.append(exon_val)
        ss_vals.append(ss_val)

    seg_vals = []

    for name in metirc_names_seg:
        seg_key = f'Exon_{name}'
        seg_val = f"{metrics[seg_key]:.4f}" if seg_key in metrics else "N/A"
        seg_vals.append(seg_val)

    # Print header and rows
    print(f"{label:<8} {'Type':<6} " + " ".join(f"{name:<12}" for name in metirc_names_seg))
    print(f"{'':<8} {'Exon':<6} " + " ".join(f"{val:<12}" for val in seg_vals))

    print(f"{'':<8} {'Type':<6} " + " ".join(f"{name:<12}" for name in metric_names))
    print(f"{'':<8} {'Exon':<6} " + " ".join(f"{val:<12}" for val in exon_vals))
    print(f"{'':<8} {'SS':<6} " + " ".join(f"{val:<12}" for val in ss_vals))

    # Per-label exon breakdown (F1, Precision, Recall)
    per_label_names = ['intCDS', 'intNonCDS', 'terminal']
    pl_header = ['F1_bw', 'Prec_bw', 'Rec_bw']
    has_per_label = any(f'Exon_F1_bw_{n}' in metrics for n in per_label_names)
    if has_per_label:
        print(f"{'':<8} {'Label':<12} " + " ".join(f"{h:<12}" for h in pl_header))
        for name in per_label_names:
            vals = []
            for h in ['F1_bw', 'Precision_bw', 'Recall_bw']:
                key = f'Exon_{h}_{name}'
                vals.append(f"{metrics[key]:.4f}" if key in metrics else "N/A")
            print(f"{'':<8} {name:<12} " + " ".join(f"{v:<12}" for v in vals))
