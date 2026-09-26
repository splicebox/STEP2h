import torch
import torch.nn.functional as F


def _reduce_loss(loss: torch.Tensor, reduction: str) -> torch.Tensor:
    """Apply standard reduction semantics to a per-element loss tensor."""
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported reduction mode: {reduction}")


def build_exon_loss(cfg: dict):
    """
    Build the loss function for exon segmentation.

    Supported cfg keys:
      type: "weighted_cross_entropy" (default) or "focal"
      reduction: "mean" (default), "sum", or "none"
      alpha: focal loss alpha for positives (default 0.25)
      alpha_negative: optional alpha for the negative class (default 1 - alpha)
      alpha_by_label: optional mapping of raw positive labels to custom alpha values
      gamma: focal loss gamma (default 2.0)
    """
    cfg = cfg or {}
    loss_type = cfg.get("type", "weighted_cross_entropy").lower()
    reduction = cfg.get("reduction", "mean")

    if loss_type == "weighted_cross_entropy":
        def loss_fn(logits, targets, weight=None, raw_targets=None):
            return F.binary_cross_entropy_with_logits(
                logits,
                targets,
                weight=weight,
                reduction=reduction,
            )

        return loss_fn

    if loss_type == "focal":
        default_alpha = float(cfg.get("alpha", 0.25))
        alpha_by_label = cfg.get("alpha_by_label") or {}
        alpha_negative = float(cfg.get("alpha_negative", 1.0 - default_alpha))
        gamma = float(cfg.get("gamma", 2.0))

        def loss_fn(logits, targets, weight=None, raw_targets=None):
            bce = F.binary_cross_entropy_with_logits(
                logits,
                targets,
                reduction="none",
            )

            probs = torch.sigmoid(logits)
            prob_t = torch.where(targets >= 0.5, probs, 1.0 - probs)

            if alpha_by_label:
                if raw_targets is None:
                    raise ValueError("raw_targets must be provided when alpha_by_label is set.")
                raw_targets_device = raw_targets.to(logits.device)
                alpha_pos = torch.full_like(targets, default_alpha, dtype=logits.dtype)
                for label_key, alpha_value in alpha_by_label.items():
                    label_val = float(label_key)
                    mask = raw_targets_device == label_val
                    if mask.any():
                        alpha_fill = torch.full_like(alpha_pos, float(alpha_value), dtype=logits.dtype)
                        alpha_pos = torch.where(mask, alpha_fill, alpha_pos)
            else:
                alpha_pos = torch.full_like(targets, default_alpha, dtype=logits.dtype)

            alpha_neg_tensor = torch.tensor(alpha_negative, dtype=logits.dtype, device=logits.device)
            alpha_t = torch.where(targets >= 0.5, alpha_pos, alpha_neg_tensor)
            focal_weight = alpha_t * torch.pow(1.0 - prob_t, gamma)

            loss = bce * focal_weight

            return _reduce_loss(loss, reduction)

        return loss_fn

    raise ValueError(f"Unsupported exon loss type: {loss_type}")


def build_splice_site_loss(cfg: dict):
    """
    Build the loss function for splice-site classification.

    Supported cfg keys:
      type: "weighted_cross_entropy" (default) or "focal"
      reduction: "mean" (default), "sum", or "none"
      loss_weights: optional dict mapping class labels (as strings) to weights for weighted CE
      label_smoothing: optional float passed to cross_entropy
      alpha: focal loss alpha (float or list matching number of classes, default None)
      gamma: focal loss gamma (default 2.0)
    """
    cfg = cfg or {}
    loss_type = cfg.get("type", "weighted_cross_entropy").lower()
    reduction = cfg.get("reduction", "mean")

    if loss_type == "weighted_cross_entropy":
        # Load loss_weights dict and convert to class_weights list
        loss_weights_dict = cfg.get("loss_weights")
        class_weights = None

        if loss_weights_dict is not None:
            # Determine number of classes from the dict keys
            max_class = max(int(k) for k in loss_weights_dict.keys())
            num_classes = max_class + 1
            class_weights = [loss_weights_dict.get(str(i), 1.0) for i in range(num_classes)]
            class_weights = torch.tensor(class_weights, dtype=torch.float32)

        label_smoothing = float(cfg.get("label_smoothing", 0.0))

        def loss_fn(logits, targets):
            weight = class_weights
            if weight is not None:
                weight = weight.to(logits.device)
            return F.cross_entropy(
                logits,
                targets,
                weight=weight,
                reduction=reduction,
                label_smoothing=label_smoothing,
            )

        return loss_fn

    if loss_type == "focal":
        gamma = float(cfg.get("gamma", 2.0))
        alpha = cfg.get("alpha")

        if alpha is not None:
            alpha = torch.tensor(alpha, dtype=torch.float32)
            if alpha.ndim > 1:
                raise ValueError("Focal loss alpha must be a scalar or 1D list/tuple.")

        def loss_fn(logits, targets):
            log_probs = F.log_softmax(logits, dim=-1)
            ce = F.nll_loss(log_probs, targets, reduction="none")
            probs = torch.exp(log_probs)
            index = torch.arange(targets.shape[0], device=targets.device)
            pt = probs[index, targets]
            modulating = torch.pow(1.0 - pt, gamma)
            loss = ce * modulating

            if alpha is not None:
                alpha_device = alpha.to(logits.device)
                if alpha_device.numel() == 1:
                    loss = loss * alpha_device
                else:
                    if alpha_device.numel() != logits.size(-1):
                        raise ValueError("Length of alpha must match number of classes.")
                    loss = loss * alpha_device[targets]

            return _reduce_loss(loss, reduction)

        return loss_fn

    raise ValueError(f"Unsupported splice site loss type: {loss_type}")


__all__ = [
    "build_exon_loss",
    "build_splice_site_loss",
]
