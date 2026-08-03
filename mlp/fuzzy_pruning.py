import torch
import torch.nn as nn
from collections import deque


class ActivityTracker:
    """
    Tracks per-node firing rates of each nn.Linear layer's inputs across
    training epochs, keeping a sliding history window.

    The input of layer k is the post-activation output of layer k-1 (or the
    raw features for the first layer), so a forward_pre_hook on each Linear
    captures exactly the activations that feed its incoming connections.
    """

    def __init__(self, model, history_len=5, min_rate=0.05, max_rate=0.2, activity_epsilon=1e-6):
        self.history_len = history_len
        self.min_rate = min_rate
        self.max_rate = max_rate
        self.activity_epsilon = activity_epsilon
        self._hooks = []
        self.epoch_counts = {}
        self.epoch_batches = {}
        self.history = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                self.epoch_counts[name] = torch.zeros(module.in_features, device=module.weight.device)
                self.epoch_batches[name] = 0
                self.history[name] = deque(maxlen=history_len)
                self._hooks.append(module.register_forward_pre_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(module, input):
            if not module.training:
                return
            x = input[0].detach()
            active = (x.abs() > self.activity_epsilon).float().mean(dim=0)
            self.epoch_counts[name] = self.epoch_counts[name].to(x.device) + active
            self.epoch_batches[name] += 1
        return hook

    def end_epoch(self):
        for name, count in self.epoch_counts.items():
            n = self.epoch_batches[name]
            rate = count / max(n, 1)
            self.history[name].append(rate)
            count.zero_()
            self.epoch_batches[name] = 0

    def is_warm(self):
        return all(len(self.history[name]) == self.history_len for name in self.history)

    def aggregate_rate(self, name):
        hist = list(self.history[name])
        if not hist:
            return None
        return torch.stack(hist).mean(dim=0)

    def inactivity_membership(self, name):
        rate = self.aggregate_rate(name)
        if rate is None:
            return None
        if self.min_rate >= self.max_rate:
            return (rate <= self.min_rate).float()
        return torch.clamp((self.max_rate - rate) / (self.max_rate - self.min_rate), 0.0, 1.0)


def small_weight_membership(weight_orig, mask, q_low=0.2, q_high=0.6):
    """
    Fuzzy set 'weight is small' over alive weights, anchored on per-layer
    quantiles of |w| so it auto-scales with each layer's weight distribution.
    Returns mu in [0,1]: 1 for |w| <= q_low quantile, 0 for |w| >= q_high.
    """
    alive_abs = (weight_orig * mask).abs()
    nonzero = alive_abs[alive_abs > 0]
    if nonzero.numel() == 0:
        return torch.zeros_like(alive_abs)
    low = torch.quantile(nonzero, q_low)
    high = torch.quantile(nonzero, q_high)
    if high <= low:
        return (alive_abs <= low).float()
    return torch.clamp((high - alive_abs) / (high - low), 0.0, 1.0)


def fuzzy_remove_score(weight_orig, mask, inactivity_mu, q_low=0.2, q_high=0.6):
    """
    IF weight is small AND source node is rarely active THEN remove.
    T-norm = min. inactivity_mu is per input (source) node; the connection's
    membership is taken from its column (source) node, matching the
    row/col convention of modify_weights_with_set.
    """
    w_mu = small_weight_membership(weight_orig, mask, q_low, q_high)
    return torch.minimum(w_mu, inactivity_mu.unsqueeze(0))


def modify_weights_with_fuzzy(model, tracker, set_fraction=0.2, q_low=0.2, q_high=0.6):
    """
    Fuzzy variant of modify_weights_with_set: each epoch, prune the alive
    connections with the highest fuzzy removal score (small weight AND rarely
    active source node), then revive the same number of random dead positions.
    Sparsity stays constant; only the topology evolves.
    """
    with torch.no_grad():
        for name, module in model.named_modules():
            if not (isinstance(module, nn.Linear) and hasattr(module, 'weight_mask') and hasattr(module, 'weight_orig')):
                continue
            inactivity_mu = tracker.inactivity_membership(name)
            if inactivity_mu is None:
                continue
            weight_mask = module.weight_mask
            weight_orig = module.weight_orig
            device = weight_mask.device

            score = fuzzy_remove_score(weight_orig, weight_mask, inactivity_mu.to(device), q_low, q_high)
            alive_idx = (weight_mask == 1).nonzero(as_tuple=True)
            num_to_prune = int(alive_idx[0].numel() * set_fraction)
            if num_to_prune <= 0:
                continue

            alive_scores = score[alive_idx]
            k = min(num_to_prune, alive_scores.numel())
            chosen = torch.topk(alive_scores, k).indices
            rows = alive_idx[0][chosen]
            cols = alive_idx[1][chosen]
            weight_mask.index_put_((rows, cols), torch.zeros(k, dtype=weight_mask.dtype, device=device))

            zero_idx = (weight_mask == 0).nonzero(as_tuple=True)
            num_revive = min(k, zero_idx[0].numel())
            if num_revive > 0:
                pick = torch.randperm(zero_idx[0].numel())[:num_revive]
                revive_rows = zero_idx[0][pick]
                revive_cols = zero_idx[1][pick]
                weight_mask.index_put_((revive_rows, revive_cols), torch.ones(num_revive, dtype=weight_mask.dtype, device=device))
    return model
