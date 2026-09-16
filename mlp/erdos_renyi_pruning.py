import torch
import torch.nn.utils.prune as prune


class ErdosRenyiPruningMethod(prune.BasePruningMethod):
    """
    Randomly prunes each connection in a layer independently with a fixed
    probability. The probability is expected to already reflect the
    Erdos-Renyi sparsity distribution across the whole network -- see
    mlp.pruning_methods.compute_erdos_renyi_densities, which solves a single
    global epsilon across all of a model's Linear layers and derives each
    layer's own density from epsilon * (n_in + n_out) / (n_in * n_out)
    before this method is applied to that layer. This class itself is just
    the per-layer random mask given that probability.
    """

    def __init__(self, prune_probability):
        """
        Args:
            prune_probability (float): This layer's per-connection probability
                of being pruned (0 to 1), already adjusted for its shape
                relative to the rest of the network.
        """
        self.prune_probability = prune_probability

    def compute_mask(self, t, default_mask):
        """
        Args:
            t (Tensor): The tensor containing the weights of the layer.
            default_mask (Tensor): The default binary mask.

        Returns:
            mask (Tensor): The mask to be applied, which has the same size as `t`.
        """
        random_mask = (torch.rand(t.shape, device=t.device) >= self.prune_probability).to(default_mask.dtype)
        return random_mask * default_mask
