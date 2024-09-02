import torch
import torch.nn.utils.prune as prune


class ErdosRenyiPruningMethod(prune.BasePruningMethod):
    def __init__(self, p):
        """
        Initialize the pruning method.
        Args:
            p (float): The target sparsity, the probability of pruning a given connection.
        """
        self.p = p

    def compute_mask(self, t, default_mask):
        """
        Compute the mask for pruning.
        Args:
            t (Tensor): The tensor containing the weights of the layer.
            default_mask (Tensor): The default binary mask.

        Returns:
            mask (Tensor): The mask to be applied, which has the same size as `t`.
        """
        # Calculate the number of elements that should be pruned
        num_elements = t.numel()
        num_pruned = int(self.p * num_elements)

        # Get the absolute values of the weights
        weights = t.abs()

        # Flatten the weights and default mask
        weights_flat = weights.view(-1)
        default_mask_flat = default_mask.view(-1)

        # Sort weights and get the indices
        # _, indices = torch.topk(weights_flat, num_pruned, largest=False)
        indices = torch.randperm(weights_flat.numel())[:num_pruned]

        # Create the mask based on Erdos-Renyi probability
        mask_flat = torch.ones_like(weights_flat)
        mask_flat[indices] = 0

        # Reshape the mask back to the original shape
        mask = mask_flat.view_as(t)

        # Combine with the default mask
        mask = mask * default_mask

        return mask