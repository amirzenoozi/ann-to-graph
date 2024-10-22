import torch
import torch.nn.utils.prune as prune


class ErdosRenyiPruningMethod(prune.BasePruningMethod):
    def __init__(self, p):
        """
        Initialize the pruning method using a percentage.
        Args:
            prune_percent (float): The percentage of connections to prune (0 to 100).
        """
        self.prune_percent = p

    def compute_mask(self, t, default_mask):
        """
        Compute the mask for pruning using a probability-based method.
        Args:
            t (Tensor): The tensor containing the weights of the layer.
            default_mask (Tensor): The default binary mask.

        Returns:
            mask (Tensor): The mask to be applied, which has the same size as `t`.
        """
        # Get the shape of the weight tensor
        if len(t.shape) == 2:  # Linear Layer (Fully connected)
            noRows, noCols = t.shape
        elif len(t.shape) == 4:  # Conv2D Layer (Convolutional)
            noRows = t.shape[0]  # Out_channels
            noCols = t.shape[1] * t.shape[2] * t.shape[3]  # In_channels * Kernel Height * Kernel Width

        # Generate a probability mask based on the Erdos-Renyi algorithm
        mask_flat = self.createWeightsMask(self.prune_percent, noRows, noCols)
        mask_flat = mask_flat.to(t.device)

        # Combine with the default mask
        mask = mask_flat.view_as(t) * default_mask.to(t.device)

        return mask

    def createWeightsMask(self, prune_percent, noRows, noCols):
        """
        Generate an Erdos-Renyi sparse weights mask based on percentage.
        Args:
            prune_percent (float): The percentage of connections to prune (0 to 1).
            noRows (int): Number of rows (input neurons).
            noCols (int): Number of columns (output neurons).

        Returns:
            Tensor: The mask with 0s and 1s based on the computed probability.
        """
        # Calculate epsilon from the prune percentage
        epsilon = prune_percent * (noRows * noCols) / (noRows + noCols)

        # Calculate the probability for each connection to remain
        prob = (epsilon * (noRows + noCols)) / (noRows * noCols)

        # Generate random values and apply the probability to generate the mask
        mask_weights = torch.rand(noRows, noCols)
        mask_weights[mask_weights < prob] = 0
        mask_weights[mask_weights >= prob] = 1

        # Return the mask as a tensor
        return mask_weights.float()