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
            # Generate a probability mask based on the Erdos-Renyi algorithm
            mask_flat = self.createWeightsMask(self.prune_percent, noRows, noCols)
        elif len(t.shape) == 4:  # Conv2D Layer (Convolutional)
            noRows = t.shape[0]  # Out_channels
            noCols = t.shape[1]  # In_channels
            kernel_height = t.shape[2]  # Kernel Height
            kernel_width = t.shape[3]  # Kernel Width
            # Generate a filter-level mask for Conv2D layers
            mask_flat = self.createConvWeightsMask(self.prune_percent, noRows, noCols, kernel_height, kernel_width)

            # Expand the mask to match the shape of the weights
            mask_flat = mask_flat.view(noRows, 1, 1, 1)
            mask_flat = mask_flat.expand_as(t)

        mask_flat = mask_flat.to(t.device)

        # Combine with the default mask
        mask = mask_flat.view_as(t) * default_mask.to(t.device)

        return mask

    def createConvWeightsMask(self, prune_percent, num_filters, in_channels, kernel_height, kernel_width):
        """
        Generate an Erdős-Rényi sparse weights mask based on percentage for Conv2D layers.
        Args:
            prune_percent (float): The percentage of filters to prune (0 to 1).
            num_filters (int): Number of filters (out_channels).
            in_channels (int): Number of input channels.
            kernel_height (int): Height of the convolution kernel.
            kernel_width (int): Width of the convolution kernel.

        Returns:
            Tensor: The mask with 0s and 1s based on the computed probability for filters.
        """
        # Calculate epsilon from the prune percentage
        epsilon = prune_percent * (num_filters * 1) / (num_filters + 1)

        # Calculate the probability for each connection to remain
        prob = (epsilon * (num_filters + 1)) / (num_filters * 1)

        # Generate a mask for filters
        mask_filters = torch.rand(num_filters)
        mask_filters[mask_filters < prob] = 0
        mask_filters[mask_filters >= prob] = 1

        return mask_filters.float()

    def createConvWeightsMask_old(self, prune_percent, num_filters):
        """
        Generate an Erdős-Rényi sparse weights mask based on percentage for Conv2D layers.
        Args:
            prune_percent (float): The percentage of filters to prune (0 to 1).
            num_filters (int): Number of filters (out_channels).

        Returns:
            Tensor: The mask with 0s and 1s based on the computed probability for filters.
        """
        # Calculate the number of filters to prune
        num_to_prune = int(prune_percent * num_filters)

        # Generate a mask for filters
        mask_filters = torch.ones(num_filters)

        # Randomly select which filters to prune
        if num_to_prune > 0:
            prune_indices = torch.randperm(num_filters)[:num_to_prune]
            mask_filters[prune_indices] = 0  # Set the pruned filters to 0

        return mask_filters.float()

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