import torch

import torch.nn as nn
import torch.nn.utils.prune as tprune

from mlp.erdos_renyi_pruning import ErdosRenyiPruningMethod


def modify_weights_with_set(model, prune_percentage=0.2) -> nn.Module:
    """
    Modify the weights of the model by pruning a percentage of the smallest and largest weights.
    Args:
        model: The model whose weights will be modified.
        prune_percentage: float, the percentage of weights to prune from each layer.

    Returns:
        nn.Module: The modified model with pruned weights.
    """
    with torch.no_grad():
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                if hasattr(module, 'weight_mask') and hasattr(module, 'weight_orig'):
                    # Access weight_mask and weight_orig
                    weight_mask = module.weight_mask
                    weight_orig = module.weight_orig
                    weights = module.weight

                    # Get the device of the weight tensor
                    device = weights.device

                    not_pruned_indices = (weight_mask == 1).nonzero(as_tuple=True)
                    not_pruned_weights = weight_orig[not_pruned_indices]

                    num_to_prune = int(not_pruned_weights.numel() * prune_percentage)
                    positive_num = num_to_prune // 2
                    negative_num = num_to_prune - positive_num

                    # Default to "nothing found" so a num_to_prune == 0 epoch (small
                    # layer, small set_fraction, or already-high sparsity) is a no-op
                    # instead of leaving these unassigned.
                    smallest_pos_indices = torch.tensor([], dtype=torch.long, device=device)
                    largest_neg_indices = torch.tensor([], dtype=torch.long, device=device)

                    if num_to_prune > 0:
                        positive_mask = not_pruned_weights > 0
                        positive_weights = not_pruned_weights[positive_mask]
                        if positive_weights.numel() > 0:
                            positive_num = min(positive_num, positive_weights.numel())
                            pos_indices = positive_mask.nonzero(as_tuple=True)[0].to(device)
                            smallest_pos_indices = pos_indices[torch.topk(positive_weights, positive_num, largest=False).indices].to(device)
                        else:
                            positive_num = 0

                        negative_mask = not_pruned_weights < 0
                        negative_weights = not_pruned_weights[negative_mask]
                        if negative_weights.numel() > 0:
                            negative_num = min(negative_num, negative_weights.numel())
                            neg_indices = negative_mask.nonzero(as_tuple=True)[0].to(device)
                            largest_neg_indices = neg_indices[torch.topk(negative_weights, negative_num, largest=True).indices].to(device)
                        else:
                            negative_num = 0
                    else:
                        positive_num = 0
                        negative_num = 0

                    random_positive_weights = torch.randn(positive_num, device=device)
                    random_negative_weights = -torch.randn(negative_num, device=device)

                    prune_indices = torch.cat((smallest_pos_indices, largest_neg_indices))
                    random_weights = torch.cat((random_positive_weights, random_negative_weights))

                    if prune_indices.numel() > 0:
                        row_indices = not_pruned_indices[0][prune_indices]
                        col_indices = not_pruned_indices[1][prune_indices]

                        # Remove the smallest weights that we found
                        weight_mask.index_put_((row_indices, col_indices), torch.zeros_like(row_indices, dtype=weight_mask.dtype, device=device))

                    # Generate new connections, matching the number just pruned
                    num_pruned = prune_indices.numel()
                    if num_pruned > 0:
                        zero_mask_indices = (weight_mask == 0).nonzero(as_tuple=True)
                        pool_size = len(zero_mask_indices[0])
                        if pool_size >= num_pruned:
                            random_zero_indices = sample_without_replacement(pool_size, num_pruned, device)
                            selected_zero_mask_indices = (zero_mask_indices[0][random_zero_indices], zero_mask_indices[1][random_zero_indices])
                            weight_mask.index_put_(selected_zero_mask_indices, torch.ones(num_pruned, dtype=weight_mask.dtype, device=device))
    return model


def sample_without_replacement(pool_size, num_samples, device):
    """
    Draws num_samples distinct random indices from [0, pool_size) without
    materializing a full O(pool_size) permutation when the pool is much
    larger than what's needed (a plain randperm(pool_size)[:num_samples]
    still touches every element in the pool, which is wasteful for a large,
    mostly-inactive weight mask when only a small regrowth count is needed).
    """
    if pool_size <= num_samples * 4:
        # Pool isn't much bigger than what we need -- a full permutation is
        # already cheap here, and simplest.
        return torch.randperm(pool_size, device=device)[:num_samples]

    selected = torch.randint(0, pool_size, (num_samples,), device=device).unique()
    while selected.numel() < num_samples:
        extra = torch.randint(0, pool_size, (num_samples - selected.numel(),), device=device)
        selected = torch.cat((selected, extra)).unique()
    return selected[:num_samples]


def l1_pruning_technique(model, amount):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            tprune.l1_unstructured(module, name='weight', amount=amount)
    return model


def compute_erdos_renyi_densities(layer_shapes, target_sparsity):
    """
    Solves for the single global epsilon (Erdos-Renyi / SET-style sparsity
    distribution) shared across all given layers, such that the overall
    fraction of pruned connections equals target_sparsity, then returns each
    layer's resulting density (fraction of connections to keep).

    Each layer's density is proportional to (n_in + n_out) / (n_in * n_out),
    so wide layers (large n_in * n_out relative to n_in + n_out) end up
    sparser than thin layers, instead of every layer getting the same flat
    prune rate. A layer whose computed density would exceed 1 is pinned to
    fully dense and excluded from the epsilon solve, with its "unused"
    parameter budget redistributed onto the remaining layers -- mirroring
    the iterative approach in the original SET paper.

    Args:
        layer_shapes: list of (name, n_in, n_out) for every prunable layer.
        target_sparsity: float, overall fraction of connections to prune (0 to 1).

    Returns:
        dict: {name: density}, the fraction of connections to keep for that layer.
    """
    total_params = sum(n_in * n_out for _, n_in, n_out in layer_shapes)
    target_active_params = (1.0 - target_sparsity) * total_params

    dense_layers = set()
    epsilon = 0.0

    while True:
        sparse_layers = [(name, n_in, n_out) for name, n_in, n_out in layer_shapes if name not in dense_layers]
        dense_params = sum(n_in * n_out for name, n_in, n_out in layer_shapes if name in dense_layers)
        raw_sum = sum(n_in + n_out for _, n_in, n_out in sparse_layers)

        if raw_sum == 0:
            break

        epsilon = (target_active_params - dense_params) / raw_sum

        newly_dense = [
            name for name, n_in, n_out in sparse_layers
            if epsilon * (n_in + n_out) / (n_in * n_out) >= 1.0
        ]
        if not newly_dense:
            break
        dense_layers.update(newly_dense)

    densities = {}
    for name, n_in, n_out in layer_shapes:
        if name in dense_layers:
            densities[name] = 1.0
        else:
            densities[name] = max(0.0, min(1.0, epsilon * (n_in + n_out) / (n_in * n_out)))

    return densities


def erdos_renyi_initiate_model(model, amount):
    """
    Apply Erdos-Renyi sparsity to every Linear layer in the model. A single
    global epsilon is solved from `amount` (the overall target sparsity) so
    each layer's density is proportional to (n_in + n_out) / (n_in * n_out)
    -- wide layers get pruned harder, thin layers stay denser -- rather than
    every layer getting the same flat prune rate.
    Args:
        model (nn.Module): The module containing the layers to prune.
        amount (float): The overall target sparsity level (0 to 1).
    """
    name = 'weight'
    linear_layers = [(layer_name, module) for layer_name, module in model.named_modules() if isinstance(module, nn.Linear)]
    layer_shapes = [(layer_name, module.weight.shape[0], module.weight.shape[1]) for layer_name, module in linear_layers]

    densities = compute_erdos_renyi_densities(layer_shapes, amount)

    with torch.no_grad():
        for layer_name, module in linear_layers:
            prune_probability = 1.0 - densities[layer_name]
            ErdosRenyiPruningMethod.apply(module, name=name, prune_probability=prune_probability)
            # Make sure the `weight` attribute exists after pruning
            setattr(module, name, module._parameters[name + '_orig'] * module._buffers[name + '_mask'])
    return model


def random_pruning_technique(model, amount):
    # Apply Erdős–Rényi random graph initialization
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            tprune.random_unstructured(module, name='weight', amount=amount)
    return model


def remove_pruning(model):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            tprune.remove(module, 'weight')
    return model


def mlp_mask_remover(state_dict, print_log=True) -> dict:
    new_state_dict = {}
    total_zeros = 0
    total_nonzeros = 0
    dtype = None

    for key in state_dict:
        # If we encounter 'weight_orig', apply the mask
        if 'weight_orig' in key:
            mask_key = key.replace('weight_orig', 'weight_mask')
            if mask_key in state_dict:
                # Apply the mask to the original weights
                pruned_weight = state_dict[key] * state_dict[mask_key]
                new_key = key.replace('weight_orig', 'weight')
                new_state_dict[new_key] = pruned_weight
                dtype = pruned_weight.dtype

                # Accumulate zero and non-zero counts
                total_zeros += (pruned_weight == 0).sum().item()
                total_nonzeros += (pruned_weight != 0).sum().item()
        # Skip 'weight_mask' keys
        elif 'weight_mask' not in key and 'weight_orig' not in key:
            new_state_dict[key] = state_dict[key]

    # Count zeros and non-zeros in a specific layer
    if print_log:
        print("======= Layer Weights Summary =======")
        print(f"Total zeros: {total_zeros}")
        print(f"Total non-zeros: {total_nonzeros}")
        try:
            print(f"dtype:{dtype}")
        except UnboundLocalError as e:
            print("No dtype found in the state_dict, possibly no weights were pruned.")
    return new_state_dict


def convert_state_dict_dtype(state_dict, dtype=torch.float32) -> dict:
    """
    Convert the dtype of all tensors in the state_dict to the specified dtype.
    Args:
        state_dict: dict, the state dictionary containing model parameters.
        dtype: torch.dtype, the target dtype to convert the tensors to.
    Returns:
        dict: A new state dictionary with tensors converted to the specified dtype.
    """
    new_state_dict = {}
    for key, value in state_dict.items():
        if torch.is_tensor(value):
            new_state_dict[key] = value.to(dtype)
        else:
            new_state_dict[key] = value  # Leave non-tensor items unchanged
    return new_state_dict