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

                    if num_to_prune > 0:
                        positive_weights = not_pruned_weights[not_pruned_weights > 0]
                        if positive_weights.numel() > 0:
                            positive_num = min(positive_num, positive_weights.numel())
                            pos_indices = (not_pruned_weights > 0).nonzero(as_tuple=True)[0].to(device)
                            smallest_pos_indices = pos_indices[torch.topk(positive_weights, positive_num, largest=False).indices].to(device)
                        else:
                            smallest_pos_indices = torch.tensor([], dtype=torch.long, device=device)

                        negative_weights = not_pruned_weights[not_pruned_weights < 0]
                        if negative_weights.numel() > 0:
                            negative_num = min(negative_num, negative_weights.numel())
                            neg_indices = (not_pruned_weights < 0).nonzero(as_tuple=True)[0].to(device)
                            largest_neg_indices = neg_indices[torch.topk(negative_weights, negative_num, largest=True).indices].to(device)
                        else:
                            largest_neg_indices = torch.tensor([], dtype=torch.long, device=device)

                    random_positive_weights = torch.randn(positive_num, device=device)
                    random_negative_weights = -torch.randn(negative_num, device=device)

                    prune_indices = torch.cat((smallest_pos_indices, largest_neg_indices))
                    random_weights = torch.cat((random_positive_weights, random_negative_weights))

                    if prune_indices.numel() > 0:
                        row_indices = not_pruned_indices[0][prune_indices]
                        col_indices = not_pruned_indices[1][prune_indices]

                        # Remove the smallest weights that we found
                        weight_mask.index_put_((row_indices, col_indices), torch.zeros_like(row_indices, dtype=weight_mask.dtype, device=device))

                    # Generate new connections
                    zero_mask_indices = (weight_mask == 0).nonzero(as_tuple=True)
                    num_pruned = prune_indices.numel()
                    if len(zero_mask_indices[0]) >= num_to_prune:
                        random_zero_indices = torch.randperm(len(zero_mask_indices[0]))[:num_to_prune]
                        selected_zero_mask_indices = (zero_mask_indices[0][random_zero_indices], zero_mask_indices[1][random_zero_indices])
                        weight_mask.index_put_(selected_zero_mask_indices, torch.ones(num_to_prune, dtype=weight_mask.dtype, device=device))
    return model


def l1_pruning_technique(model, amount):
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            tprune.l1_unstructured(module, name='weight', amount=amount)
    return model


def erdos_renyi_initiate_model(model, amount):
    """
    Apply Erdos-Renyi based pruning to a tensor in a module.
    Args:
        model (nn.Module): The module containing the tensor to prune.
        amount (float): The target sparsity level, a probability of pruning a given connection.
    """
    name = 'weight'
    with torch.no_grad():
        for layer_name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                ErdosRenyiPruningMethod.apply(module, name=name, p=amount)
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