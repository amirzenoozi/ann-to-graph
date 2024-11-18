import torch.nn as nn

def count_pruned_filters(model):
    pruned_filter_count = 0
    total_filter_count = 0

    # Iterate through the model layers
    for name, module in model.named_modules():
        if isinstance(module, nn.Conv2d):  # Check if the layer is a Conv2D layer
            # Count total filters in the convolutional layer
            total_filter_count += module.out_channels

            # Check if pruning has been applied by inspecting the weight mask
            if hasattr(module, 'weight_mask'):
                weight_mask = module.weight_mask
                # Count pruned filters (where all elements in a filter are 0)
                pruned_filters = (weight_mask.sum(dim=(1, 2, 3)) == 0).sum().item()
                pruned_filter_count += pruned_filters

    return pruned_filter_count, total_filter_count


# Example usage:
base_dir = "/data/users/adouzandehzenoozi/AnnToGraph"
folder = "Dataset-vis_a__Model-vgg16__Sparsity-80__Pruning-ErdosRenyi__2024-11-17_01-47-19"

pruned_filters_1, total_filters_1 = count_pruned_filters(f'{base_dir}/{folder}/model_epoch_50_compressed.pth')
print("============= Compressed Model =============")
print(f"Pruned Filters: {pruned_filters_1}, Total Filters: {total_filters_1}")


pruned_filters_2, total_filters_2 = count_pruned_filters(f'{base_dir}/{folder}/model_epoch_50.pth')
print("============= Regular Model =============")
print(f"Pruned Filters: {pruned_filters_1}, Total Filters: {total_filters_1}")