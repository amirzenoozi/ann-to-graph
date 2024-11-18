import torch
import timm
import os

# Function to count pruned filters in Conv2D layers
def count_pruned_filters(model):
    pruned_filter_count = 0
    total_filter_count = 0

    # Iterate through the model layers
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Conv2d):  # Check if the layer is a Conv2D layer
            # Count total filters in the convolutional layer
            total_filter_count += module.out_channels

            # Check if pruning has been applied by inspecting the weight mask
            if hasattr(module, 'weight_mask'):
                weight_mask = module.weight_mask
                # Count pruned filters (where all elements in a filter are 0)
                pruned_filters = (weight_mask.sum(dim=(1, 2, 3)) == 0).sum().item()
                pruned_filter_count += pruned_filters

    return pruned_filter_count, total_filter_count

# Function to load the model and count pruned filters
def load_and_count_pruned_filters(model_path, arch='vgg16', num_classes=1, device='cuda'):
    # Load the model architecture
    model = timm.create_model(arch, pretrained=False, num_classes=num_classes)
    model = model.to(device)

    # Load the model checkpoint
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"Model loaded successfully from {model_path}")
    else:
        print(f"Model checkpoint not found at {model_path}")
        return None, None

    # Count pruned filters
    pruned_filters, total_filters = count_pruned_filters(model)
    return pruned_filters, total_filters


if __name__ == "__main__":
    base_dir = "/data/users/adouzandehzenoozi/AnnToGraph"
    folder = "Dataset-vis_a__Model-vgg16__Sparsity-80__Pruning-ErdosRenyi__2024-11-17_01-47-19"
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # pruned_filters_1, total_filters_1 = load_and_count_pruned_filters(f'{base_dir}/{folder}/model_epoch_50_compressed.pth', arch='vgg16', num_classes=8, device=device)
    # print("============= Compressed Model =============")
    # print(f"Pruned Filters: {pruned_filters_1}, Total Filters: {total_filters_1}")


    pruned_filters_2, total_filters_2 = load_and_count_pruned_filters(f'{base_dir}/{folder}/model_epoch_50.pth', arch='vgg16', num_classes=8, device=device)
    print("============= Regular Model =============")
    print(f"Pruned Filters: {pruned_filters_2}, Total Filters: {total_filters_2}")