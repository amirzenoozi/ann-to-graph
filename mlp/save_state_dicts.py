import os
import pathlib
import argparse
import torch
import mlp.pruning_methods as pmethods
from tqdm import tqdm


def parse_args():
    desc = "Clean and convert .pth model files"
    parser = argparse.ArgumentParser(description=desc)
    parser.add_argument('-M', '--model_path', type=pathlib.Path, default='./model_checkpoints', required=True, help="Directory containing .pth model files")
    parser.add_argument('-Y', '--dtype', type=str, default='float32', choices=['float32', 'float16', 'bfloat16', 'int8'], help='Set model weight dtype at test time (float32 or float16)')
    parser.add_argument('--sparse', action='store_true', help='Save weights in sparse COO format (nonzero-only) to reduce file size; densify with .to_dense() before load_state_dict')

    return parser.parse_args()


def process_models(model_dir, dtype=torch.float32, print_log=True, sparse=False):
    model_dir = pathlib.Path(model_dir)
    cleaned_dir = os.path.join(model_dir, "cleaned")

    # Create cleaned directory if it doesn't exist
    if not os.path.exists(cleaned_dir):
        os.mkdir(cleaned_dir)

    model_files = list(model_dir.glob("*.pth"))
    for model_file in tqdm(model_files, desc="Processing models"):
        state_dict = torch.load(model_file, map_location='cpu')
        cleaned_state = pmethods.mlp_mask_remover(state_dict, False)
        converted_state = pmethods.convert_state_dict_dtype(cleaned_state, dtype=dtype)

        if sparse:
            converted_state = {
                k: v.to_sparse() if v.ndim >= 2 else v
                for k, v in converted_state.items()
            }

        save_path = os.path.join(cleaned_dir, model_file.name)
        torch.save(converted_state, save_path)
        if print_log:
            print("======= Model Processing Summary =======")
            print(f"Processing: {model_file.name}")
            print(f"Saved cleaned model to: {save_path}\n")


def main():
    args = parse_args()
    dtype_mapping = {
        'float32': torch.float32,
        'float16': torch.float16,
        'bfloat16': torch.bfloat16,
        'int8': torch.int8,
    }

    dtype = dtype_mapping.get(args.dtype.lower())
    if dtype is None:
        raise ValueError("Unsupported dtype. Choose from: float32, float16, int8")

    process_models(args.model_path, dtype, False, args.sparse)


if __name__ == '__main__':
    main()