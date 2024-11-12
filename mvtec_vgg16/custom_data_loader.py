from torch.utils.data import Dataset
from PIL import Image

import pandas as pd

import os


class CustomBinaryDataset(Dataset):
    def __init__(self, image_dir, labels_file, transform=None):
        self.image_dir = image_dir
        self.transform = transform

        # Load labels.csv and map images to labels
        labels_df = pd.read_csv(labels_file, header=None)
        self.image_paths = labels_df[1].tolist()  # Column 1 for image filenames
        self.labels = labels_df[2].tolist()  # Column 2 for class labels as integers

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_name = os.path.join(self.image_dir, self.image_paths[idx])
        label = self.labels[idx] - 1  # Adjust class labels to start from 0

        # Load image
        image = Image.open(img_name).convert('RGB')

        # Apply transformations if any
        if self.transform:
            image = self.transform(image)

        return image, label