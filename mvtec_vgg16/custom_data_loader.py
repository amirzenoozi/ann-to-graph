from torch.utils.data import Dataset
from PIL import Image

import os


class CustomBinaryDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # Labeling logic: "good" as 0, others as 1
        for subdir, _, files in os.walk(self.root_dir):
            label = 0 if 'good' in subdir else 1
            for file in files:
                if file.endswith(('.png', '.jpg', '.jpeg')):
                    self.samples.append((os.path.join(subdir, file), label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label