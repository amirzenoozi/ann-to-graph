from torch.utils.data import Dataset
from PIL import Image

import os


class VisADataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []

        # Traverse the dataset directory and collect image paths and labels
        for object_class in os.listdir(self.root_dir):
            data_path = os.path.join(self.root_dir, object_class, "Data", "Images")
            anomaly_path = os.path.join(data_path, "Anomaly")
            normal_path = os.path.join(data_path, "Normal")

            # Label "Anomaly" as 1 and "Normal" as 0
            for img_name in os.listdir(anomaly_path):
                img_path = os.path.join(anomaly_path, img_name)
                self.samples.append((img_path, 1))  # Anomaly

            for img_name in os.listdir(normal_path):
                img_path = os.path.join(normal_path, img_name)
                self.samples.append((img_path, 0))  # Normal

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, label