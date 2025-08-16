import torch
from torch.utils.data import Dataset


class CustomDataset(Dataset):
    """Example custom dataset for pytorch"""
    def __init__(self, data: list[int], transform=None):
        self.data = data
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        if index >= len(data):
            return None
        val = self.data[index]
        if self.transform:
            val = self.transform(val)
        return val