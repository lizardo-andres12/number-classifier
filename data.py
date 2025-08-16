import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_train_test_loaders():
    """Get train/test data loaders from MNIST"""
    # typical to cast datasets to tensors first and then normalize only.
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # training datasets should be shuffled
    train_dataset = datasets.MNIST(root='./dataset', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(root='./dataset', train=False, download=True, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=4)

    return train_loader, test_loader
