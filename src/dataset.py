import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_dataloader(data_dir, test_dir, val_dir , batch_size=32):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    data_transforms={
        "train": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
        "val_test": transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ]),
    }
    
    image_database={
        "train": datasets.ImageFolder(data_dir,transform=data_transforms["train"]),
        "val": datasets.ImageFolder(val_dir,transform=data_transforms["val_test"]),
        "test": datasets.ImageFolder(test_dir,transform=data_transforms["val_test"])
    }
    loaders={
        "train": DataLoader(image_database["train"],batch_size=batch_size,shuffle=True),
        "val": DataLoader(image_database["val"], batch_size=batch_size,shuffle=False),
        "test": DataLoader(image_database["test"], batch_size=batch_size,shuffle=False)
    }
    
    return loaders, image_database
