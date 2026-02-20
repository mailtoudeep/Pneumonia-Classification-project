import torch.nn as nn
import torchvision.models as models

def get_model(num_classes=2):
    model=models.resnet18(weights="DEFAULT")
    for param in model.parameters():
        param.requires_grad=False
    
    num_ftrs=model.fc.in_features
    model.fc=nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs,num_classes))

    return model
if __name__ == "__main__":
    model = get_model()

