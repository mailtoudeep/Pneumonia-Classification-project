from dataset import get_dataloader
import torch 
from model import get_model
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import cv2
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
def train_one_epoch(model, dataloader, criterion, device, optimizer=None):
    
    model.eval()
    running_loss = 0.0
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Testing"):
            images, labels = images.to(device), labels.to(device)
            
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return running_loss/total , 100. * correct / total
def main():
    default_train_dir="./data/raw/train"
    default_test_dir="./data/raw/test"
    default_val_dir="./data/raw/val"
    dataloaders, _ = get_dataloader(default_train_dir,default_test_dir,default_val_dir)
    model = get_model().to(device)
    model.load_state_dict(torch.load("src/model.pth", weights_only=True, map_location=device))
    
    criterion = nn.CrossEntropyLoss()
    for epoch in range(1):
        eval_loss, eval_acc = train_one_epoch(model, dataloaders["test"], criterion, device)
        print(f"Epoch {epoch+1}/{2}, Loss: {eval_loss:.4f}, Accuracy: {eval_acc:.2f}%")
    
    model.eval()
    
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for images, labels in tqdm(dataloaders["test"], desc="Evaluating"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
        
    print(classification_report(all_labels, all_preds, target_names=dataloaders["test"].dataset.classes))

 
    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=dataloaders["test"].dataset.classes)
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.show()
    
    
    
    
if __name__ == "__main__":
    main()
    
