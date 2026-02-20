from dataset import get_dataloader
import torch 
from model import get_model
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

def validate(model, dataloader, criterion, device, optimizer=None):
    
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

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct, total = 0, 0
    for images, labels in tqdm(dataloader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images )
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step() 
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
    optimizer = optim.Adam(model.parameters(), lr=1e-5)
    prime_acc=0.0
    num_epochs = 10
    for epoch in range(num_epochs):
        train_loss, train_acc = train_one_epoch(model, dataloaders["train"], criterion, optimizer, device)
        validate_loss, validate_acc = validate(model, dataloaders["test"], criterion, device)
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {train_loss:.4f}, Accuracy: {train_acc:.2f}%")
        print(f"Validation Loss: {validate_loss:.4f}, Validation Accuracy: {validate_acc:.2f}%")
    
        if validate_acc>prime_acc:
            prime_acc=validate_acc
            torch.save(model.state_dict(), "model.pth")
    
        print(f"Best Accuracy: {prime_acc:.2f}%")
    

    
if __name__ == "__main__":
    main()
    
