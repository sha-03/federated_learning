import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import json
import os
import sys

sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from model.cnn import CNN

LOG_FILE = os.path.join(os.path.dirname(__file__), "logs", "training_log.json")

def main():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    temp_data_dir = os.path.join(os.path.dirname(__file__), "client", "temp_data")
    train_dataset = datasets.MNIST(temp_data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(temp_data_dir, train=False, download=True, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    model = CNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    print("Training centralized model on combined data for 1 epoch as baseline...")
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
    print("Evaluating centralized model...")
    correct = 0
    total = 0
    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
    accuracy = correct / total
    print(f"Centralized Accuracy Baseline: {accuracy:.4f}")
    
    if not os.path.exists(os.path.dirname(LOG_FILE)):
        os.makedirs(os.path.dirname(LOG_FILE))
    
    logs = []
    
    if os.path.exists(LOG_FILE):
        os.remove(LOG_FILE) # Clear out for a fresh pipeline run
        
    logs.append({
        "event": "Centralized Baseline",
        "accuracy": accuracy,
        "type": "baseline"
    })
    
    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

if __name__ == "__main__":
    main()
