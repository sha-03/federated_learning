import argparse
import sys
import os

# Add parent path to sys.path to resolve imports when running from project root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import flwr as fl
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
import numpy as np
import time

from model.cnn import CNN
from privacy.dp import apply_differential_privacy

def get_data_loaders(client_id, num_clients=3):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    # Using torchvision to download to a shared temp dir across clients
    data_dir = os.path.join(os.path.dirname(__file__), "temp_data")
    train_dataset = datasets.MNIST(data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST(data_dir, train=False, download=True, transform=transform)
    
    # Split non-overlapping partitions
    partition_size = len(train_dataset) // num_clients
    
    # Fixed seed for same indices across clients
    np.random.seed(42)
    indices = np.random.permutation(len(train_dataset))
    
    start_idx = client_id * partition_size
    end_idx = start_idx + partition_size
    client_indices = indices[start_idx:end_idx]
    
    client_train = Subset(train_dataset, client_indices)
    
    # Ensure hospital directory exists as specified
    hospital_dir = os.path.join(os.path.dirname(__file__), "data", f"hospital_{client_id+1}")
    os.makedirs(hospital_dir, exist_ok=True)
    with open(os.path.join(hospital_dir, "metadata.txt"), "w") as f:
        f.write(f"Hospital {client_id+1} Data Partition. Samples: {len(client_train)}\n")
        f.write("Raw data MUST NEVER be sent to the server. Only model parameters can be transmitted.\n")
        
    train_loader = DataLoader(client_train, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    return train_loader, test_loader

def train(model, train_loader, epochs=1):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    
    model.train()
    for __ in range(epochs):
        for data, target in train_loader:
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

def test(model, test_loader):
    criterion = nn.CrossEntropyLoss()
    correct = 0
    total = 0
    loss = 0.0
    
    model.eval()
    with torch.no_grad():
        for data, target in test_loader:
            output = model(data)
            loss += criterion(output, target).item()
            _, predicted = torch.max(output.data, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
            
    accuracy = correct / total
    loss = loss / len(test_loader)
    return loss, accuracy

def get_parameters(model):
    return [val.cpu().numpy() for _, val in model.state_dict().items()]

def set_parameters(model, parameters):
    params_dict = zip(model.state_dict().keys(), parameters)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)

import json
LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "logs", "training_log.json")
def append_log(entry):
    if not os.path.exists(os.path.dirname(LOG_FILE)):
        os.makedirs(os.path.dirname(LOG_FILE))
    
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                logs = json.load(f)
        except:
            pass
    entry['timestamp'] = time.time()
    logs.append(entry)
    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

class HospitalClient(fl.client.NumPyClient):
    def __init__(self, client_id, model, train_loader, test_loader):
        self.client_id = client_id
        self.model = model
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.sigma = 0.01  # DP noise level

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        
        msg = f"Client training started"
        print(f"[Client {self.client_id}] {msg}", flush=True)
        append_log({"event": msg, "type": f"client_{self.client_id}"})
        
        train(self.model, self.train_loader, epochs=1)
        
        msg = f"Client training completed"
        print(f"[Client {self.client_id}] {msg}", flush=True)
        append_log({"event": msg, "type": f"client_{self.client_id}"})
        
        updated_weights = get_parameters(self.model)
        
        # APPLY DIFFERENTIAL PRIVACY
        noisy_weights = apply_differential_privacy(updated_weights, sigma=self.sigma)
        
        msg = f"Weights sent to server (with DP noise)"
        print(f"[Client {self.client_id}] {msg}", flush=True)
        append_log({"event": msg, "type": f"client_{self.client_id}"})
        
        return noisy_weights, len(self.train_loader.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)
        loss, accuracy = test(self.model, self.test_loader)
        return float(loss), len(self.test_loader.dataset), {"accuracy": float(accuracy)}

def main():
    parser = argparse.ArgumentParser("Hospital Client")
    parser.add_argument("--client-id", type=int, required=True, help="Client ID (0, 1, 2)")
    args = parser.parse_args()
    
    train_loader, test_loader = get_data_loaders(args.client_id, num_clients=3)
    model = CNN()
    client = HospitalClient(args.client_id, model, train_loader, test_loader)
    
    fl.client.start_client(
        server_address="127.0.0.1:8080",
        client=client.to_client()
    )

if __name__ == "__main__":
    main()
