# Privacy-Preserving Federated Learning System for Healthcare

This project simulates a federated learning system where 3 distinct hospitals collaboratively train a Convolutional Neural Network (CNN) on the MNIST dataset without sharing raw patient data. Data privacy is strictly enforced through local execution and Gaussian noise injection (Differential Privacy) on the model weights before uploading.

## Features Enforced

- **Strict Data Privacy**: Raw data never leaves the `client/data/hospital_X/` directories. Only model parameters (updated weights) augmented with Gaussian Noise are communicated to the server.
- **Differential Privacy**: `privacy/dp.py` applies a configurable `N(0, sigma)` noise directly to the parameters.
- **Single Command Execution**: `main.py` automates the start up of the server, three clients, and the FastAPI API/Dashboard.
- **Comparisons Module**: A central baseline is computed automatically first to benchmark the federated counterpart.
- **Live Dashboard**: A fully responsive UI displays rounds, test accuracies vs baseline, and a real-time system log.

## Instructions to Run

### 1. Install Dependencies
Open a terminal in the `project/` directory and install the required packages:
```bash
pip install -r requirements.txt
```

### 2. Single Command Execution (Recommended)
This approach satisfies the Execution Requirements directly by launching the centralized baseline script, the flower server, the FastAPI backend, and all three clients sequentially.
```bash
python main.py
```

### 3. Launch the Dashboard
With the system running, simply navigate to your browser:
**URL**: `http://localhost:8000/dashboard/`

*(Alternatively: http://127.0.0.1:8000)*

---

## Manual Execution Setup

If you wish to manage the processes independently:

1. **Start the FastAPI Backend**:
   ```bash
   uvicorn backend.api:app --host 0.0.0.0 --port 8000
   ```
2. **Start the Flower Server**:
   ```bash
   python server/server.py
   ```
3. **Start the Clients** (In separate terminals):
   ```bash
   python client/client.py --client-id 0
   python client/client.py --client-id 1
   python client/client.py --client-id 2
   ```

---

## Sample Output Logs (`logs/training_log.json`)
The system captures the entire lifecycle correctly, tagging events by source. Here is a snippet of how it looks:

```json
[
  {
    "event": "Centralized Baseline",
    "accuracy": 0.9413,
    "type": "baseline",
    "timestamp": 1710000000.123
  },
  {
    "event": "Client training started",
    "type": "client_1",
    "timestamp": 1710000010.552
  },
  {
    "event": "Client training completed",
    "type": "client_1",
    "timestamp": 1710000025.041
  },
  {
    "event": "Weights sent to server (with DP noise)",
    "type": "client_1",
    "timestamp": 1710000025.102
  },
  {
    "event": "Aggregation completed",
    "round": 1,
    "clients_participated": 3,
    "type": "server",
    "timestamp": 1710000030.123
  },
  {
    "event": "Round completed",
    "round": 1,
    "accuracy": 0.8652,
    "loss": 0.450,
    "type": "server",
    "timestamp": 1710000032.556
  }
]
```
