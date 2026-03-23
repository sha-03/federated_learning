import json
import os
import flwr as fl
from typing import Callable, Dict, List, Optional, Tuple, Union
from flwr.server.client_proxy import ClientProxy
from flwr.common import (
    FitRes,
    Parameters,
    Scalar,
    EvaluateRes,
)
import time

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
            
    if not isinstance(logs, list): logs = []
    
    entry['timestamp'] = time.time()
    logs.append(entry)
    
    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

class CustomFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.round = 0
        

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]],
    ) -> Tuple[Optional[Parameters], Dict[str, Scalar]]:
        
        self.round = server_round
        
        aggregated_parameters, metrics_aggregated = super().aggregate_fit(server_round, results, failures)
        
        msg = f"Aggregation completed"
        print(f"[Server] {msg} for round {server_round}", flush=True)
        append_log({
            "event": msg,
            "round": server_round,
            "clients_participated": len(results),
            "type": "server"
        })
        
        return aggregated_parameters, metrics_aggregated

    def aggregate_evaluate(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, EvaluateRes]],
        failures: List[Union[Tuple[ClientProxy, EvaluateRes], BaseException]],
    ) -> Tuple[Optional[float], Dict[str, Scalar]]:
        
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)
        
        if metrics is None:
            metrics = {}
            
        if results:
            accuracies = [r.metrics.get("accuracy", 0.0) for _, r in results]
            if accuracies:
                metrics["accuracy"] = sum(accuracies) / len(accuracies)
        
        acc = metrics.get("accuracy", 0.0)
        
        msg = f"Round completed"
        print(f"[Server] {msg}. Server eval accuracy: {acc:.4f}", flush=True)
        append_log({
            "event": msg,
            "round": server_round,
            "accuracy": acc,
            "loss": loss,
            "type": "server"
        })
        
        return loss, metrics
