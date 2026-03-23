from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
import json
import os

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LOG_FILE = os.path.join(os.path.dirname(__file__), "..", "logs", "training_log.json")

@app.get("/status")
def get_status():
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                logs = json.load(f)
        except:
            pass
            
    current_round = 0
    for log in logs:
        if log.get("event") == "Round completed" and "round" in log:
            current_round = max(current_round, log["round"])
            
    return {"current_round": current_round, "active_clients": 3}

@app.get("/metrics")
def get_metrics():
    logs = []
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                logs = json.load(f)
        except:
            pass
            
    rounds = []
    baseline = None
    
    for log in logs:
        if log.get("event") == "Round completed":
            rounds.append({
                "round": log["round"],
                "accuracy": log.get("accuracy"),
                "loss": log.get("loss")
            })
        elif log.get("event") == "Centralized Baseline":
            baseline = log.get("accuracy")
            
    return {"rounds": rounds, "centralized_baseline": baseline}

@app.get("/logs")
def get_logs():
    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r") as f:
                return json.load(f)
        except:
            return []
    return []

frontend_dir = os.path.join(os.path.dirname(__file__), "..", "frontend", "dashboard")
app.mount("/dashboard", StaticFiles(directory=frontend_dir), name="dashboard")

@app.get("/")
def read_root():
    return FileResponse(os.path.join(frontend_dir, "index.html"))
