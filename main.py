import subprocess
import time
import os
import sys

def run_centralized():
    print("\n--- Starting Centralized Comparison ---\n")
    cent_script = os.path.join(os.path.dirname(__file__), "centralized.py")
    subprocess.run([sys.executable, cent_script])
    print("\n--- Centralized Comparison Completed ---\n")

def main():
    # 1. First run centralized baseline
    run_centralized()
    
    # 2. Start Flower Server
    print("Starting Server...")
    server_process = subprocess.Popen([sys.executable, "server/server.py"])
    time.sleep(3) # Wait for server to initialize
    
    # 3. Start Frontend/Backend (FastAPI)
    print("Starting API & Dashboard...")
    api_process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.api:app", "--host", "0.0.0.0", "--port", "8000"])
    
    # 4. Start 3 Clients
    print("Starting 3 Hospital Clients...")
    client_processes = []
    for i in range(3):
        p = subprocess.Popen([sys.executable, "client/client.py", "--client-id", str(i)])
        client_processes.append(p)
        time.sleep(1) # Stagger start times slightly
        
    print("\nAll processes started! The Federated Learning simulation is running.")
    print("Dashboard available at: http://localhost:8000")
    print("Monitoring processes...\n")
    
    try:
        # Wait for clients to finish (they run for 5 rounds then exit)
        for p in client_processes:
            p.wait()
            
        print("All clients have finished. Federated Learning completed.")
        
        # Stop remaining processes
        server_process.terminate()
        api_process.terminate()
        print("Shutdown complete.")
        
    except KeyboardInterrupt:
        print("\nManually terminating processes...")
        for p in client_processes:
            p.terminate()
        server_process.terminate()
        api_process.terminate()
        print("Shutdown complete.")

if __name__ == "__main__":
    main()
