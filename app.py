import os
import json
import threading
from datetime import datetime

from flask import Flask, render_template, jsonify, request
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)

# In-memory state for simulation results and progress
simulation_state = {
    "running": False,
    "progress": [],
    "results": None,
    "error": None,
    "last_run": None,
}


def _run_simulation(n_sims, epochs):
    """Background worker that runs the full pipeline."""
    from src.simulation import run_pipeline

    def on_progress(msg):
        simulation_state["progress"].append(msg)

    try:
        results = run_pipeline(
            n_sims=n_sims,
            epochs=epochs,
            progress_callback=on_progress,
        )
        simulation_state["results"] = results
        simulation_state["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Also save to outputs/
        output_dir = os.path.join(os.path.dirname(__file__), "outputs")
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        with open(os.path.join(output_dir, f"results_{ts}.json"), "w") as f:
            json.dump(
                {"table": results["table"], "metrics": results["metrics"]},
                f,
                indent=2,
            )
    except Exception as e:
        simulation_state["error"] = str(e)
    finally:
        simulation_state["running"] = False


@app.route("/")
def index():
    return render_template(
        "index.html",
        results=simulation_state["results"],
        last_run=simulation_state["last_run"],
        running=simulation_state["running"],
    )


@app.route("/run", methods=["POST"])
def run_simulation():
    if simulation_state["running"]:
        return jsonify({"status": "already_running"}), 409

    data = request.get_json() or {}
    n_sims = int(data.get("n_sims", 1000))
    epochs = int(data.get("epochs", 50))

    # Set state before starting thread to avoid race with status polling
    simulation_state["running"] = True
    simulation_state["progress"] = []
    simulation_state["error"] = None

    thread = threading.Thread(target=_run_simulation, args=(n_sims, epochs), daemon=True)
    thread.start()

    return jsonify({"status": "started", "n_sims": n_sims, "epochs": epochs})


@app.route("/status")
def status():
    return jsonify({
        "running": simulation_state["running"],
        "progress": simulation_state["progress"],
        "error": simulation_state["error"],
        "has_results": simulation_state["results"] is not None,
        "last_run": simulation_state["last_run"],
    })


@app.route("/results")
def results():
    if simulation_state["results"] is None:
        return jsonify({"error": "No results yet"}), 404
    return jsonify(simulation_state["results"])


if __name__ == "__main__":
    app.run(debug=True, port=8080)
