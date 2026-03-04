import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix
from sklearn.calibration import calibration_curve
from scipy.optimize import minimize_scalar
import io
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import get_matches
from src.features import get_res, teams_form_enhanced, add_team_strength
from src.model import MatchDS, Net


FEAT_COLS = ["h_gf", "h_ga", "a_gf", "a_ga", "h_strength", "a_strength", "h_gd", "a_gd"]


def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def run_pipeline(n_sims=1000, epochs=50, progress_callback=None):
    """Run the full prediction pipeline. Returns a dict with all results."""

    def update(msg):
        if progress_callback:
            progress_callback(msg)

    # --- 1. Load training data (2023/24 season) ---
    update("Loading 2023/24 training data...")
    data = []
    for m in get_matches(2023):
        if m["status"] == "FINISHED":
            data.append({
                "date": m["utcDate"],
                "home": m["homeTeam"]["name"],
                "away": m["awayTeam"]["name"],
                "hg": m["score"]["fullTime"]["home"],
                "ag": m["score"]["fullTime"]["away"],
            })

    df = pd.DataFrame(data).sort_values("date").reset_index(drop=True)
    df["res"] = df.apply(get_res, axis=1)

    # --- 2. Feature engineering ---
    update("Engineering features...")
    df = teams_form_enhanced(df)
    df = add_team_strength(df, df)

    X = df[FEAT_COLS].values
    y = df["res"].values

    split_idx = int(len(X) * 0.8)
    Xtr, Xva = X[:split_idx], X[split_idx:]
    ytr, yva = y[:split_idx], y[split_idx:]

    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xva = sc.transform(Xva)

    # --- 3. Train model ---
    update("Training neural network...")
    train_dl = DataLoader(MatchDS(Xtr, ytr), batch_size=32, shuffle=True)
    val_dl = DataLoader(MatchDS(Xva, yva), batch_size=256)

    model = Net(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    train_losses, val_losses = [], []
    for e in range(epochs):
        model.train()
        tot = 0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            tot += loss.item()

        train_losses.append(tot / len(train_dl))

        model.eval()
        val_tot = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                val_tot += loss_fn(model(xb), yb).item()
        val_losses.append(val_tot / len(val_dl))

        if (e + 1) % 10 == 0:
            update(f"Epoch {e+1}/{epochs} | Train {train_losses[-1]:.4f} | Val {val_losses[-1]:.4f}")

    # --- 4. Temperature scaling ---
    update("Calibrating probabilities...")
    model.eval()
    all_logits, all_labels = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            all_logits.append(model(xb))
            all_labels.append(yb)

    logits = torch.cat(all_logits)
    labels = torch.cat(all_labels)

    def temperature_loss(T):
        scaled = torch.softmax(logits / T, 1)
        return log_loss(labels.numpy(), scaled.numpy())

    result = minimize_scalar(temperature_loss, bounds=(0.5, 3.0), method="bounded")
    optimal_temp = result.x

    # --- 5. Validation metrics ---
    update("Computing validation metrics...")
    preds_list, true_list, probs_list = [], [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            out = model(xb)
            preds_list.extend(out.argmax(1).numpy())
            probs_list.extend(torch.softmax(out, 1).numpy())
            true_list.extend(yb.numpy())

    acc = accuracy_score(true_list, preds_list)
    probs_array = np.vstack(probs_list)
    probs_array = probs_array / probs_array.sum(axis=1, keepdims=True)
    logloss = log_loss(true_list, probs_array)
    baseline_acc = accuracy_score(true_list, [0] * len(true_list))
    class_report = classification_report(true_list, preds_list, target_names=["Home", "Away", "Draw"], output_dict=True)

    # --- 6. Load current season ---
    update("Loading current season data...")
    data_25 = []
    for m in get_matches(2025):
        data_25.append({
            "date": m["utcDate"],
            "home": m["homeTeam"]["name"],
            "away": m["awayTeam"]["name"],
            "hg": m["score"]["fullTime"]["home"],
            "ag": m["score"]["fullTime"]["away"],
            "status": m["status"],
        })

    df25 = pd.DataFrame(data_25).sort_values("date").reset_index(drop=True)
    played = df25[df25.status == "FINISHED"].copy()
    future = df25[df25.status == "TIMED"].copy()

    # --- 7. Feature prep for predictions ---
    update("Preparing prediction features...")
    base_cols = ["date", "home", "away", "hg", "ag"]
    df_base = df[base_cols].copy()
    played_base = played[base_cols].copy()

    future_temp = future[["date", "home", "away"]].copy()
    future_temp["hg"] = 0
    future_temp["ag"] = 0

    all_games = pd.concat([df_base, played_base, future_temp], ignore_index=True)
    all_games = teams_form_enhanced(all_games)

    all_historical = pd.concat([df[base_cols], played_base], ignore_index=True)
    all_games = add_team_strength(all_games, all_historical)

    future_feat = all_games.iloc[-len(future):][FEAT_COLS].values
    future_feat = sc.transform(future_feat)

    # --- 8. Generate probabilities ---
    model.eval()
    with torch.no_grad():
        fut_logits = model(torch.tensor(future_feat, dtype=torch.float32))
        probs = torch.softmax(fut_logits / optimal_temp, 1).numpy()

    future = future.copy()
    future["p_home"] = probs[:, 0]
    future["p_away"] = probs[:, 1]
    future["p_draw"] = probs[:, 2]

    # --- 9. Monte Carlo simulation ---
    teams = pd.unique(df25[["home", "away"]].values.ravel())
    current_points = {t: 0 for t in teams}

    for _, r in played.iterrows():
        if r.hg > r.ag:
            current_points[r.home] += 3
        elif r.hg < r.ag:
            current_points[r.away] += 3
        else:
            current_points[r.home] += 1
            current_points[r.away] += 1

    def simulate():
        pts = current_points.copy()
        team_form = {t: 0 for t in teams}
        NOISE_STD = 0.20
        FORM_IMPACT = 0.05

        for _, r in future.iterrows():
            p = np.array([r.p_home, r.p_away, r.p_draw])
            p = p / p.sum()

            noise = np.random.normal(0, NOISE_STD, 3)
            p[0] += team_form[r.home] * FORM_IMPACT
            p[1] += team_form[r.away] * FORM_IMPACT
            p = np.maximum(p + noise, 0.05)
            p = p / p.sum()

            res = np.random.choice([0, 1, 2], p=p)

            if res == 0:
                pts[r.home] += 3
                team_form[r.home] = min(team_form[r.home] + 1, 3)
                team_form[r.away] = max(team_form[r.away] - 1, -3)
            elif res == 1:
                pts[r.away] += 3
                team_form[r.away] = min(team_form[r.away] + 1, 3)
                team_form[r.home] = max(team_form[r.home] - 1, -3)
            else:
                pts[r.home] += 1
                pts[r.away] += 1
                team_form[r.home] *= 0.5
                team_form[r.away] *= 0.5

        return pts

    cumulative_points = {t: 0 for t in teams}
    title_wins = {t: 0 for t in teams}

    update(f"Running {n_sims} Monte Carlo simulations...")
    for i in range(n_sims):
        sim_points = simulate()
        winner = max(sim_points, key=sim_points.get)
        title_wins[winner] += 1
        for team in teams:
            cumulative_points[team] += sim_points[team]
        if (i + 1) % 200 == 0:
            update(f"Simulations: {i+1}/{n_sims}")

    avg_points = {t: cumulative_points[t] / n_sims for t in teams}

    # --- 10. Build final table ---
    update("Building results table...")
    team_stats = {}
    for team in teams:
        team_stats[team] = {"played": 0, "wins": 0, "draws": 0, "losses": 0, "gf": 0, "ga": 0}

    for _, r in played.iterrows():
        team_stats[r.home]["played"] += 1
        team_stats[r.home]["gf"] += r.hg
        team_stats[r.home]["ga"] += r.ag
        team_stats[r.away]["played"] += 1
        team_stats[r.away]["gf"] += r.ag
        team_stats[r.away]["ga"] += r.hg

        if r.hg > r.ag:
            team_stats[r.home]["wins"] += 1
            team_stats[r.away]["losses"] += 1
        elif r.hg < r.ag:
            team_stats[r.away]["wins"] += 1
            team_stats[r.home]["losses"] += 1
        else:
            team_stats[r.home]["draws"] += 1
            team_stats[r.away]["draws"] += 1

    results_df = pd.DataFrame({
        "Team": teams,
        "P": [team_stats[t]["played"] for t in teams],
        "W": [team_stats[t]["wins"] for t in teams],
        "D": [team_stats[t]["draws"] for t in teams],
        "L": [team_stats[t]["losses"] for t in teams],
        "GF": [team_stats[t]["gf"] for t in teams],
        "GA": [team_stats[t]["ga"] for t in teams],
        "GD": [team_stats[t]["gf"] - team_stats[t]["ga"] for t in teams],
        "Pts": [current_points[t] for t in teams],
        "Proj": [round(avg_points[t], 1) for t in teams],
        "Title%": [round(title_wins[t] / n_sims * 100, 1) for t in teams],
    }).sort_values("Proj", ascending=False).reset_index(drop=True)

    results_df.index = results_df.index + 1

    # --- 11. Generate charts ---
    update("Generating charts...")

    # Training curve
    fig1, ax1 = plt.subplots(figsize=(8, 4))
    ep = range(1, len(train_losses) + 1)
    ax1.plot(ep, train_losses, "b-", label="Training Loss", linewidth=2)
    ax1.plot(ep, val_losses, "r-", label="Validation Loss", linewidth=2)
    ax1.set_title("Training Progress")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    training_chart = _fig_to_base64(fig1)

    # Confusion matrix
    cm = confusion_matrix(true_list, preds_list)
    fig2, ax2 = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Home", "Away", "Draw"],
                yticklabels=["Home", "Away", "Draw"], ax=ax2)
    ax2.set_title("Confusion Matrix")
    ax2.set_ylabel("Actual")
    ax2.set_xlabel("Predicted")
    fig2.tight_layout()
    confusion_chart = _fig_to_base64(fig2)

    # Calibration
    fig3, ax3 = plt.subplots(figsize=(8, 5))
    for i, outcome in enumerate(["Home", "Away", "Draw"]):
        y_bin = (np.array(true_list) == i).astype(int)
        frac, mean_pred = calibration_curve(y_bin, probs_array[:, i], n_bins=5, strategy="quantile")
        ax3.plot(mean_pred, frac, "o-", label=outcome)
    ax3.plot([0, 1], [0, 1], "k--", label="Perfect")
    ax3.set_xlabel("Predicted Probability")
    ax3.set_ylabel("Actual Frequency")
    ax3.set_title("Calibration Curves")
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    calibration_chart = _fig_to_base64(fig3)

    # Projected points bar chart
    top_results = results_df.head(20)
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    colors = ["#FFD700" if i == 0 else "#C0C0C0" if i == 1 else "#CD7F32" if i == 2 else "#3498db"
              for i in range(len(top_results))]
    bars = ax4.barh(range(len(top_results)), top_results["Proj"].values, color=colors)
    ax4.set_yticks(range(len(top_results)))
    ax4.set_yticklabels(top_results["Team"].values)
    ax4.invert_yaxis()
    ax4.set_xlabel("Projected Points")
    ax4.set_title("Projected Final Points")
    for bar, val in zip(bars, top_results["Proj"].values):
        ax4.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2, f"{val:.1f}",
                 va="center", fontsize=9)
    fig4.tight_layout()
    points_chart = _fig_to_base64(fig4)

    update("Done!")

    return {
        "table": results_df.to_dict(orient="records"),
        "metrics": {
            "accuracy": round(acc, 3),
            "log_loss": round(logloss, 3),
            "baseline_accuracy": round(baseline_acc, 3),
            "temperature": round(optimal_temp, 3),
            "n_simulations": n_sims,
            "epochs": epochs,
            "matches_played": len(played),
            "matches_remaining": len(future),
        },
        "classification_report": class_report,
        "charts": {
            "training": training_chart,
            "confusion_matrix": confusion_chart,
            "calibration": calibration_chart,
            "projected_points": points_chart,
        },
    }
