import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.utils.class_weight import compute_class_weight
from scipy.optimize import minimize_scalar
import io
import base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from src.data_loader import get_matches, get_current_season_matches
from src.features import get_res, teams_form_enhanced, add_team_strength, add_elo_ratings
from src.model import MatchDS, Net


FEAT_COLS = [
    "h_gf", "h_ga", "a_gf", "a_ga",
    "h_strength", "a_strength", "h_gd", "a_gd",
    "strength_diff", "gd_diff",
    "h_momentum", "a_momentum",
    "h_rest", "a_rest",
    "h2h_home_wr",
    "h_elo", "a_elo", "elo_diff",
    "h_win_streak", "a_win_streak",
    "h_clean_sheet_rate", "a_clean_sheet_rate",
    "season_progress",
    "h_home_ppg", "a_away_ppg", "venue_strength_diff",
]


def _fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def _clean_outputs(output_dir):
    """Delete all existing output files."""
    if os.path.exists(output_dir):
        for f in os.listdir(output_dir):
            filepath = os.path.join(output_dir, f)
            if os.path.isfile(filepath):
                os.remove(filepath)


def _vectorized_simulate(base_probs, home_idx, away_idx, current_points_arr, n_sims, n_teams):
    """Run all Monte Carlo simulations in vectorized numpy."""
    NOISE_STD = 0.15
    FORM_IMPACT = 0.04
    n_matches = len(home_idx)

    sim_points = np.tile(current_points_arr, (n_sims, 1)).astype(np.float64)
    team_form = np.zeros((n_sims, n_teams))

    arange = np.arange(n_sims)

    for m in range(n_matches):
        h_idx = home_idx[m]
        a_idx = away_idx[m]

        p_batch = np.tile(base_probs[m], (n_sims, 1))
        p_batch[:, 0] += team_form[:, h_idx] * FORM_IMPACT
        p_batch[:, 1] += team_form[:, a_idx] * FORM_IMPACT

        noise = np.random.normal(0, NOISE_STD, (n_sims, 3))
        p_batch = np.maximum(p_batch + noise, 0.05)
        p_batch = p_batch / p_batch.sum(axis=1, keepdims=True)

        cumulative = np.cumsum(p_batch, axis=1)
        u = np.random.rand(n_sims, 1)
        outcomes = (u >= cumulative).sum(axis=1)  # 0, 1, or 2

        home_win = outcomes == 0
        away_win = outcomes == 1
        draw = outcomes == 2

        sim_points[arange, h_idx] += home_win * 3
        sim_points[arange, a_idx] += away_win * 3
        sim_points[arange, h_idx] += draw * 1
        sim_points[arange, a_idx] += draw * 1

        team_form[home_win, h_idx] = np.minimum(team_form[home_win, h_idx] + 1, 3)
        team_form[home_win, a_idx] = np.maximum(team_form[home_win, a_idx] - 1, -3)
        team_form[away_win, a_idx] = np.minimum(team_form[away_win, a_idx] + 1, 3)
        team_form[away_win, h_idx] = np.maximum(team_form[away_win, h_idx] - 1, -3)
        team_form[draw, h_idx] *= 0.5
        team_form[draw, a_idx] *= 0.5

    avg_points = sim_points.mean(axis=0)
    title_winners = np.argmax(sim_points, axis=1)
    title_counts = np.bincount(title_winners, minlength=n_teams)

    return avg_points, title_counts


def run_pipeline(n_sims=1000, epochs=50, progress_callback=None):
    """Run the full prediction pipeline. Returns a dict with all results."""

    def update(msg):
        if progress_callback:
            progress_callback(msg)

    # --- 1. Load training data (available seasons) ---
    update("Loading training data...")
    data = []
    training_seasons = [2023, 2024]
    for season in training_seasons:
        try:
            matches = get_matches(season)
            count = 0
            for m in matches:
                if m["status"] == "FINISHED":
                    data.append({
                        "date": m["utcDate"],
                        "home": m["homeTeam"]["name"],
                        "away": m["awayTeam"]["name"],
                        "hg": m["score"]["fullTime"]["home"],
                        "ag": m["score"]["fullTime"]["away"],
                    })
                    count += 1
            update(f"Loaded {season}/{str(season+1)[-2:]} season ({count} matches)")
        except PermissionError:
            update(f"Skipping {season}/{str(season+1)[-2:]} season (not available on this API tier)")
        except Exception as e:
            update(f"Skipping {season}/{str(season+1)[-2:]} season (error: {str(e)[:80]})")

    if not data:
        raise RuntimeError("No training data could be loaded. Check your API token.")

    df = pd.DataFrame(data).sort_values("date").reset_index(drop=True)
    df["res"] = df.apply(get_res, axis=1)
    update(f"Total training matches: {len(df)}")

    # --- 2. Feature engineering ---
    update("Engineering features...")
    df = teams_form_enhanced(df)
    df = add_team_strength(df, df)
    df = add_elo_ratings(df, k=28)

    X = df[FEAT_COLS].values
    y = df["res"].values

    split_idx = int(len(X) * 0.8)
    Xtr, Xva = X[:split_idx], X[split_idx:]
    ytr, yva = y[:split_idx], y[split_idx:]

    sc = StandardScaler()
    Xtr = sc.fit_transform(Xtr)
    Xva = sc.transform(Xva)

    # --- 3. Train model with early stopping + LR scheduler ---
    update("Training neural network...")
    train_dl = DataLoader(MatchDS(Xtr, ytr), batch_size=32, shuffle=True)
    val_dl = DataLoader(MatchDS(Xva, yva), batch_size=256)

    model = Net(X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    class_weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=ytr)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float32))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=5, min_lr=1e-5)

    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    patience_counter = 0
    early_stop_patience = 15
    best_model_state = None

    for e in range(epochs):
        model.train()
        tot = 0
        for xb, yb in train_dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            tot += loss.item()

        train_losses.append(tot / len(train_dl))

        model.eval()
        val_tot = 0
        with torch.no_grad():
            for xb, yb in val_dl:
                val_tot += loss_fn(model(xb), yb).item()
        val_loss = val_tot / len(val_dl)
        val_losses.append(val_loss)

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if (e + 1) % 10 == 0:
            update(f"Epoch {e+1}/{epochs} | Train {train_losses[-1]:.4f} | Val {val_losses[-1]:.4f}")

        if patience_counter >= early_stop_patience:
            update(f"Early stopping at epoch {e+1}")
            break

    if best_model_state:
        model.load_state_dict(best_model_state)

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

    # --- 5. Gradient boosting model (with isotonic calibration) ---
    update("Training gradient boosting model...")
    gbm_base = HistGradientBoostingClassifier(
        max_iter=400,
        max_depth=4,
        learning_rate=0.05,
        l2_regularization=0.1,
        min_samples_leaf=10,
        random_state=42,
    )
    gbm = CalibratedClassifierCV(gbm_base, cv=5, method="isotonic")
    gbm.fit(Xtr, ytr)

    # --- 5b. Optimize blend weight on validation data ---
    update("Optimizing ensemble weights...")
    nn_probs_list, true_list = [], []
    with torch.no_grad():
        for xb, yb in val_dl:
            out = model(xb)
            nn_probs_list.extend(torch.softmax(out / optimal_temp, 1).numpy())
            true_list.extend(yb.numpy())

    nn_probs_val = np.vstack(nn_probs_list)
    nn_probs_val = nn_probs_val / nn_probs_val.sum(axis=1, keepdims=True)
    gbm_probs_val = gbm.predict_proba(Xva)

    def blend_loss(nn_weight):
        blended = nn_weight * nn_probs_val + (1 - nn_weight) * gbm_probs_val
        blended = blended / blended.sum(axis=1, keepdims=True)
        return log_loss(true_list, blended)

    blend_result = minimize_scalar(blend_loss, bounds=(0.1, 0.9), method="bounded")
    nn_weight = blend_result.x
    gbm_weight = 1.0 - nn_weight

    # --- 5c. Validation metrics (blended ensemble) ---
    update("Computing validation metrics...")
    probs_array = nn_weight * nn_probs_val + gbm_weight * gbm_probs_val
    probs_array = probs_array / probs_array.sum(axis=1, keepdims=True)
    preds_list = probs_array.argmax(axis=1).tolist()

    acc = accuracy_score(true_list, preds_list)
    logloss = log_loss(true_list, probs_array)
    baseline_acc = accuracy_score(true_list, [0] * len(true_list))
    class_report = classification_report(true_list, preds_list, target_names=["Home", "Away", "Draw"], output_dict=True)

    update(f"Blend weights: NN={nn_weight:.2f} / GBM={gbm_weight:.2f}")

    # --- 6. Load current season ---
    update("Loading current season data...")
    data_25 = []
    current_matches, data_source = get_current_season_matches(2025)
    update(f"Using {data_source} for current season")
    for m in current_matches:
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
    future = df25[df25.status.isin(["TIMED", "SCHEDULED"])].copy()

    update(f"Current season: {len(played)} played, {len(future)} remaining")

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
    n_played_total = len(df_base) + len(played_base)
    all_games = add_elo_ratings(all_games, k=28, n_update=n_played_total)

    future_feat = all_games.iloc[-len(future):][FEAT_COLS].values
    future_feat = sc.transform(future_feat)

    # --- 8. Generate probabilities (blended ensemble) ---
    model.eval()
    with torch.no_grad():
        fut_logits = model(torch.tensor(future_feat, dtype=torch.float32))
        nn_probs = torch.softmax(fut_logits / optimal_temp, 1).numpy()

    gbm_probs_fut = gbm.predict_proba(future_feat)
    probs = nn_weight * nn_probs + gbm_weight * gbm_probs_fut
    probs = probs / probs.sum(axis=1, keepdims=True)

    future = future.copy()
    future["p_home"] = probs[:, 0]
    future["p_away"] = probs[:, 1]
    future["p_draw"] = probs[:, 2]

    # --- 9. Vectorized Monte Carlo simulation ---
    teams = pd.unique(df25[["home", "away"]].values.ravel())
    team_list = list(teams)
    team_to_idx = {t: i for i, t in enumerate(team_list)}
    n_teams = len(team_list)

    current_points = {t: 0 for t in teams}
    for _, r in played.iterrows():
        if r.hg > r.ag:
            current_points[r.home] += 3
        elif r.hg < r.ag:
            current_points[r.away] += 3
        else:
            current_points[r.home] += 1
            current_points[r.away] += 1

    current_points_arr = np.array([current_points[t] for t in team_list])
    home_idx = np.array([team_to_idx[t] for t in future["home"].values])
    away_idx = np.array([team_to_idx[t] for t in future["away"].values])
    base_probs = np.column_stack([
        future["p_home"].values,
        future["p_away"].values,
        future["p_draw"].values,
    ])

    update(f"Running {n_sims} Monte Carlo simulations...")
    avg_points_arr, title_counts = _vectorized_simulate(
        base_probs, home_idx, away_idx, current_points_arr, n_sims, n_teams,
    )
    update(f"Simulations complete")

    avg_points = {team_list[i]: avg_points_arr[i] for i in range(n_teams)}
    title_wins = {team_list[i]: int(title_counts[i]) for i in range(n_teams)}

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
    colors = ["#38b764" if i == 0 else "#58a6ff" if i < 4 else "#8b949e"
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

    # --- 12. Compute human-friendly metrics ---
    val_size = len(true_list)
    correct_count = int(acc * val_size)
    improvement_pct = round((acc - baseline_acc) * 100, 1)
    # Reliability: improvement over a random model (log-loss = log(3) ≈ 1.099)
    random_logloss = np.log(3)
    reliability_score = round(max(0.0, min(100.0, (random_logloss - logloss) / random_logloss * 100)), 1)

    if optimal_temp < 0.8:
        confidence_label = "Very High"
    elif optimal_temp < 1.1:
        confidence_label = "Well Calibrated"
    elif optimal_temp < 1.5:
        confidence_label = "Moderate"
    else:
        confidence_label = "Conservative"

    # --- 13. Save outputs (clean old ones first) ---
    output_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")
    _clean_outputs(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(os.path.join(output_dir, f"results_{ts}.json"), "w") as f:
        json.dump(
            {"table": results_df.to_dict(orient="records"),
             "metrics": {"accuracy": round(acc, 3), "log_loss": round(logloss, 3)}},
            f, indent=2,
        )

    update("Done!")

    return {
        "table": results_df.to_dict(orient="records"),
        "metrics": {
            "accuracy": round(acc, 3),
            "log_loss": round(logloss, 3),
            "baseline_accuracy": round(baseline_acc, 3),
            "temperature": round(optimal_temp, 3),
            "n_simulations": n_sims,
            "epochs": len(train_losses),
            "accuracy_pct": round(acc * 100, 1),
            "baseline_pct": round(baseline_acc * 100, 1),
            "improvement_pct": improvement_pct,
            "correct_count": correct_count,
            "total_tested": val_size,
            "reliability_score": reliability_score,
            "confidence_label": confidence_label,
            "random_logloss": round(random_logloss, 3),
            "matches_played": len(played),
            "matches_remaining": len(future),
            "nn_weight": round(nn_weight, 2),
            "gbm_weight": round(gbm_weight, 2),
        },
        "classification_report": class_report,
        "charts": {
            "training": training_chart,
            "confusion_matrix": confusion_chart,
            "calibration": calibration_chart,
            "projected_points": points_chart,
        },
    }
