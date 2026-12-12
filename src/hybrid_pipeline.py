import math
import os
from dataclasses import dataclass
from typing import Tuple, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error
from torch.utils.data import Dataset, DataLoader

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

np.random.seed(42)
torch.manual_seed(42)


def generate_realistic_dataset(days: int = 180) -> pd.DataFrame:
    """Generate a realistic synthetic dataset for Ningxia Hedong irrigation district."""
    # 通过可控仿真生成贴合宁夏河套灌区的多源时序数据，避免真实数据缺失
    dates = pd.date_range("2023-04-01", periods=days, freq="D")
    lat = 38.5  # degrees

    # Daily weather
    t_mean = 18 + 8 * np.sin(2 * np.pi * (np.arange(days) - 30) / 180) + np.random.normal(0, 1.2, days)
    t_amp = 5 + 1.5 * np.cos(2 * np.pi * (np.arange(days) - 50) / 180)
    t_max = t_mean + t_amp
    t_min = t_mean - t_amp

    rh = 45 + 15 * np.sin(2 * np.pi * (np.arange(days) - 10) / 90) + np.random.normal(0, 3, days)
    rh = np.clip(rh, 30, 90)
    wind = np.clip(np.random.normal(2.5, 0.6, days), 1.2, 4.5)  # m/s
    sunshine_hours = np.clip(9 + 2 * np.sin(2 * np.pi * (np.arange(days) - 15) / 60) + np.random.normal(0, 0.5, days), 6, 12)

    # Reference ET0 via simplified Hargreaves
    dr = 1 + 0.033 * np.cos(2 * np.pi * dates.dayofyear / 365)
    solar_decl = 0.409 * np.sin(2 * np.pi * dates.dayofyear / 365 - 1.39)
    ws = np.arccos(-np.tan(np.radians(lat)) * np.tan(solar_decl))
    ra = (24 * 60 / math.pi) * 0.0820 * dr * (ws * np.sin(np.radians(lat)) * np.sin(solar_decl) + np.cos(np.radians(lat)) * np.cos(solar_decl) * np.sin(ws))
    et0 = 0.0023 * (t_mean + 17.8) * np.sqrt(t_max - t_min) * ra

    # Rainfall with random events
    rainfall = np.maximum(0, np.random.gamma(2, 5, days) - 6)
    dry_spells = (np.random.rand(days) < 0.15).astype(int)
    rainfall = rainfall * (1 - dry_spells)
    rainfall += np.random.choice([0, 8, 15, 25], size=days, p=[0.7, 0.18, 0.1, 0.02])

    # Soil moisture dynamics
    theta_surface = np.zeros(days)
    theta_deep = np.zeros(days)
    fc_surface = 0.32
    fc_deep = 0.35
    theta_surface[0] = 0.28
    theta_deep[0] = 0.30

    gdd = np.zeros(days)
    base_temp = 10

    crop_stage_encoding = []
    stages = ["vegetative", "flowering", "fruiting", "maturity"]
    stage_lengths = [45, 45, 60, 30]
    stage_idx = np.concatenate([[i] * l for i, l in enumerate(stage_lengths)])
    stage_idx = np.pad(stage_idx, (0, max(0, days - len(stage_idx))), mode="edge")

    kc_base = 0.75
    beta = 0.12
    gamma = 0.0015
    t_plant = 0
    t_growth = 150

    irrigation_events = []
    w_actual = []
    p_actual = []
    pump_efficiency_decay = np.linspace(0, 0.15, days)  # degrade 15% over season
    rho = 1000
    g = 9.81
    H = 18
    area_m2 = 1.5 * 10000
    eta_rated = 0.78

    for t in range(days):
        gdd[t] = max(0, t_mean[t] - base_temp) + (gdd[t - 1] if t > 0 else 0)
        kc_dynamic = kc_base \
            + beta * np.sin((2 * np.pi * (t - t_plant)) / t_growth) \
            + gamma * gdd[t]

        swc_surface_change = 0.0
        if t > 0:
            evap_loss = et0[t] * 0.7 / 1000  # convert to m water equivalent
            swc_surface_change = -evap_loss + rainfall[t] / 1000
            theta_surface[t] = np.clip(theta_surface[t - 1] + swc_surface_change, 0.15, 0.40)
        else:
            theta_surface[t] = theta_surface[0]

        lambda_perc = 0.4
        deep_inflow = lambda_perc * max(0, theta_surface[t - 1] - fc_surface) if t > 0 else 0
        theta_deep[t] = np.clip(theta_deep[t - 1] + deep_inflow - 0.002, 0.18, 0.42) if t > 0 else theta_deep[0]

        delta_swc_surface = theta_surface[t] - (theta_surface[t - 1] if t > 0 else theta_surface[t])
        delta_swc_deep = theta_deep[t] - (theta_deep[t - 1] if t > 0 else theta_deep[t])

        delta_swc_mm = (delta_swc_surface + delta_swc_deep) * 1000 * 0.3  # assume 0.3 m root depth
        w_theoretical = kc_dynamic * et0[t] - rainfall[t] + delta_swc_mm
        w_theoretical = max(0, w_theoretical)

        irrigation_events.append(w_theoretical)
        random_variation = np.random.normal(0, 0.08)
        actual_irrig = w_theoretical * (1 + 0.15 * np.sin(2 * np.pi * t / 20)) * (1 + random_variation)
        w_actual.append(actual_irrig)

        eta_actual = eta_rated * max(0.5, 1 - pump_efficiency_decay[t] + np.random.normal(0, 0.02))
        hydraulic_energy = rho * g * H * (actual_irrig / 1000) * area_m2
        p_load = hydraulic_energy / (3.6e6 * eta_actual)
        p_actual.append(p_load)

        crop_stage_encoding.append(stages[stage_idx[t]])

    df = pd.DataFrame({
        "date": dates,
        "t_mean": t_mean,
        "t_max": t_max,
        "t_min": t_min,
        "rh": rh,
        "wind": wind,
        "sunshine": sunshine_hours,
        "et0": et0,
        "rainfall": rainfall,
        "theta_surface": theta_surface,
        "theta_deep": theta_deep,
        "gdd": gdd,
        "kc_stage": crop_stage_encoding,
        "w_theoretical": irrigation_events,
        "w_actual": w_actual,
        "pump_eff_decay": pump_efficiency_decay,
        "p_actual": p_actual
    })
    return df


def encode_stage(stage: str) -> Tuple[int, int, int, int]:
    mapping = {
        "vegetative": (1, 0, 0, 0),
        "flowering": (0, 1, 0, 0),
        "fruiting": (0, 0, 1, 0),
        "maturity": (0, 0, 0, 1),
    }
    return mapping[stage]


def compute_physical_model(df: pd.DataFrame) -> pd.DataFrame:
    # 物理模型：基于水量平衡和泵机特性推导理论灌溉量与功率
    rho = 1000  # kg/m^3
    g = 9.81
    H = 18  # m
    area = 1.5  # hectares -> convert to m^2 later
    eta_rated = 0.78
    mu = 0.35

    theta_surface_opt = 0.30
    theta_deep_opt = 0.33

    swc_surface_hist = df["theta_surface"].values.copy()
    swc_deep_hist = df["theta_deep"].values.copy()

    w_irr_optimal = []
    p_physical = []
    pehi_series = []
    eta_calibrated = []

    for idx, row in df.iterrows():
        theta_surface_pred = swc_surface_hist[idx]
        theta_deep_pred = swc_deep_hist[idx]

        root_depth_mm = 300

        def objective(w):
            water_balance = (w - row["et0"] - row["rainfall"]) / root_depth_mm
            theta_surface_future = np.clip(theta_surface_pred + water_balance, 0.15, 0.42)
            theta_deep_future = np.clip(theta_deep_pred + 0.4 * max(0, theta_surface_future - 0.32), 0.18, 0.42)
            reg = 0.1 * ((w - max(row["w_theoretical"], 1.0)) / max(row["w_theoretical"], 1.0)) ** 2
            return (theta_surface_opt - theta_surface_future) ** 2 + mu * (theta_deep_opt - theta_deep_future) ** 2 + reg

        candidate_offsets = np.linspace(-15, 15, 60)
        candidates = np.clip(row["w_theoretical"] + candidate_offsets, 0, 60)
        losses = [objective(w) for w in candidates]
        best_w = candidates[int(np.argmin(losses))]
        w_irr_optimal.append(best_w)

        actual_flow = row["w_actual"] / 1000 * area * 10000
        electrical_power = max(5.0, row["p_actual"] * (1 + np.random.normal(0, 0.03)))
        eta_actual = (rho * g * H * actual_flow) / (3.6e6 * electrical_power)
        pehi = eta_actual / eta_rated
        pehi_series.append(pehi)

        eta_current = eta_rated if pehi > 0.9 else max(0.5 * eta_rated, pehi * eta_rated)
        eta_calibrated.append(eta_current)

        p_ph = (rho * g * H * (best_w / 1000) * area * 10000) / (3.6e6 * eta_current)
        p_physical.append(p_ph)

    df = df.copy()
    df["w_irr_optimal"] = w_irr_optimal
    df["p_physical"] = p_physical
    df["pehi"] = pehi_series
    df["eta_calibrated"] = eta_calibrated
    return df


class PumpDataset(Dataset):
    def __init__(self, df: pd.DataFrame, seq_len: int = 7):
        super().__init__()
        # 将连续时序切片成长度为 seq_len 的样本，便于 LSTM 学习
        self.seq_len = seq_len
        features = []
        labels_corr = []
        labels_theta = []

        stage_enc = np.array([encode_stage(s) for s in df["kc_stage"]])
        df_numeric = df[[
            "t_mean", "t_max", "t_min", "rh", "wind", "sunshine",
        "et0", "rainfall", "theta_surface", "theta_deep",
        "gdd", "w_theoretical", "w_actual", "p_physical", "p_actual", "pump_eff_decay"
        ]].values

        inputs = np.concatenate([df_numeric, stage_enc], axis=1)

        correction = (df["p_actual"].values - df["p_physical"].values)
        theta_change = df["theta_surface"].diff().fillna(0).values

        for i in range(seq_len, len(df)):
            features.append(inputs[i - seq_len:i])
            labels_corr.append(correction[i])
            labels_theta.append(theta_change[i])

        self.x = torch.tensor(np.array(features), dtype=torch.float32)
        self.y_corr = torch.tensor(np.array(labels_corr), dtype=torch.float32).unsqueeze(-1)
        self.y_theta = torch.tensor(np.array(labels_theta), dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y_corr[idx], self.y_theta[idx]


class AttentionLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, dropout: float = 0.2):
        super().__init__()
        # 注意力-多任务结构：共享特征编码 + 纠正量/土壤变化双头输出
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, dropout=dropout)
        self.attention = nn.Linear(hidden_size, 1)
        self.shared = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.head_corr = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )
        self.head_theta = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = torch.softmax(self.attention(lstm_out).squeeze(-1), dim=1)
        context = torch.sum(lstm_out * attn_weights.unsqueeze(-1), dim=1)
        shared = self.shared(context)
        corr = self.head_corr(shared)
        theta = self.head_theta(shared)
        return corr, theta, attn_weights


def train_model(model, loader, val_loader, epochs=60, alpha1=0.75, alpha2=0.25):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.MSELoss()
    history = {"train_loss": [], "val_loss": []}
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for x, y_corr, y_theta in loader:
            optimizer.zero_grad()
            pred_corr, pred_theta, _ = model(x)
            loss = alpha1 * criterion(pred_corr, y_corr) + alpha2 * criterion(pred_theta, y_theta)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y_corr, y_theta in val_loader:
                pred_corr, pred_theta, _ = model(x)
                loss = alpha1 * criterion(pred_corr, y_corr) + alpha2 * criterion(pred_theta, y_theta)
                val_loss += loss.item() * x.size(0)

        train_loss /= len(loader.dataset)
        val_loss /= len(val_loader.dataset)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
    return history


def monte_carlo_dropout(model, loader, passes=50):
    model.train()  # enable dropout
    # MC Dropout：多次前向推理得到修正量分布，用于量化不确定性
    corr_preds = []
    with torch.no_grad():
        for _ in range(passes):
            pass_preds = []
            for x, _, _ in loader:
                pred_corr, _, _ = model(x)
                pass_preds.append(pred_corr.numpy())
            corr_preds.append(np.vstack(pass_preds).flatten())
    corr_preds = np.array(corr_preds)
    mean_corr = corr_preds.mean(axis=0)
    std_corr = corr_preds.std(axis=0)
    return mean_corr, std_corr


def main():
    # 主流程：数据生成 -> 物理模型 -> 深度学习 -> 可视化与指标
    df_raw = generate_realistic_dataset()
    df = compute_physical_model(df_raw)
    df.to_csv(os.path.join(OUTPUT_DIR, "synthetic_pump_dataset.csv"), index=False)

    seq_len = 7
    dataset = PumpDataset(df, seq_len=seq_len)
    n_samples = len(dataset)
    train_size = int(n_samples * 0.7)
    val_size = int(n_samples * 0.15)
    test_size = n_samples - train_size - val_size
    train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(dataset, [train_size, val_size, test_size], generator=torch.Generator().manual_seed(42))

    def make_loader(ds, shuffle=False):
        return DataLoader(ds, batch_size=32, shuffle=shuffle)

    train_loader = make_loader(train_dataset, shuffle=True)
    val_loader = make_loader(val_dataset)
    test_loader = make_loader(test_dataset)

    input_size = dataset.x.shape[-1]
    model = AttentionLSTM(input_size)
    history = train_model(model, train_loader, val_loader)

    model.eval()
    preds_corr = []
    preds_theta = []
    attn_collect = []
    y_corr_list = []
    y_theta_list = []
    with torch.no_grad():
        for x, y_corr, y_theta in test_loader:
            pred_corr, pred_theta, attn = model(x)
            preds_corr.append(pred_corr.numpy())
            preds_theta.append(pred_theta.numpy())
            attn_collect.append(attn.numpy())
            y_corr_list.append(y_corr.numpy())
            y_theta_list.append(y_theta.numpy())

    preds_corr = np.vstack(preds_corr).flatten()
    preds_theta = np.vstack(preds_theta).flatten()
    y_corr_true = np.vstack(y_corr_list).flatten()
    y_theta_true = np.vstack(y_theta_list).flatten()

    mae_corr = mean_absolute_error(y_corr_true, preds_corr)
    rmse_corr = math.sqrt(mean_squared_error(y_corr_true, preds_corr))

    mae_theta = mean_absolute_error(y_theta_true, preds_theta)
    rmse_theta = math.sqrt(mean_squared_error(y_theta_true, preds_theta))

    print(f"Correction MAE: {mae_corr:.3f}, RMSE: {rmse_corr:.3f}")
    print(f"Soil delta MAE: {mae_theta:.4f}, RMSE: {rmse_theta:.4f}")

    mean_corr, std_corr = monte_carlo_dropout(model, test_loader)

    test_indices = np.arange(len(df) - len(test_dataset), len(df))
    df_test = df.iloc[test_indices].copy()
    df_test["p_correction_pred"] = mean_corr
    df_test["p_correction_std"] = std_corr
    df_test["p_predict"] = df_test["p_physical"] + df_test["p_correction_pred"]
    df_test["p_actual"] = df_test["p_actual"]

    final_mae = mean_absolute_error(df_test["p_actual"], df_test["p_predict"])
    final_rmse = math.sqrt(mean_squared_error(df_test["p_actual"], df_test["p_predict"]))
    valid_mask = df_test["p_actual"].abs() > 1e-3
    final_mape = np.mean(np.abs((df_test.loc[valid_mask, "p_actual"] - df_test.loc[valid_mask, "p_predict"]) / df_test.loc[valid_mask, "p_actual"])) * 100

    metrics = {
        "correction_mae": mae_corr,
        "correction_rmse": rmse_corr,
        "theta_mae": mae_theta,
        "theta_rmse": rmse_theta,
        "final_mae": final_mae,
        "final_rmse": final_rmse,
        "final_mape": final_mape
    }
    pd.DataFrame([metrics]).to_csv(os.path.join(OUTPUT_DIR, "hybrid_metrics.csv"), index=False)

    plt.figure(figsize=(10, 4))
    plt.plot(history["train_loss"], label="Train")
    plt.plot(history["val_loss"], label="Val")
    plt.legend()
    plt.title("Training vs Validation Loss")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"))
    plt.close()

    plt.figure(figsize=(12, 5))
    plt.plot(df_test["date"], df_test["p_actual"], label="Actual", color="black")
    plt.plot(df_test["date"], df_test["p_physical"], label="Physical baseline", color="tab:blue")
    plt.plot(df_test["date"], df_test["p_predict"], label="Hybrid prediction", color="tab:orange")
    plt.fill_between(df_test["date"], df_test["p_predict"] - df_test["p_correction_std"],
                     df_test["p_predict"] + df_test["p_correction_std"], color="tab:orange", alpha=0.2,
                     label="MC Dropout σ")
    plt.ylabel("Pump load (kW)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "prediction_vs_actual.png"))
    plt.close()

    plt.figure(figsize=(12, 4))
    plt.plot(df["date"], df["pehi"], label="PEHI")
    plt.axhline(0.9, color="red", linestyle="--", label="Threshold")
    plt.ylabel("PEHI")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "pehi_monitor.png"))
    plt.close()

    df_test.to_csv(os.path.join(OUTPUT_DIR, "hybrid_predictions_detail.csv"), index=False)
    print("Pipeline completed. Metrics:", metrics)


if __name__ == "__main__":
    main()

