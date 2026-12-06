from pathlib import Path
import math
import numpy as np
import pandas as pd
import torch
from torch import nn
from PIL import Image
from torchvision import models, transforms
import yfinance as yf

class VegetableClassifier:
    # Ordre ImageFolder alphabétique confirmé dans le notebook.
    class_names = ["Potato", "Pumpkin", "Radish", "Tomato"]

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cpu")
        self.model = None
        self.is_loaded = False
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

    def load(self):
        if not self.checkpoint_path.exists():
            print(f"[WARN] Modèle légumes absent: {self.checkpoint_path}")
            return
        model = models.mobilenet_v3_large(weights=None)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, len(self.class_names))
        state = torch.load(self.checkpoint_path, map_location=self.device, weights_only=True)
        # Le notebook sauvegarde final_model.state_dict() directement.
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state)
        model.eval()
        self.model = model
        self.is_loaded = True

    def predict(self, image: Image.Image, filename=None):
        if not self.is_loaded:
            raise RuntimeError(
                "Modèle légumes non chargé. Ajoute models/vegetable_images_classificator.pth."
            )
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            confidence, index = torch.max(probabilities, dim=0)
        ranking = torch.argsort(probabilities, descending=True)
        return {
            "filename": filename,
            "predicted_class": self.class_names[index.item()],
            "confidence": round(float(confidence.item()), 6),
            "probabilities": {
                self.class_names[i]: round(float(probabilities[i].item()), 6)
                for i in range(len(self.class_names))
            },
            "ranking": [
                {"class": self.class_names[i], "probability": round(float(probabilities[i].item()), 6)}
                for i in ranking.tolist()
            ],
        }


class LSTMModel(nn.Module):
    """Architecture identique à celle définie dans le notebook CVX."""
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=1, output_dim=1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim, device=x.device)
        out, _ = self.lstm(x, (h0, c0))
        return self.fc(out[:, -1, :])


class CVXForecaster:
    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = Path(checkpoint_path)
        self.device = torch.device("cpu")
        self.model = None
        self.mu = None
        self.sigma = None
        self.seq_length = 5
        self.is_loaded = False

    def load(self):
        if not self.checkpoint_path.exists():
            print(f"[WARN] Modèle CVX absent: {self.checkpoint_path}")
            return
        # Le notebook sauvegarde model_state_dict, mu, sigma et seq_length.
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.seq_length = int(checkpoint.get("seq_length", 5))
        self.mu = float(checkpoint["mu"])
        self.sigma = float(checkpoint["sigma"])
        if not math.isfinite(self.sigma) or self.sigma == 0:
            raise ValueError("Le sigma sauvegardé dans le checkpoint CVX est invalide.")
        self.model = LSTMModel(input_dim=1, hidden_dim=32, num_layers=1, output_dim=1)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()
        self.is_loaded = True

    def forecast(self, horizon: int):
        if not self.is_loaded:
            raise RuntimeError(
                "Modèle CVX non chargé. Ajoute models/lstm_cvx_model.pth."
            )

        # Même source de prix que le notebook : Yahoo Finance, ticker CVX, prix ajustés.
        history = yf.download(
            "CVX", period="2y", interval="1d",
            auto_adjust=True, progress=False, threads=False
        )
        if history.empty:
            raise RuntimeError("Yahoo Finance n'a retourné aucune donnée pour CVX.")

        close = history["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna().astype(float)
        prices = close.to_numpy(dtype=np.float64)
        if len(prices) < self.seq_length + 1:
            raise RuntimeError("Historique CVX insuffisant pour construire la fenêtre LSTM.")

        log_returns = np.diff(np.log(prices))
        scaled_returns = (log_returns - self.mu) / self.sigma
        window = scaled_returns[-self.seq_length:].astype(np.float32).tolist()

        last_price = float(prices[-1])
        predictions = []
        future_scaled_returns = []

        with torch.inference_mode():
            for step in range(horizon):
                x = torch.tensor(window, dtype=torch.float32).view(1, self.seq_length, 1)
                predicted_scaled_return = float(self.model(x).item())
                predicted_log_return = predicted_scaled_return * self.sigma + self.mu
                last_price = last_price * float(np.exp(predicted_log_return))
                future_scaled_returns.append(predicted_scaled_return)
                predictions.append(last_price)
                window = window[1:] + [predicted_scaled_return]

        last_date = pd.Timestamp(close.index[-1]).tz_localize(None)
        # Jours ouvrés lundi-vendredi. Les jours fériés boursiers ne sont pas retirés.
        future_dates = pd.bdate_range(
            start=last_date + pd.offsets.BDay(1), periods=horizon
        )
        return {
            "ticker": "CVX",
            "model": "LSTM",
            "last_observed_date": last_date.strftime("%Y-%m-%d"),
            "last_observed_close_usd": round(float(prices[-1]), 4),
            "horizon_sessions": horizon,
            "forecast_type": "recursive_log_return",
            "currency": "USD",
            "predictions": [
                {"date": date.strftime("%Y-%m-%d"), "predicted_close": round(float(price), 4)}
                for date, price in zip(future_dates, predictions)
            ],
            "disclaimer": (
                "Prévision expérimentale, non garantie. Les dates sont des jours "
                "du lundi au vendredi et ne tiennent pas compte de tous les jours fériés "
                "de la bourse américaine. Une prévision récursive peut amplifier les erreurs."
            ),
        }
