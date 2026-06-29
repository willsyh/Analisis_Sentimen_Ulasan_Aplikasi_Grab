from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import LabelEncoder


class SentimentNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.BatchNorm1d(hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class PyTorchClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        input_dim: int = 100,
        hidden_dim: int = 128,
        dropout: float = 0.3,
        lr: float = 0.001,
        epochs: int = 50,
        batch_size: int = 64,
        patience: int = 10,
        device: str | None = None,
    ) -> None:
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _encode_labels(self, y: np.ndarray) -> tuple[np.ndarray, list[str]]:
        le = LabelEncoder()
        encoded = le.fit_transform(y)
        return encoded, list(le.classes_)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PyTorchClassifier":
        y_encoded, classes = self._encode_labels(y)
        self.classes_ = classes
        self.label_encoder_ = LabelEncoder()
        self.label_encoder_.fit(y)

        num_classes = len(classes)
        input_dim = X.shape[1]

        self.model_ = SentimentNet(input_dim, self.hidden_dim, num_classes, self.dropout).to(self.device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr, weight_decay=1e-5)
        criterion = nn.CrossEntropyLoss()

        X_tensor = torch.FloatTensor(X).to(self.device)
        y_tensor = torch.LongTensor(y_encoded).to(self.device)
        dataset = TensorDataset(X_tensor, y_tensor)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        self.model_.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                output = self.model_(batch_X)
                loss = criterion(output, batch_y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            if avg_loss < best_loss:
                best_loss = avg_loss
                patience_counter = 0
                best_state = {k: v.cpu().clone() for k, v in self.model_.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
            self.model_.to(self.device)

        self.model_.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            output = self.model_(X_tensor)
            predictions = torch.argmax(output, dim=1).cpu().numpy()
        return self.label_encoder_.inverse_transform(predictions)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        with torch.no_grad():
            output = self.model_(X_tensor)
            probabilities = torch.softmax(output, dim=1).cpu().numpy()
        return probabilities
