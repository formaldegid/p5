"""Модуль моделей глубокого обучения.

Основная реализация — MLP на PyTorch; если torch недоступен,
прозрачно откатываемся на sklearn MLPClassifier / MLPRegressor
(совместимый интерфейс fit / predict / predict_proba).
"""

import numpy as np

try:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class _TorchMLP(nn.Module):
        def __init__(self, n_in, hidden=(128, 64), dropout=0.2):
            super().__init__()
            layers, prev = [], n_in
            for h in hidden:
                layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
                prev = h
            self.body = nn.Sequential(*layers)
            self.head = nn.Linear(prev, 1)

        def forward(self, x):
            return self.head(self.body(x))

    class TorchMLPWrapper:
        """Скрывает детали torch за sklearn-подобным интерфейсом."""

        def __init__(
            self,
            task,
            hidden=(128, 64),
            dropout=0.2,
            lr=1e-3,
            epochs=100,
            batch_size=64,
            random_state=42,
        ):
            self.task = task
            self.hidden, self.dropout, self.lr = hidden, dropout, lr
            self.epochs, self.batch_size = epochs, batch_size
            self.random_state = random_state
            self.classes_ = None
            self._net = None

        def fit(self, X, y):
            torch.manual_seed(self.random_state)
            X_t = torch.tensor(np.asarray(X, dtype=np.float32))
            if self.task == "classification":
                self.classes_ = np.unique(y)
                y_t = torch.tensor(np.asarray(y, dtype=np.int64))
                loss_fn = nn.CrossEntropyLoss()
            else:
                y_t = torch.tensor(np.asarray(y, dtype=np.float32)).view(-1, 1)
                loss_fn = nn.MSELoss()

            n_classes = len(self.classes_) if self.task == "classification" else 1
            self._net = _TorchMLP(X_t.shape[1], self.hidden, self.dropout)
            if self.task == "classification":
                self._net.head = nn.Linear(self._net.head.in_features, n_classes)
            opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)

            loader = DataLoader(
                TensorDataset(X_t, y_t),
                batch_size=min(self.batch_size, len(X_t)),
                shuffle=True,
            )
            self._net.train()
            for _ in range(self.epochs):
                for xb, yb in loader:
                    opt.zero_grad()
                    out = self._net(xb)
                    loss = loss_fn(
                        out.squeeze() if self.task == "regression" else out,
                        yb.squeeze() if self.task == "regression" else yb,
                    )
                    loss.backward()
                    opt.step()
            return self

        def predict(self, X):
            proba = self.predict_proba(X)
            if self.task == "classification":
                return self.classes_[proba.argmax(axis=1)]
            return proba.ravel()

        def predict_proba(self, X):
            self._net.eval()
            with torch.no_grad():
                X_t = torch.tensor(np.asarray(X, dtype=np.float32))
                out = self._net(X_t)
                if self.task == "regression":
                    return out.numpy()
                return torch.softmax(out, dim=1).numpy()


def _sklearn_mlp(task, **kw):
    from sklearn.neural_network import MLPClassifier, MLPRegressor

    hidden = kw.get("hidden", (128, 64))
    common = {"hidden_layer_sizes": tuple(hidden), "max_iter": 500, "random_state": 42}
    if task == "classification":
        return MLPClassifier(**common)
    return MLPRegressor(**common)


def make_mlp_classifier(**kw):
    if TORCH_AVAILABLE:
        return TorchMLPWrapper("classification", **kw)
    return _sklearn_mlp("classification", **kw)


def make_mlp_regressor(**kw):
    if TORCH_AVAILABLE:
        return TorchMLPWrapper("regression", **kw)
    return _sklearn_mlp("regression", **kw)
