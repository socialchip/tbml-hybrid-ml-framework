"""
autoencoder_model.py — Autoencoder Anomaly Detector
====================================================
Trains on normal (non-TBML) transactions and flags transactions
whose reconstruction error exceeds the 95th-percentile threshold.

Architecture: Symmetric encoder-decoder with batch normalization.
  Encoder: 85 → 64 → 32 → 16
  Decoder: 16 → 32 → 64 → 85

Paper: "A Hybrid ML Framework for Detecting TBML in Cross-Border Finance"
Reference: Hawkins et al. (2002); Jensen & Iosifidis (2023)
"""

import os
import numpy as np
import logging
import joblib
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model, regularizers
    TF_AVAILABLE = True
except ImportError:
    TF_AVAILABLE = False
    logger.warning("TensorFlow not installed. AutoEncoder will use sklearn fallback.")


class AutoencoderAnomalyDetector:
    """
    Autoencoder-based Anomaly Detector for TBML detection.

    Trains exclusively on normal transactions to learn the latent
    representation of legitimate trade patterns. Anomalous transactions
    (TBML) produce elevated Mean Squared Reconstruction Error (MSRE).

    Detection threshold: 95th percentile of training reconstruction errors.

    Attributes:
        model:           Compiled Keras autoencoder model.
        threshold:       95th-percentile MSRE anomaly threshold.
        input_dim:       Input feature dimension (default: 85).
        is_fitted:       Whether the model has been trained.
        train_losses:    Training loss history.
        val_losses:      Validation loss history.
    """

    def __init__(self, config: dict):
        ae_cfg = config["anomaly_detection"]["autoencoder"]
        self.encoder_layers = ae_cfg.get("encoder_layers", [85, 64, 32, 16])
        self.decoder_layers = ae_cfg.get("decoder_layers", [16, 32, 64, 85])
        self.activation       = ae_cfg.get("activation", "relu")
        self.use_batch_norm   = ae_cfg.get("batch_normalization", True)
        self.lr               = ae_cfg.get("learning_rate", 0.001)
        self.batch_size       = ae_cfg.get("batch_size", 256)
        self.epochs           = ae_cfg.get("epochs", 100)
        self.patience         = ae_cfg.get("early_stopping_patience", 10)
        self.thresh_pct       = ae_cfg.get("reconstruction_threshold_percentile", 95)
        self.random_state     = ae_cfg.get("random_state", 42)

        self.model       = None
        self.threshold   = None
        self.input_dim   = self.encoder_layers[0]
        self.is_fitted   = False
        self.train_losses = []
        self.val_losses   = []

        tf.random.set_seed(self.random_state)
        np.random.seed(self.random_state)

    # ─── MODEL ARCHITECTURE ──────────────────────────────────────────────

    def _build_model(self) -> Model:
        """
        Build symmetric encoder-decoder autoencoder.

        Returns:
            Compiled Keras Model.
        """
        inputs = keras.Input(shape=(self.input_dim,), name="input")
        x = inputs

        # Encoder
        for i, units in enumerate(self.encoder_layers[1:], 1):
            x = layers.Dense(units, name=f"encoder_{i}")(x)
            if self.use_batch_norm:
                x = layers.BatchNormalization(name=f"bn_enc_{i}")(x)
            x = layers.Activation(self.activation)(x)

        # Bottleneck
        latent = x

        # Decoder
        for i, units in enumerate(self.decoder_layers[1:], 1):
            x = layers.Dense(units, name=f"decoder_{i}")(x)
            if self.use_batch_norm:
                x = layers.BatchNormalization(name=f"bn_dec_{i}")(x)
            if i < len(self.decoder_layers) - 1:
                x = layers.Activation(self.activation)(x)

        outputs = layers.Dense(self.input_dim, activation="linear", name="output")(x)

        model = Model(inputs, outputs, name="tbml_autoencoder")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.lr),
            loss="mse",
            metrics=["mae"]
        )
        return model

    # ─── TRAINING ────────────────────────────────────────────────────────

    def fit(self, X_normal: np.ndarray,
            X_val: Optional[np.ndarray] = None) -> "AutoencoderAnomalyDetector":
        """
        Train autoencoder on normal (non-TBML) transactions only.

        Args:
            X_normal: Feature matrix of normal transactions (no TBML labels).
            X_val:    Optional validation set for monitoring overfitting.

        Returns:
            self (fitted estimator).
        """
        if not TF_AVAILABLE:
            logger.warning("Using sklearn PCA fallback for autoencoder.")
            return self._fit_fallback(X_normal)

        self.input_dim = X_normal.shape[1]
        self.encoder_layers[0]  = self.input_dim
        self.decoder_layers[-1] = self.input_dim

        self.model = self._build_model()
        logger.info(f"Autoencoder architecture: {self.encoder_layers} → {self.decoder_layers}")
        logger.info(f"Training on {len(X_normal):,} normal transactions...")

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss" if X_val is not None else "loss",
                patience=self.patience,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss" if X_val is not None else "loss",
                factor=0.5, patience=5, min_lr=1e-6
            )
        ]

        val_data = (X_val, X_val) if X_val is not None else None

        history = self.model.fit(
            X_normal, X_normal,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_data=val_data,
            callbacks=callbacks,
            verbose=1
        )

        self.train_losses = history.history["loss"]
        if X_val is not None:
            self.val_losses = history.history.get("val_loss", [])

        # Compute reconstruction threshold on training data
        train_recon = self._reconstruction_error(X_normal)
        self.threshold = float(np.percentile(train_recon, self.thresh_pct))

        self.is_fitted = True
        logger.info(f"Training complete. Anomaly threshold (p{self.thresh_pct}): {self.threshold:.6f}")
        return self

    def _fit_fallback(self, X_normal: np.ndarray) -> "AutoencoderAnomalyDetector":
        """Fallback: PCA-based reconstruction anomaly detection."""
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler

        self._scaler_fb = StandardScaler()
        X_scaled = self._scaler_fb.fit_transform(X_normal)

        n_components = min(16, X_scaled.shape[1] - 1)
        self._pca_fb = PCA(n_components=n_components, random_state=self.random_state)
        self._pca_fb.fit(X_scaled)

        recon   = self._pca_fb.inverse_transform(self._pca_fb.transform(X_scaled))
        errors  = np.mean((X_scaled - recon) ** 2, axis=1)
        self.threshold = float(np.percentile(errors, self.thresh_pct))
        self.is_fitted = True
        logger.info(f"PCA fallback trained. Threshold: {self.threshold:.6f}")
        return self

    # ─── INFERENCE ───────────────────────────────────────────────────────

    def _reconstruction_error(self, X: np.ndarray) -> np.ndarray:
        """Compute per-sample Mean Squared Reconstruction Error."""
        if not TF_AVAILABLE or self.model is None:
            X_scaled = self._scaler_fb.transform(X)
            recon = self._pca_fb.inverse_transform(self._pca_fb.transform(X_scaled))
            return np.mean((X_scaled - recon) ** 2, axis=1)
        X_recon = self.model.predict(X, verbose=0)
        return np.mean((X - X_recon) ** 2, axis=1)

    def anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """
        Return normalized anomaly scores in [0, 1].

        Scores are clipped at 3× the threshold and normalized.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray of anomaly scores ∈ [0, 1].
        """
        assert self.is_fitted, "Model must be fitted before scoring."
        msre   = self._reconstruction_error(X)
        clipped = np.clip(msre, 0, self.threshold * 3)
        scores  = clipped / (self.threshold * 3)
        return scores.round(6)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Binary prediction: 1 = anomalous (TBML candidate), 0 = normal.

        Args:
            X: Feature matrix.

        Returns:
            np.ndarray of binary predictions.
        """
        msre = self._reconstruction_error(X)
        return (msre >= self.threshold).astype(int)

    # ─── PERSISTENCE ─────────────────────────────────────────────────────

    def save(self, path: str) -> None:
        """Save model to disk."""
        os.makedirs(path, exist_ok=True)
        if TF_AVAILABLE and self.model is not None:
            self.model.save(os.path.join(path, "autoencoder.keras"))
        meta = {
            "threshold": self.threshold,
            "is_fitted": self.is_fitted,
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "input_dim": self.input_dim,
        }
        joblib.dump(meta, os.path.join(path, "autoencoder_meta.pkl"))
        logger.info(f"Autoencoder saved to {path}")

    def load(self, path: str) -> "AutoencoderAnomalyDetector":
        """Load model from disk."""
        meta = joblib.load(os.path.join(path, "autoencoder_meta.pkl"))
        self.threshold   = meta["threshold"]
        self.is_fitted   = meta["is_fitted"]
        self.train_losses = meta["train_losses"]
        self.val_losses   = meta["val_losses"]
        self.input_dim    = meta["input_dim"]
        if TF_AVAILABLE:
            model_path = os.path.join(path, "autoencoder.keras")
            if os.path.exists(model_path):
                self.model = keras.models.load_model(model_path)
        logger.info(f"Autoencoder loaded from {path}")
        return self
