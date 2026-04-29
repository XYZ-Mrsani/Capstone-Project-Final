import numpy as np
import pandas as pd
import joblib
import json
import logging
from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def nasa_score(y_true, y_pred):
    """
    Asymmetric NASA scoring function for RUL prediction.
    Late predictions (under-estimate RUL, i.e. d < 0) are penalised more heavily
    than early predictions (over-estimate RUL, i.e. d > 0).

    d = y_pred - y_true
    If d < 0 (late):  score += exp(-d/13) - 1
    If d >= 0 (early): score += exp(d/10) - 1
    """
    d = np.array(y_pred) - np.array(y_true)
    score = 0.0
    for di in d:
        if di < 0:
            score += np.exp(-di / 13.0) - 1
        else:
            score += np.exp(di / 10.0) - 1
    return score


def evaluate(y_true, y_pred, name='Model'):
    """Evaluate predictions and return a metrics dictionary."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    ns   = nasa_score(y_true, y_pred)
    logger.info(f"  {name:25s}  RMSE={rmse:8.2f}  MAE={mae:8.2f}  R²={r2:7.4f}  NASA={ns:12.2f}")
    return {'Model': name, 'RMSE': round(rmse, 4), 'MAE': round(mae, 4),
            'R2': round(r2, 4), 'NASA_Score': round(ns, 4)}


class ModelTrainer:
    """Train and evaluate all models (baseline + advanced) for RUL prediction."""

    def __init__(self, model_dir='outputs/models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.results = []
        self.models = {}

    def train_linear_regression(self, X_train, y_train, X_test, y_test):
        logger.info("Training Linear Regression ...")
        model = LinearRegression()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test).clip(0)
        res = evaluate(y_test, y_pred, 'Linear Regression')
        self.results.append(res)
        self.models['Linear Regression'] = model
        joblib.dump(model, self.model_dir / 'linear_regression.pkl')
        return y_pred

    def train_random_forest(self, X_train, y_train, X_test, y_test):
        logger.info("Training Random Forest ...")
        model = RandomForestRegressor(
            n_estimators=100, max_depth=15, min_samples_split=5,
            min_samples_leaf=2, random_state=42, n_jobs=-1
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test).clip(0)
        res = evaluate(y_test, y_pred, 'Random Forest')
        self.results.append(res)
        self.models['Random Forest'] = model
        joblib.dump(model, self.model_dir / 'random_forest.pkl')
        return y_pred

    def train_xgboost(self, X_train, y_train, X_test, y_test):
        logger.info("Training XGBoost ...")
        model = xgb.XGBRegressor(
            n_estimators=300, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=42, n_jobs=-1, verbosity=0
        )
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  verbose=False)
        y_pred = model.predict(X_test).clip(0)
        res = evaluate(y_test, y_pred, 'XGBoost')
        self.results.append(res)
        self.models['XGBoost'] = model
        joblib.dump(model, self.model_dir / 'xgboost.pkl')
        return y_pred

    def train_lstm(self, X_train_seq, y_train_seq, X_test_seq, y_test,
                   epochs=50, batch_size=256):
        logger.info("Training LSTM ...")
        import tensorflow as tf
        tf.get_logger().setLevel('ERROR')
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.callbacks import EarlyStopping

        model = Sequential([
            LSTM(64, return_sequences=True,
                 input_shape=(X_train_seq.shape[1], X_train_seq.shape[2])),
            Dropout(0.3),
            LSTM(32, return_sequences=False),
            Dropout(0.3),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        model.compile(optimizer='adam', loss='mse')
        es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
        model.fit(X_train_seq, y_train_seq, epochs=epochs, batch_size=batch_size,
                  validation_split=0.2, callbacks=[es], verbose=0)
        y_pred = model.predict(X_test_seq, verbose=0).flatten().clip(0)
        res = evaluate(y_test, y_pred, 'LSTM')
        self.results.append(res)
        self.models['LSTM'] = model
        model.save(self.model_dir / 'lstm_model.h5')
        return y_pred

    def plot_feature_importance(self, feat_names, output_dir='outputs/eda'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        for name in ['Random Forest', 'XGBoost']:
            model = self.models.get(name)
            if model is None:
                continue
            imp = model.feature_importances_
            idx = np.argsort(imp)[-20:]
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.barh(range(len(idx)), imp[idx], color='steelblue', edgecolor='white')
            ax.set_yticks(range(len(idx)))
            ax.set_yticklabels([feat_names[i] for i in idx], fontsize=8)
            ax.set_xlabel('Importance')
            ax.set_title(f'{name} – Top 20 Feature Importances', fontweight='bold')
            plt.tight_layout()
            fig.savefig(out / f'feature_importance_{name.lower().replace(" ", "_")}.png',
                        dpi=150, bbox_inches='tight')
            plt.close(fig)
            logger.info(f"Saved feature importance plot for {name}")

    def save_comparison(self, output_dir='outputs'):
        df = pd.DataFrame(self.results)
        path = Path(output_dir) / 'model_comparison.csv'
        df.to_csv(path, index=False)
        logger.info(f"Saved comparison to {path}")
        return df

    def plot_predictions(self, y_test, predictions_dict, output_dir='outputs/eda'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        n = len(predictions_dict)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        if n == 1:
            axes = [axes]
        fig.suptitle('Predicted vs Actual RUL', fontsize=14, fontweight='bold')

        for ax, (name, y_pred) in zip(axes, predictions_dict.items()):
            ax.scatter(y_test, y_pred, alpha=.5, s=15, color='steelblue')
            lims = [0, max(y_test.max(), y_pred.max()) + 10]
            ax.plot(lims, lims, 'r--', linewidth=1, label='Perfect')
            ax.set_xlim(lims)
            ax.set_ylim(lims)
            ax.set_xlabel('Actual RUL')
            ax.set_ylabel('Predicted RUL')
            ax.set_title(name)
            ax.legend()

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out / 'predictions_scatter.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info("Saved prediction scatter plots")

    def plot_residuals(self, y_test, predictions_dict, output_dir='outputs/eda'):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        n = len(predictions_dict)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        if n == 1:
            axes = [axes]
        fig.suptitle('Residual Distribution', fontsize=14, fontweight='bold')

        for ax, (name, y_pred) in zip(axes, predictions_dict.items()):
            residuals = y_test - y_pred
            ax.hist(residuals, bins=30, color='coral', edgecolor='white', alpha=.8)
            ax.axvline(0, color='black', ls='--')
            ax.set_xlabel('Residual (Actual - Predicted)')
            ax.set_ylabel('Count')
            ax.set_title(name)

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out / 'residuals_histogram.png', dpi=150, bbox_inches='tight')
        plt.close(fig)
        logger.info("Saved residual histograms")


def create_sequences(df, feat_cols, seq_len=30, target_col='RUL'):
    """Create sliding-window sequences for LSTM from a dataframe with RUL column."""
    X_seq, y_seq = [], []
    for uid in df['Unit'].unique():
        edf = df[df['Unit'] == uid].sort_values('Cycle')
        vals = edf[feat_cols].values
        rul  = edf[target_col].values
        for i in range(len(vals) - seq_len + 1):
            X_seq.append(vals[i:i + seq_len])
            y_seq.append(rul[i + seq_len - 1])
    return np.array(X_seq), np.array(y_seq)


def create_test_sequences(df_test, feat_cols, seq_len=30):
    """Create one sequence per test engine (last `seq_len` cycles)."""
    X_seq = []
    for uid in sorted(df_test['Unit'].unique()):
        edf = df_test[df_test['Unit'] == uid].sort_values('Cycle')
        vals = edf[feat_cols].values
        if len(vals) >= seq_len:
            X_seq.append(vals[-seq_len:])
        else:
            pad = np.tile(vals[0], (seq_len - len(vals), 1))
            X_seq.append(np.vstack([pad, vals]))
    return np.array(X_seq)
