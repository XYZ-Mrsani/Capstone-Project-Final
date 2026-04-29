import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SETTING_COLS = ['Setting1', 'Setting2', 'Setting3']
SENSOR_COLS  = [f'Sensor{i}' for i in range(1, 22)]
ID_COLS      = ['Unit', 'Cycle']
ALL_COLS     = ID_COLS + SETTING_COLS + SENSOR_COLS
RUL_CAP = 125


class CMAPSSDataLoader:

    def __init__(self, data_dir='data'):
        self.data_dir = Path(data_dir)

    def load_train(self, dataset='FD001'):
        fp = self.data_dir / f'train_{dataset}.txt'
        logger.info(f"Loading training data from {fp}")
        df = pd.read_csv(fp, sep=r'\s+', header=None, names=ALL_COLS)
        logger.info(f"  -> {len(df)} rows, {df['Unit'].nunique()} engines")
        return df

    def load_test(self, dataset='FD001'):
        fp = self.data_dir / f'test_{dataset}.txt'
        logger.info(f"Loading test data from {fp}")
        df = pd.read_csv(fp, sep=r'\s+', header=None, names=ALL_COLS)
        logger.info(f"  -> {len(df)} rows, {df['Unit'].nunique()} engines")
        return df

    def load_rul(self, dataset='FD001'):
        fp = self.data_dir / f'RUL_{dataset}.txt'
        logger.info(f"Loading RUL labels from {fp}")
        rul = pd.read_csv(fp, sep=r'\s+', header=None, names=['RUL'])
        logger.info(f"  -> {len(rul)} labels")
        return rul['RUL'].values

    def load_all(self, dataset='FD001'):
        return self.load_train(dataset), self.load_test(dataset), self.load_rul(dataset)

    load_train_data = load_train
    load_test_data  = load_test
    load_rul_labels = load_rul


class DataPreprocessor:

    def __init__(self):
        self.scaler = StandardScaler()
        self.constant_cols = []

    def find_constant_columns(self, df, threshold=0.001):
        numeric_cols = SETTING_COLS + SENSOR_COLS
        variances = df[numeric_cols].var()
        self.constant_cols = variances[variances < threshold].index.tolist()
        logger.info(f"Constant/near-constant columns ({len(self.constant_cols)}): {self.constant_cols}")
        return self.constant_cols

    def drop_constant_columns(self, df):
        return df.drop(columns=[c for c in self.constant_cols if c in df.columns])

    def fit_normalize(self, df_train):
        cols = [c for c in SETTING_COLS + SENSOR_COLS if c in df_train.columns]
        self.scaler.fit(df_train[cols])
        df_train[cols] = self.scaler.transform(df_train[cols])
        return df_train

    def transform_normalize(self, df):
        cols = [c for c in SETTING_COLS + SENSOR_COLS if c in df.columns]
        df[cols] = self.scaler.transform(df[cols])
        return df

    @staticmethod
    def add_rul_to_train(df):
        df = df.copy()
        max_cycles = df.groupby('Unit')['Cycle'].transform('max')
        df['RUL'] = max_cycles - df['Cycle']
        return df

    def preprocess(self, df_train, df_test):
        logger.info("Starting preprocessing pipeline ...")
        self.find_constant_columns(df_train)
        df_train = self.drop_constant_columns(df_train)
        df_test  = self.drop_constant_columns(df_test)
        df_train = self.fit_normalize(df_train)
        df_test  = self.transform_normalize(df_test)
        logger.info("Preprocessing complete.")
        return df_train, df_test


class FeatureEngineer:

    @staticmethod
    def rolling_features(df, windows=(5, 10, 20)):
        df = df.copy()
        sensor_cols = [c for c in df.columns if c.startswith('Sensor')]
        for w in windows:
            for s in sensor_cols:
                grp = df.groupby('Unit')[s]
                df[f'{s}_rmean_{w}']  = grp.transform(lambda x: x.rolling(w, min_periods=1).mean())
                df[f'{s}_rstd_{w}']   = grp.transform(lambda x: x.rolling(w, min_periods=1).std().fillna(0))
        logger.info(f"Added rolling features for windows {windows}")
        return df

    @staticmethod
    def degradation_features(df):
        df = df.copy()
        df['cycle_norm'] = df['Cycle'].astype(float)
        sensor_cols = [c for c in df.columns if c.startswith('Sensor') and '_' not in c]
        for s in sensor_cols:
            df[f'{s}_diff'] = df.groupby('Unit')[s].diff().fillna(0)
        logger.info("Added degradation features")
        return df

    @staticmethod
    def fusion_features(df):
        df = df.copy()
        sensor_cols = [c for c in df.columns if c.startswith('Sensor') and '_' not in c]
        df['sensor_mean'] = df[sensor_cols].mean(axis=1)
        df['sensor_std']  = df[sensor_cols].std(axis=1)
        df['sensor_max']  = df[sensor_cols].max(axis=1)
        df['sensor_min']  = df[sensor_cols].min(axis=1)
        df['sensor_range'] = df['sensor_max'] - df['sensor_min']
        logger.info("Added sensor fusion features")
        return df

    @classmethod
    def engineer(cls, df):
        logger.info("Starting feature engineering ...")
        df = cls.rolling_features(df)
        df = cls.degradation_features(df)
        df = cls.fusion_features(df)
        logger.info("Feature engineering complete.")
        return df

    @classmethod
    def create_features(cls, df):
        return cls.engineer(df)


def prepare_data(df_train, df_test, rul_labels, rul_cap=125):
    logger.info(f"Preparing modelling data (RUL cap = {rul_cap}) ...")

    df_train = DataPreprocessor.add_rul_to_train(df_train)
    df_train['RUL'] = df_train['RUL'].clip(upper=rul_cap)
    y_train = df_train['RUL'].values

    test_last = df_test.groupby('Unit').last().reset_index()
    test_last['RUL'] = rul_labels
    y_test = test_last['RUL'].values

    feat_cols = [c for c in df_train.columns if c not in ID_COLS + ['RUL']]
    X_train = df_train[feat_cols].values
    X_test  = test_last[feat_cols].values

    logger.info(f"  X_train: {X_train.shape}, X_test: {X_test.shape}")
    return X_train, y_train, X_test, y_test, feat_cols, df_train, test_last


prepare_training_data = prepare_data


def get_feature_names(df):
    return [c for c in df.columns if c not in ID_COLS + ['RUL']]


get_feature_columns = get_feature_names
