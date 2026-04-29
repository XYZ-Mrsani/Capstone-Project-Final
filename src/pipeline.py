import sys, os, json, logging
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))

from data_preprocessing import (CMAPSSDataLoader, DataPreprocessor,
                                 FeatureEngineer, prepare_data, get_feature_names)
from eda import EDAAnalyzer
from models import (ModelTrainer, create_sequences, create_test_sequences)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SEQ_LEN = 30
RUL_CAP = 125


def run_pipeline(dataset='FD001', data_dir='data', output_dir='outputs'):
    data_dir   = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    eda_dir    = output_dir / 'eda'
    model_dir  = output_dir / 'models'

    logger.info("=" * 70)
    logger.info(f"  RUL PREDICTION PIPELINE – {dataset}  (Milestone 3)")
    logger.info("=" * 70)

    loader = CMAPSSDataLoader(str(data_dir))
    df_train_raw, df_test_raw, rul_labels = loader.load_all(dataset)

    eda = EDAAnalyzer(str(eda_dir))
    eda.run_all(df_train_raw.copy(), df_test_raw.copy(), rul_labels)

    preprocessor = DataPreprocessor()
    df_train, df_test = preprocessor.preprocess(df_train_raw.copy(), df_test_raw.copy())

    df_train = FeatureEngineer.engineer(df_train)
    df_test  = FeatureEngineer.engineer(df_test)

    df_train = df_train.fillna(0)
    df_test  = df_test.fillna(0)

    X_train, y_train, X_test, y_test, feat_cols, df_train_labelled, df_test_last = \
        prepare_data(df_train, df_test, rul_labels, rul_cap=RUL_CAP)

    logger.info(f"Features: {len(feat_cols)}")

    trainer = ModelTrainer(str(model_dir))
    predictions = {}

    predictions['Linear Regression'] = trainer.train_linear_regression(
        X_train, y_train, X_test, y_test)
    predictions['Random Forest'] = trainer.train_random_forest(
        X_train, y_train, X_test, y_test)

    predictions['XGBoost'] = trainer.train_xgboost(
        X_train, y_train, X_test, y_test)

    logger.info("Preparing LSTM sequences ...")
    X_train_seq, y_train_seq = create_sequences(df_train_labelled, feat_cols, seq_len=SEQ_LEN)
    X_test_seq = create_test_sequences(df_test, feat_cols, seq_len=SEQ_LEN)
    logger.info(f"  Train sequences: {X_train_seq.shape}, Test sequences: {X_test_seq.shape}")
    predictions['LSTM'] = trainer.train_lstm(X_train_seq, y_train_seq, X_test_seq, y_test,
                                              epochs=50, batch_size=256)

    trainer.plot_feature_importance(feat_cols, str(eda_dir))
    trainer.plot_predictions(y_test, predictions, str(eda_dir))
    trainer.plot_residuals(y_test, predictions, str(eda_dir))
    comparison_df = trainer.save_comparison(str(output_dir))

    with open(output_dir / 'feature_cols.json', 'w') as f:
        json.dump(feat_cols, f)

    pred_df = pd.DataFrame({'Actual_RUL': y_test})
    for name, preds in predictions.items():
        pred_df[name] = preds
    pred_df.to_csv(output_dir / 'test_predictions.csv', index=False)

    logger.info("=" * 70)
    logger.info("  PIPELINE COMPLETE")
    logger.info("=" * 70)
    print("\n" + comparison_df.to_string(index=False))
    return comparison_df


if __name__ == '__main__':
    root_dir = Path(__file__).parent.parent
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'FD001'
    run_pipeline(dataset=dataset,
                 data_dir=str(root_dir / 'data'),
                 output_dir=str(root_dir / 'outputs'))
