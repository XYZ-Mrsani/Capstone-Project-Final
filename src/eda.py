import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('deep')
plt.rcParams.update({'figure.dpi': 150, 'savefig.dpi': 150, 'font.size': 10})

SENSOR_COLS = [f'Sensor{i}' for i in range(1, 22)]
SETTING_COLS = ['Setting1', 'Setting2', 'Setting3']


class EDAAnalyzer:
    def __init__(self, output_dir='outputs/eda'):
        self.out = Path(output_dir)
        self.out.mkdir(parents=True, exist_ok=True)

    def _save(self, fig, name):
        path = self.out / name
        fig.savefig(path, bbox_inches='tight')
        plt.close(fig)
        logger.info(f"Saved: {path}")

    def plot_overview(self, df_train, df_test, rul_labels):
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Dataset Overview – NASA C-MAPSS FD001', fontsize=14, fontweight='bold')

        cycles = df_train.groupby('Unit')['Cycle'].max()
        axes[0, 0].hist(cycles, bins=30, color='steelblue', edgecolor='white', alpha=.85)
        axes[0, 0].set_xlabel('Engine Lifetime (cycles)')
        axes[0, 0].set_ylabel('Count')
        axes[0, 0].set_title('(a) Training Engine Lifetime Distribution')
        axes[0, 0].axvline(cycles.mean(), color='red', ls='--', label=f'Mean={cycles.mean():.0f}')
        axes[0, 0].legend()

        axes[0, 1].hist(rul_labels, bins=30, color='coral', edgecolor='white', alpha=.85)
        axes[0, 1].set_xlabel('RUL (cycles)')
        axes[0, 1].set_ylabel('Count')
        axes[0, 1].set_title('(b) Test-Set RUL Distribution')
        axes[0, 1].axvline(np.mean(rul_labels), color='red', ls='--', label=f'Mean={np.mean(rul_labels):.0f}')
        axes[0, 1].legend()

        samples = df_train.groupby('Unit').size()
        axes[1, 0].bar(samples.index, samples.values, color='teal', alpha=.7)
        axes[1, 0].set_xlabel('Engine ID')
        axes[1, 0].set_ylabel('Number of Cycles')
        axes[1, 0].set_title('(c) Training Samples per Engine')

        stats = {
            'Metric': ['Train engines', 'Test engines', 'Train rows', 'Test rows',
                        'Sensors', 'Settings', 'Mean lifetime', 'Mean test RUL'],
            'Value': [df_train['Unit'].nunique(), df_test['Unit'].nunique(),
                      len(df_train), len(df_test), 21, 3,
                      f'{cycles.mean():.1f}', f'{np.mean(rul_labels):.1f}']
        }
        axes[1, 1].axis('off')
        table = axes[1, 1].table(cellText=list(zip(stats['Metric'], stats['Value'])),
                                  colLabels=['Metric', 'Value'],
                                  loc='center', cellLoc='center')
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1, 1.5)
        axes[1, 1].set_title('(d) Dataset Summary')

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        self._save(fig, 'data_overview.png')

    def plot_sensor_distributions(self, df, tag='training'):
        sensor_cols = [c for c in SENSOR_COLS if c in df.columns]
        n = len(sensor_cols)
        ncols = 7
        nrows = (n + ncols - 1) // ncols
        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3 * nrows))
        fig.suptitle(f'Sensor Value Distributions ({tag.title()})', fontsize=14, fontweight='bold')
        axes = axes.flatten()
        for i, s in enumerate(sensor_cols):
            axes[i].hist(df[s], bins=50, color='steelblue', edgecolor='white', alpha=.8)
            axes[i].set_title(s, fontsize=9)
            axes[i].tick_params(labelsize=7)
        for j in range(i + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self._save(fig, f'sensor_distributions_{tag}.png')

    def plot_degradation(self, df_train):
        sensor_cols = [c for c in SENSOR_COLS if c in df_train.columns]
        engines = sorted(df_train['Unit'].unique())[:5]
        fig, axes = plt.subplots(3, 2, figsize=(14, 12))
        fig.suptitle('Engine Degradation Patterns (Selected Sensors & Engines)', fontsize=14, fontweight='bold')
        key_sensors = ['Sensor2', 'Sensor3', 'Sensor4', 'Sensor7', 'Sensor11', 'Sensor12']
        key_sensors = [s for s in key_sensors if s in sensor_cols][:6]
        axes = axes.flatten()
        for idx, sensor in enumerate(key_sensors):
            for eid in engines:
                edata = df_train[df_train['Unit'] == eid]
                axes[idx].plot(edata['Cycle'], edata[sensor], alpha=.6, linewidth=.8, label=f'Eng {eid}')
            axes[idx].set_title(sensor, fontsize=10)
            axes[idx].set_xlabel('Cycle')
            axes[idx].set_ylabel('Value')
            if idx == 0:
                axes[idx].legend(fontsize=7, loc='best')
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        self._save(fig, 'degradation_patterns.png')

    def plot_correlations(self, df_train):
        sensor_cols = [c for c in SENSOR_COLS if c in df_train.columns]
        corr = df_train[sensor_cols].corr()
        fig, ax = plt.subplots(figsize=(12, 10))
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                    center=0, ax=ax, linewidths=.5, annot_kws={'size': 7})
        ax.set_title('Sensor Correlation Matrix', fontsize=14, fontweight='bold')
        plt.tight_layout()
        self._save(fig, 'sensor_correlations.png')

    def plot_settings(self, df_train):
        setting_cols = [c for c in SETTING_COLS if c in df_train.columns]
        fig, axes = plt.subplots(1, len(setting_cols), figsize=(5 * len(setting_cols), 4))
        fig.suptitle('Operational Settings Distribution', fontsize=14, fontweight='bold')
        if len(setting_cols) == 1:
            axes = [axes]
        for i, s in enumerate(setting_cols):
            axes[i].hist(df_train[s], bins=50, color='teal', edgecolor='white', alpha=.8)
            axes[i].set_title(s)
            axes[i].set_xlabel('Value')
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        self._save(fig, 'operational_settings.png')

    def plot_rul_vs_sensors(self, df_train):
        last = df_train.groupby('Unit').last().reset_index()
        max_cyc = df_train.groupby('Unit')['Cycle'].max().reset_index()
        max_cyc.columns = ['Unit', 'MaxCycle']
        last = last.merge(max_cyc, on='Unit')
        
        sensor_cols = [c for c in SENSOR_COLS if c in last.columns][:6]
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        fig.suptitle('Last-Cycle Sensor Values vs Engine Lifetime', fontsize=14, fontweight='bold')
        axes = axes.flatten()
        for i, s in enumerate(sensor_cols):
            axes[i].scatter(last['MaxCycle'], last[s], alpha=.6, s=20, color='steelblue')
            axes[i].set_xlabel('Engine Lifetime (cycles)')
            axes[i].set_ylabel(s)
            axes[i].set_title(s)
        plt.tight_layout(rect=[0, 0, 1, 0.95])
        self._save(fig, 'rul_vs_sensors.png')

    def run_all(self, df_train, df_test, rul_labels):
        logger.info("Running full EDA pipeline ...")
        self.plot_overview(df_train, df_test, rul_labels)
        self.plot_sensor_distributions(df_train, 'training')
        self.plot_sensor_distributions(df_test, 'test')
        self.plot_degradation(df_train)
        self.plot_correlations(df_train)
        self.plot_settings(df_train)
        self.plot_rul_vs_sensors(df_train)
        logger.info("EDA pipeline complete.")

    run_full_eda = run_all
