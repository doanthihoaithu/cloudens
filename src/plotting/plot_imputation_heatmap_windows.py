"""Window-resolved heatmap: VUS-PR, Standard NAB and Low-FN NAB per model (rows) and imputation x window size
(columns), for 4xx count and 5xx count. Usage: python src/plotting/plot_imputation_heatmap_windows.py <hpc.csv.gz> <out.pdf>"""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
raw = pd.read_csv(src, usecols=['subset', 'model_folder', 'fill_nan_value', 'window', 'post_processing_strategy',
                                'score_normalization', 'threshold_type', 'anomaly_threshold', 'topk',
                                'test_vus_pr', 'reward_fn_normalized', 'standard_normalized'])
keys = ['subset', 'model_folder', 'fill_nan_value', 'window']
vus = raw[raw.post_processing_strategy == 'mean_reconstruction_errors'].groupby(keys).test_vus_pr.first()
nab = raw[(raw.post_processing_strategy == 'likelihood') & (raw.score_normalization == 'per_node') &
          (raw.threshold_type == 'percentile') & (raw.anomaly_threshold == 99.7) & raw.topk.isna()]
# As in Table III: the LF windows (W, W') with the highest Low-FN NAB; its Standard NAB from the same setting
nab = nab.loc[nab.groupby(keys).reward_fn_normalized.idxmax()].set_index(keys)[['reward_fn_normalized', 'standard_normalized']]
df = pd.concat([vus, nab], axis=1)

MODELS = [('AnomalyTransformer', 'Anom.Trans.'), ('GRU', 'GRU'), ('A3TGCN', 'ClouDens-A3T'),
          ('A3TGCN_null_padding_feature', 'ClouDens-A3T*'), ('BigST', 'ClouDens-BigST'),
          ('BigST_null_padding_feature', 'ClouDens-BigST*'), ('BigST_spatial', 'ClouDens-BigST-ctx'),
          ('BigST_null_padding_feature_spatial', 'ClouDens-BigST-ctx*')]
SUBSETS = [('no_group_4xx_count', '4xx count'), ('no_group_5xx_count', '5xx count')]
FILLS = ['zero', 'mean', 'median']
WINDOWS = [6, 12, 18, 24, 30]
METRICS = [('test_vus_pr', 'VUS-PR'), ('standard_normalized', 'Standard NAB'), ('reward_fn_normalized', 'Low-FN NAB')]
GAP = 1   # empty column between imputation strategies

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 7, 'pdf.fonttype': 42})
fig, axes = plt.subplots(3, 2, figsize=(7.16, 4.9), sharey=True, gridspec_kw={'wspace': 0.12, 'hspace': 0.45})
ncol = len(FILLS) * len(WINDOWS) + GAP * (len(FILLS) - 1)
for r, (col, mlabel) in enumerate(METRICS):
    for c, (subset, slabel) in enumerate(SUBSETS):
        ax = axes[r][c]
        M = np.full((len(MODELS), ncol), np.nan)
        for i, (m, _) in enumerate(MODELS):
            for k, f in enumerate(FILLS):
                for j, w in enumerate(WINDOWS):
                    M[i, k * (len(WINDOWS) + GAP) + j] = df.loc[(subset, m, f, w), col]
        im = ax.imshow(np.ma.masked_invalid(M), cmap='Blues', aspect='auto')
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
        cb.ax.tick_params(labelsize=5.5, length=2)
        cb.outline.set_visible(False)
        xt = [k * (len(WINDOWS) + GAP) + j for k in range(len(FILLS)) for j in range(len(WINDOWS))]
        ax.set_xticks(xt, [str(w) for _ in FILLS for w in WINDOWS], fontsize=5.5)
        for k, f in enumerate(FILLS):
            ax.text(k * (len(WINDOWS) + GAP) + (len(WINDOWS) - 1) / 2, -0.75, f.capitalize(), ha='center',
                    va='bottom', fontsize=6.5)
        ax.set_yticks(range(len(MODELS)), [m[1] for m in MODELS])
        ax.tick_params(length=0)
        ax.set_title(f'{mlabel} ({slabel})', fontsize=7.5, pad=11)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, ncol), minor=True)
        ax.set_yticks(np.arange(-.5, len(MODELS)), minor=True)
        ax.grid(which='minor', color='white', lw=0.8)
        ax.tick_params(which='minor', length=0)
        if r == len(METRICS) - 1:
            ax.set_xlabel('Window size', fontsize=6.5)
fig.savefig(out, bbox_inches='tight')
print('saved', out)
