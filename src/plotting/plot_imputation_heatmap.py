"""Heatmap of VUS-PR and Low-FN NAB (mean over window sizes 6-30); Standard NAB too per model and imputation strategy.
Usage: python src/plotting/plot_imputation_heatmap.py <hpc.csv.gz> <out.pdf>"""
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
df = pd.concat([vus, nab], axis=1).reset_index()
print(df[(df.subset == 'no_group_5xx_count') & (df.fill_nan_value == 'zero') & (df.window == 30)])
df = df.groupby(['subset', 'model_folder', 'fill_nan_value'])[['test_vus_pr', 'standard_normalized', 'reward_fn_normalized']].mean()

MODELS = [('AnomalyTransformer', 'Anom.Trans.'), ('GRU', 'GRU'), ('A3TGCN', 'ClouDens-A3T'),
          ('A3TGCN_null_padding_feature', 'ClouDens-A3T*'), ('BigST', 'ClouDens-BigST'),
          ('BigST_null_padding_feature', 'ClouDens-BigST*'), ('BigST_spatial', 'ClouDens-BigST-ctx'),
          ('BigST_null_padding_feature_spatial', 'ClouDens-BigST-ctx*')]
SUBSETS = [('no_group_4xx_count', '4xx count'), ('no_group_5xx_count', '5xx count')]
FILLS = ['zero', 'mean', 'median']
METRICS = [('test_vus_pr', 'VUS-PR', '{:.3f}'), ('standard_normalized', 'Standard NAB', '{:.1f}'),
           ('reward_fn_normalized', 'Low-FN NAB', '{:.1f}')]

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 7, 'pdf.fonttype': 42})
fig, axes = plt.subplots(3, 2, figsize=(3.5, 5.8), sharey=True, gridspec_kw={'wspace': 0.06, 'hspace': 0.32})
for r, (col, mlabel, fmt) in enumerate(METRICS):
    for c, (subset, slabel) in enumerate(SUBSETS):
        ax = axes[r][c]
        M = np.array([[df.loc[(subset, m, f), col] for f in FILLS] for m, _ in MODELS])
        lo, hi = M.min(), M.max()
        ax.imshow(M, cmap='Blues', vmin=lo - 0.15 * (hi - lo), vmax=hi, aspect='auto')
        best_row = M.argmax(axis=1)   # best imputation of each model
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                dark = (M[i, j] - lo) / (hi - lo + 1e-12) > 0.6
                ax.text(j, i, fmt.format(M[i, j]).lstrip('0') if col == 'test_vus_pr' else fmt.format(M[i, j]),
                        ha='center', va='center', fontsize=6.3, color='white' if dark else 'black',
                        fontweight='bold' if j == best_row[i] else 'normal')
        ax.set_xticks(range(3), [f.capitalize() for f in FILLS])
        ax.set_yticks(range(len(MODELS)), [m[1] for m in MODELS])
        ax.tick_params(length=0)
        ax.set_title(f'{mlabel} ({slabel})', fontsize=7.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-.5, 3), minor=True)
        ax.set_yticks(np.arange(-.5, len(MODELS)), minor=True)
        ax.grid(which='minor', color='white', lw=1)
        ax.tick_params(which='minor', length=0)
fig.savefig(out, bbox_inches='tight')
print('saved', out)
