"""Model x imputation x measure x window size: one panel per model (rows) and measure/subset (columns), x = window
size, one line per imputation strategy. Usage: python src/plotting/plot_imputation_compact.py <hpc.csv.gz> <out.pdf>"""
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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

MODELS = [('BigST_null_padding_feature_spatial', 'ClouDens-BigST-ctx*', '-'), ('AnomalyTransformer', 'Anom.Trans.', '--')]
PANELS = [('test_vus_pr', 'VUS-PR', 'no_group_4xx_count', '4xx count'),
          ('test_vus_pr', 'VUS-PR', 'no_group_5xx_count', '5xx count'),
          ('reward_fn_normalized', 'Low-FN NAB', 'no_group_4xx_count', '4xx count'),
          ('reward_fn_normalized', 'Low-FN NAB', 'no_group_5xx_count', '5xx count')]
FILLS = [('zero', 'Zero', '#4c78a8', 'o'), ('mean', 'Mean', '#f58518', 's'), ('median', 'Median', '#54a24b', '^')]
WINDOWS = [6, 12, 18, 24, 30]

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 7, 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.3), sharex=True)
for ax, (col, mlabel, subset, slabel) in zip(axes.flat, PANELS):
    for m, _, ls in MODELS:
        for f, _, color, mk in FILLS:
            y = [df.loc[(subset, m, f, w), col] for w in WINDOWS]
            ax.plot(WINDOWS, y, color=color, ls=ls, marker=mk, ms=3, lw=1.1,
                    mfc=color if ls == '-' else 'white')
    ax.set_title(slabel, fontsize=7)
    ax.set_xticks(WINDOWS)
    ax.tick_params(labelsize=6, length=2, pad=1.5)
    ax.grid(True, color='#e5e5e5', lw=0.4)
axes[0][0].set_ylabel('VUS-PR')
axes[1][0].set_ylabel('Low-FN NAB')
for ax in axes[1]:
    ax.set_xlabel('Window size', fontsize=6.5)
h1 = [Line2D([], [], color=color, marker=mk, ms=3.5, lw=1.2) for _, _, color, mk in FILLS]
h2 = [Line2D([], [], color='#555555', ls=ls, lw=1.1) for _, _, ls in MODELS]
fig.legend(h1, [f'{lab} imputation' for _, lab, _, _ in FILLS], loc='upper center', ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.0), fontsize=6.3, columnspacing=1.0, handlelength=2.2)
fig.legend(h2, [n for _, n, _ in MODELS], loc='upper center', ncol=2, frameon=False,
           bbox_to_anchor=(0.5, 0.955), fontsize=6.3, columnspacing=1.5, handlelength=2.6)
fig.tight_layout(rect=(0, 0, 1, 0.9), h_pad=0.3, w_pad=0.5)
fig.savefig(out, bbox_inches='tight')
print('saved', out)
