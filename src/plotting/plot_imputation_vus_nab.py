"""VUS-PR across window sizes for zero / mean / median imputation on 4xx count and 5xx count.
Same models, colors and line styles as Fig. 6 (results_by_window_VUS-PR.pdf).
Usage: python src/plotting/plot_imputation_vus_nab.py <hpc.csv.gz> <out.pdf>"""
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src, out = sys.argv[1], sys.argv[2]
raw = pd.read_csv(src, usecols=['subset', 'model_folder', 'fill_nan_value', 'window', 'post_processing_strategy',
                                'score_normalization', 'threshold_type', 'anomaly_threshold', 'topk',
                                'test_vus_pr', 'reward_fn_normalized'])
keys = ['subset', 'model_folder', 'fill_nan_value', 'window']
vus = raw[raw.post_processing_strategy == 'mean_reconstruction_errors'].groupby(keys).test_vus_pr.first()
# NAB as in Table III: LF on the mean forecast errors (topk NaN), per-node normalization, percentile p = 99.7,
# best LF windows (W, W') of each model on the test period
nab = raw[(raw.post_processing_strategy == 'likelihood') & (raw.score_normalization == 'per_node') &
          (raw.threshold_type == 'percentile') & (raw.anomaly_threshold == 99.7) & raw.topk.isna()]
nab = nab.groupby(keys).reward_fn_normalized.max()
df = pd.concat([vus, nab], axis=1).reset_index()

RED, BLUE = '#e45756', '#4c78a8'
MODELS = [  # folder, label, color, linestyle, marker
    ('AnomalyTransformer', 'Anom.Trans.', '#f58518', '-', 'o'),
    ('GRU', 'GRU', '#54a24b', '-', 'o'),
    ('A3TGCN', 'ClouDens-A3T', BLUE, '--', 'o'),
    ('A3TGCN_null_padding_feature', 'ClouDens-A3T*', BLUE, '-', 'o'),
    ('BigST', 'ClouDens-BigST', RED, '--', 's'),
    ('BigST_null_padding_feature', 'ClouDens-BigST*', RED, '-', 's'),
    ('BigST_spatial', 'ClouDens-BigST-ctx', RED, '--', 'o'),
    ('BigST_null_padding_feature_spatial', 'ClouDens-BigST-ctx*', RED, '-', 'o'),
]
ROWS = [('no_group_4xx_count', '4xx count', 'test_vus_pr', 'VUS-PR'), ('no_group_5xx_count', '5xx count', 'test_vus_pr', 'VUS-PR'),
        ('no_group_4xx_count', '4xx count', 'reward_fn_normalized', 'Low-FN NAB'), ('no_group_5xx_count', '5xx count', 'reward_fn_normalized', 'Low-FN NAB')]
FILLS = [('zero', 'Zero imputation'), ('mean', 'Mean imputation'), ('median', 'Median imputation')]
WINDOWS = [6, 12, 18, 24, 30]

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 8, 'pdf.fonttype': 42})
fig, axes = plt.subplots(4, 3, figsize=(7.16, 6.2), sharex=True, sharey='row')
for r, (subset, slabel, col, mlabel) in enumerate(ROWS):
    for c, (fill, flabel) in enumerate(FILLS):
        ax = axes[r][c]
        for folder, label, color, ls, mk in MODELS:
            d = df[(df.subset == subset) & (df.model_folder == folder) & (df.fill_nan_value == fill)]
            d = d.set_index('window').reindex(WINDOWS)
            ax.plot(WINDOWS, d[col], color=color, ls=ls, marker=mk, ms=3.5, lw=1.2, alpha=0.85)
        ax.set_xticks(WINDOWS)
        ax.grid(True, color='#dddddd', lw=0.5)
        if r == 0:
            ax.set_title(flabel)
        if r == len(ROWS) - 1:
            ax.set_xlabel('Window size')
        if c == 0:
            ax.set_ylabel(f'{mlabel}\n({slabel})')
handles = [Line2D([], [], color=color, ls=ls, marker=mk, ms=4, lw=1.2) for _, _, color, ls, mk in MODELS]
fig.legend(handles, [m[1] for m in MODELS], loc='upper center', ncol=4, frameon=False,
           bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handlelength=2.6)
fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4, w_pad=0.6)
fig.savefig(out, bbox_inches='tight')
print('saved', out)
