"""VUS-PR across window sizes for zero / mean / median imputation on 4xx count and 5xx count.
Same models, colors and line styles as Fig. 6 (results_by_window_VUS-PR.pdf).
Usage: python src/plotting/plot_imputation_vus_pr.py <hpc.csv.gz> <out.pdf>"""
import sys
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

src, out = sys.argv[1], sys.argv[2]
df = pd.read_csv(src, usecols=['subset', 'model_folder', 'fill_nan_value', 'window',
                               'post_processing_strategy', 'test_vus_pr'])
df = df[df.post_processing_strategy == 'mean_reconstruction_errors']
df = df.groupby(['subset', 'model_folder', 'fill_nan_value', 'window'], as_index=False).test_vus_pr.first()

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
SUBSETS = [('no_group_4xx_count', '4xx count'), ('no_group_5xx_count', '5xx count')]
FILLS = [('zero', 'Zero imputation'), ('mean', 'Mean imputation'), ('median', 'Median imputation')]
WINDOWS = [6, 12, 18, 24, 30]

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 8, 'pdf.fonttype': 42})
fig, axes = plt.subplots(2, 3, figsize=(7.16, 2.55), sharex=True, sharey='row')
for r, (subset, slabel) in enumerate(SUBSETS):
    for c, (fill, flabel) in enumerate(FILLS):
        ax = axes[r][c]
        for folder, label, color, ls, mk in MODELS:
            d = df[(df.subset == subset) & (df.model_folder == folder) & (df.fill_nan_value == fill)]
            d = d.set_index('window').reindex(WINDOWS)
            ax.plot(WINDOWS, d.test_vus_pr, color=color, ls=ls, marker=mk, ms=2.6, lw=1.0, alpha=0.85)
        ax.set_xticks(WINDOWS)
        ax.grid(True, color='#dddddd', lw=0.5)
        ax.tick_params(length=2, pad=1.5)
        if r == 0:
            ax.set_title(flabel)
        if r == 1 and c == 1:
            ax.set_xlabel('Window size', labelpad=1)
        if c == 0:
            ax.set_ylabel(f'VUS-PR\n({slabel})')
handles = [Line2D([], [], color=color, ls=ls, marker=mk, ms=3, lw=1.0) for _, _, color, ls, mk in MODELS]
fig.legend(handles, [m[1] for m in MODELS], loc='upper center', ncol=8, frameon=False, fontsize=6.2,
           bbox_to_anchor=(0.5, 1.0), columnspacing=0.6, handlelength=2.6, handletextpad=0.3)
fig.tight_layout(rect=(0, 0, 1, 0.92), h_pad=0.2, w_pad=0.5)
fig.savefig(out, bbox_inches='tight')
print('saved', out)
