"""Model x imputation x measure x window size: one panel per model (rows) and measure/subset (columns), x = window
size, one line per imputation strategy. Usage: python src/plotting/plot_imputation_grid.py <hpc.csv.gz> <out.pdf>"""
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

MODELS = [('AnomalyTransformer', 'Anom.Trans.'), ('GRU', 'GRU'), ('A3TGCN_null_padding_feature', 'ClouDens-A3T*'),
          ('BigST_null_padding_feature', 'ClouDens-BigST*'), ('BigST_null_padding_feature_spatial', 'ClouDens-BigST-ctx*')]
COLUMNS = [('test_vus_pr', 'VUS-PR', 'no_group_4xx_count', '4xx count'),
           ('test_vus_pr', 'VUS-PR', 'no_group_5xx_count', '5xx count'),
           ('standard_normalized', 'Standard NAB', 'no_group_4xx_count', '4xx count'),
           ('standard_normalized', 'Standard NAB', 'no_group_5xx_count', '5xx count'),
           ('reward_fn_normalized', 'Low-FN NAB', 'no_group_4xx_count', '4xx count'),
           ('reward_fn_normalized', 'Low-FN NAB', 'no_group_5xx_count', '5xx count')]
FILLS = [('zero', 'Zero', '#4c78a8', 'o'), ('mean', 'Mean', '#f58518', 's'), ('median', 'Median', '#54a24b', '^')]
WINDOWS = [6, 12, 18, 24, 30]

plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 6.5, 'pdf.fonttype': 42})
fig, axes = plt.subplots(len(MODELS), len(COLUMNS), figsize=(7.16, 5.0), sharex=True, sharey='col')
for c, (col, mlabel, subset, slabel) in enumerate(COLUMNS):
    for r, (m, mname) in enumerate(MODELS):
        ax = axes[r][c]
        for f, flabel, color, mk in FILLS:
            y = [df.loc[(subset, m, f, w), col] for w in WINDOWS]
            ax.plot(WINDOWS, y, color=color, marker=mk, ms=2.6, lw=1.0)
        if col != 'test_vus_pr':
            ax.axhline(0, color='#999999', lw=0.5, ls=':')
        ax.set_xticks(WINDOWS, [str(w) for w in WINDOWS], fontsize=5.5)
        ax.tick_params(labelsize=5.5, length=2, pad=1.5)
        ax.grid(True, color='#e5e5e5', lw=0.4)
        if r == 0:
            ax.set_title(f'{mlabel}\n{slabel}', fontsize=6.8)
        if c == 0:
            ax.set_ylabel(mname, fontsize=6.5)
        if r == len(MODELS) - 1:
            ax.set_xlabel('Window size', fontsize=6)
handles = [Line2D([], [], color=color, marker=mk, ms=3.5, lw=1.2) for _, _, color, mk in FILLS]
fig.legend(handles, [f'{lab} imputation' for _, lab, _, _ in FILLS], loc='upper center', ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=0.3, w_pad=0.3)
fig.savefig(out, bbox_inches='tight')
print('saved', out)
