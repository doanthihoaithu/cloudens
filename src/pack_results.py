"""
Pack the result files behind the tables and figures of the paper into one archive (e.g. for Zenodo), so that
they can be rebuilt with the results explorer without training any model (README §9, step 6).

    python src/pack_results.py                       # -> cloudens_results.tar.gz (550 MB of files, ~515 MB archive)
    python src/pack_results.py --trim                # without the 'global' score files (440 MB of files)
    python src/pack_results.py --check               # list what would be packed, write nothing

Contents (paths kept relative to the project root, so extract the archive there):
  merged_results/hpc.csv.gz                    every grid-search row: tables, window / imputation figures
  merged_results/hpc_combined.csv.gz           4xx count, 5xx count and the combined 5xx 4xx count (EQ2, EQ3)
  merged_results/hpc_combined_costs.csv        training / inference times and model sizes (EQ3)
  merged_results/ensemble_subsets_topk_mean_p99.7/   subset ensembles (ensemble figures)
  merged_results/graph_construction/graph_construction_times.csv   graph construction times (EQ3)
  likelihood_scores/                           anomaly scores of the time-series / anomaly-period figures
plus, inside the archive, RESULTS_README.md (what each file is for) and SHA256SUMS.

Not packed: the dataset (data/, from its own DOI, README §3; the time-series page needs it preprocessed with
src/run_preprocessing.py, no GPU), and trained models (trained_models_log1p/, too large).
"""
import argparse
import hashlib
import io
import os
import sys
import tarfile
import time

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (path relative to the project root, what it is for); a folder is packed whole
CONTENTS = [
    ('merged_results/hpc.csv.gz', 'every grid-search row (model, subset, window, imputation, scoring setting): '
                                  'main table, window and imputation figures'),
    ('merged_results/hpc_combined.csv.gz', 'runs on 4xx count, 5xx count and the combined 5xx 4xx count: '
                                           'feature-decomposition figure (EQ2), deployment cost (EQ3)'),
    ('merged_results/hpc_combined_costs.csv', 'training / inference times and model sizes of those runs (EQ3)'),
    ('merged_results/ensemble_subsets_topk_mean_p99.7', 'subset ensembles (src/ensemble_subsets.py --fixed-topk mean '
                                                        '--fixed-percentile 99.7): subset detections and ensemble figures'),
    ('merged_results/graph_construction/graph_construction_times.csv', 'graph construction times (EQ3)'),
    ('likelihood_scores', 'anomaly scores of GRU, ClouDens-A3T* and ClouDens-BigST-ctx* on 5xx count (w = 30, zero '
                          'imputation): time-series and anomaly-period figures'),
]

RESULTS_README = """# ClouDens: result files of the paper

Result files behind the tables and figures of "ClouDens" (IEEE TNSM), code at
https://github.com/doanthihoaithu/cloudens. Extract this archive in the root of a clone of the repository:

    tar -xzf cloudens_results.tar.gz

then open the results explorer (README §6.6, §9 step 6):

    streamlit run streamlit_result_visualization/results_explorer_app.py

## Files

{files}

## Settings of the paper

All results of the paper use the `per_node` score normalization (the error of every node scaled with the
median / IQR of its own errors on the anomaly-free training windows), top-k = mean over all nodes (`topk` empty)
and the 99.7th percentile as threshold; `global` rows / files are stored too but not used in the paper.
Data were scaled after log1p of the counts, with a chronological 80/20 train / validation split of the training
period. See README §9 of the repository for the explorer settings of each table and figure.

Not included: the dataset (https://doi.org/10.5281/zenodo.14062900; the time-series page also needs it
preprocessed with `python src/run_preprocessing.py`) and the trained models.

`SHA256SUMS` lists the checksum of every file: `sha256sum -c SHA256SUMS` after extraction.
"""


def collect(trim):
    """Files to pack ([relative path]), sorted, and the entries missing from CONTENTS."""
    files, missing = [], []
    for rel, _ in CONTENTS:
        path = os.path.join(PROJECT_ROOT, rel)
        if os.path.isfile(path):
            files.append(rel)
        elif os.path.isdir(path):
            for root, _, names in os.walk(path):
                files += [os.path.relpath(os.path.join(root, n), PROJECT_ROOT) for n in names]
        else:
            missing.append(rel)
    if trim:   # 'global' score files of likelihood_scores/: not used in the paper
        files = [f for f in files if not (f.startswith('likelihood_scores/') and '_global' in os.path.basename(f))]
    return sorted(files), missing


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def add_text(tar, name, text):
    data = text.encode()
    info = tarfile.TarInfo(name)
    info.size, info.mtime, info.mode = len(data), int(time.time()), 0o644
    tar.addfile(info, io.BytesIO(data))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0].strip())
    parser.add_argument('-o', '--output', default='cloudens_results.tar.gz', help='archive to write')
    parser.add_argument('--trim', action='store_true', help="leave out the 'global' score files of likelihood_scores/")
    parser.add_argument('--check', action='store_true', help='list the files and their total size, write nothing')
    args = parser.parse_args()

    files, missing = collect(args.trim)
    if missing:
        sys.exit('Missing (see README §9 for how each is made): ' + ', '.join(missing))
    sizes = {f: os.path.getsize(os.path.join(PROJECT_ROOT, f)) for f in files}
    print(f'{len(files)} files, {sum(sizes.values()) / 1e6:,.0f} MB')
    if args.check:
        for f in files:
            print(f'  {sizes[f] / 1e6:9.1f} MB  {f}')
        return

    sums = []
    with tarfile.open(args.output, 'w:gz', compresslevel=6) as tar:
        for f in files:
            path = os.path.join(PROJECT_ROOT, f)
            sums.append(f'{sha256(path)}  {f}')
            tar.add(path, arcname=f, recursive=False)
            print(f'  + {f}')
        listing = '\n'.join(f'- `{rel}`: {why}' for rel, why in CONTENTS)
        add_text(tar, 'RESULTS_README.md', RESULTS_README.format(files=listing))
        add_text(tar, 'SHA256SUMS', '\n'.join(sums) + '\n')
    print(f'-> {args.output} ({os.path.getsize(args.output) / 1e6:,.0f} MB)')


if __name__ == '__main__':
    main()
