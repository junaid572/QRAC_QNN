"""Per-epoch mean and sample standard deviation over the runs of each setting, as plotted
in the training-curve figures.

usage: python aggregate.py [results/runs] [results/aggregated]
Writes <setting>_aggregated_metrics.csv (tab separated: epoch, loss_mean, loss_std,
acc_mean, acc_std, val_loss_mean, val_loss_std, val_acc_mean, val_acc_std).
"""
import glob, os, sys
import pandas as pd

runs = sys.argv[1] if len(sys.argv) > 1 else os.path.join('results', 'runs')
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join('results', 'aggregated')
AGG = dict(loss_mean=('loss', 'mean'), loss_std=('loss', 'std'),
           acc_mean=('accuracy', 'mean'), acc_std=('accuracy', 'std'),
           val_loss_mean=('val_loss', 'mean'), val_loss_std=('val_loss', 'std'),
           val_acc_mean=('val_accuracy', 'mean'), val_acc_std=('val_accuracy', 'std'))

os.makedirs(out, exist_ok=True)
for s in ['qrac_12', 'EC_12', 'qrac_9', 'EC_9', 'sum_12', 'sum_9']:
    files = sorted(glob.glob(os.path.join(runs, s, 'seed*', 'history.csv')))
    if not files:
        print(f'{s}: no runs'); continue
    dfs = [pd.read_csv(f)[['epoch', 'loss', 'accuracy', 'val_loss', 'val_accuracy']] for f in files]
    agg = pd.concat(dfs, ignore_index=True).groupby('epoch').agg(**AGG)
    agg.to_csv(os.path.join(out, f'{s}_aggregated_metrics.csv'), sep='\t')
    print(f'{s}: {len(files)} runs -> {s}_aggregated_metrics.csv')
