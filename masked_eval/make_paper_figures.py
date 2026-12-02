"""
Regenerate manuscript Figures 10-16 from the final masked runs.

  Figures 10-13 : per-institution single-year predictions (layout of the original figures)
  Figure 14     : UT Dallas rolling vs single-year  -> rolling_predictions/src/compare_rolling_vs_single_year.py
  Figures 15-16 : UT Dallas rolling predictions and error analysis -> rolling_predictions/src/plot_predictions.py

The two existing plotting scripts are reused unchanged: they are copied into a scratch tree whose
outputs/ folder is filled with the new results in the CSV/JSON formats those scripts read.

Usage (from the repo root):
    python masked_eval/make_paper_figures.py [results_folder]      # default masked_eval/results_sonnet55
"""
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'masked_eval' / 'results_sonnet55_v3'
OUT = ROOT / 'masked_eval' / 'paper_figures'
TREE = OUT / '_tree'
MODEL = 'Claude Sonnet 5.5' if '55' in RES.name else ('Claude Sonnet 5' if 'sonnet5' in RES.name else RES.name)
UTD = 'University of Texas at Dallas'


def load(name):
    return [json.loads(l) for l in open(RES / name) if l.strip()]


def mean_preds(rows):
    """Average the predicted enrolment over repeated runs, per institution-year."""
    g = defaultdict(list)
    meta = {}
    for r in rows:
        k = (r['inst'], r['year'])
        g[k].append(r['predicted'])
        meta[k] = r
    out = []
    for k, v in sorted(g.items()):
        r = meta[k]
        pred = float(np.mean(v))
        conf = float(np.mean([x['confidence'] for x in rows if (x['inst'], x['year']) == k]))
        out.append(dict(inst=k[0], year=k[1], prev=r['prev'], actual=r['actual'], predicted=pred,
                        error=pred - r['actual'], error_pct=(pred - r['actual']) / r['actual'] * 100,
                        abs_error_pct=abs(pred - r['actual']) / r['actual'] * 100, confidence=conf,
                        n_runs=len(v)))
    return pd.DataFrame(out)


main = [r for r in load('main.jsonl') if r.get('drop') in (None, '') and not r.get('equal') and not r.get('full_history')]
single = mean_preds(main)
rolling = mean_preds([r for r in load('rolling.jsonl') if r.get('full_history')])

# ---- consistency check against the per-year table used in the paper
pye = pd.read_csv(RES / 'per_year_errors.csv')
chk = single.merge(pye[['inst', 'year', 'ape']], on=['inst', 'year'])
assert np.allclose(chk['abs_error_pct'], chk['ape'], atol=1e-6), 'per-year errors do not match'
print(f'Pooled MAPE {single.abs_error_pct.mean():.2f}% ({len(single)} forecasts)')
for inst, d in single.groupby('inst'):
    print(f'  {inst:40s} {d.abs_error_pct.mean():.2f}%')
print(f'UTD rolling {rolling.abs_error_pct.mean():.2f}%  single {single[single.inst == UTD].abs_error_pct.mean():.2f}%')

OUT.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------- Figures 10-13
def institution_figure(inst, path):
    d = single[single.inst == inst].sort_values('year').reset_index(drop=True)
    e = d.abs_error_pct
    mape, med = e.mean(), e.median()
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(f'{inst}: Agent-based Single-Year Predictions', fontsize=16, fontweight='bold')

    ax = axes[0, 0]
    ax.plot(d.year, d.actual, 'o-', color='blue', lw=2.5, ms=8, label='Actual')
    ax.plot(d.year, d.predicted, 's--', color='red', lw=1.5, ms=6, alpha=0.7,
            label=f'Agent Predictions (MAPE: {mape:.2f}%)')
    ax.fill_between(d.year, d.actual, d.predicted, alpha=0.2)
    ax.set_title('Enrollment Predictions vs Actual', fontsize=14)
    ax.set_xlabel('Year', fontsize=12); ax.set_ylabel('Enrollment', fontsize=12)
    ax.legend(loc='upper left'); ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    colors = ['green' if x < 3 else 'orange' if x < 5 else 'red' for x in e]
    ax.bar(d.year, e, color=colors, alpha=0.7)
    ax.axhline(3, color='green', ls='--', alpha=0.5, label='3% threshold')
    ax.axhline(5, color='orange', ls='--', alpha=0.5, label='5% threshold')
    ax.set_title('Prediction Errors by Year', fontsize=14)
    ax.set_xlabel('Year', fontsize=12); ax.set_ylabel('Absolute Error (%)', fontsize=12)
    ax.legend(); ax.grid(True, alpha=0.3, axis='y')
    ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))

    ax = axes[1, 0]
    ax.hist(e, bins=min(10, len(e)), color='skyblue', edgecolor='black', alpha=0.7)
    ax.axvline(mape, color='red', ls='--', label=f'Mean: {mape:.2f}%')
    ax.axvline(med, color='green', ls='--', label=f'Median: {med:.2f}%')
    ax.set_title('Error Distribution', fontsize=14)
    ax.set_xlabel('Error (%)', fontsize=12); ax.set_ylabel('Frequency', fontsize=12)
    ax.legend(); ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    ax.axis('off')
    txt = (f'Summary Statistics\n\n'
           f'Total Predictions: {len(d)}\n'
           f'Years Predicted: {d.year.min()} - {d.year.max()}\n\n'
           f'Mean Absolute Percentage Error (MAPE): {mape:.2f}%\n'
           f'Median Error: {med:.2f}%\n'
           f'Best Prediction Error: {e.min():.2f}%\n'
           f'Worst Prediction Error: {e.max():.2f}%\n\n'
           f'Method: Agent-based Single-Year Lookback\n'
           f'Model: {MODEL}, mean of {int(d.n_runs.max())} runs\n'
           f'Each prediction uses ONLY the previous year\'s data\n'
           f'All prompts masked (institution, years, enrolment)')
    ax.text(0.1, 0.5, txt, fontsize=13, va='center',
            bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.5))
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('saved', path.name)


for n, inst in [(10, 'Texas A&M University'), (11, 'University of Houston'),
                (12, 'University of North Texas'), (13, 'University of Texas at Austin')]:
    institution_figure(inst, OUT / f'fig{n}_{inst.replace(" ", "_").replace("&", "")}.png')

# ---------------------------------------------------------------- scratch tree for existing scripts
(TREE / 'src').mkdir(parents=True, exist_ok=True)   # files are overwritten in place
for f in ['compare_rolling_vs_single_year.py', 'plot_predictions.py']:
    shutil.copy(ROOT / 'rolling_predictions' / 'src' / f, TREE / 'src' / f)
# Label fixes in the scratch copy only: in these runs the rolling forecasts also come from the agent
# system (full masked history), not from a mathematical model; and the emoji does not render.
c = TREE / 'src' / 'compare_rolling_vs_single_year.py'
t = c.read_text(encoding='utf-8')
t = t.replace('Mathematical Rolling (Cumulative Data)', 'Agent-based Rolling (Cumulative History)')
t = ''.join(ch for ch in t if ord(ch) < 0x2600 or ord(ch) > 0x1FAFF)
c.write_text(t, encoding='utf-8')
sys.path.insert(0, str(TREE / 'src'))

u = single[single.inst == UTD].sort_values('year')
r = rolling[rolling.inst == UTD].sort_values('year').copy()
r['training_years'] = range(1, len(r) + 1)
rdir = TREE / 'outputs' / 'University_of_Texas_at_Dallas'
sdir = TREE / 'outputs' / 'agent_single_year_University_of_Texas_at_Dallas'
rdir.mkdir(parents=True, exist_ok=True); sdir.mkdir(parents=True, exist_ok=True)
r.assign(predicted=r.predicted.round().astype(int), error=r.error.round().astype(int))[
    ['year', 'predicted', 'actual', 'error', 'error_pct', 'abs_error_pct', 'training_years']
].to_csv(rdir / 'predictions.csv', index=False)
u.assign(predicted=u.predicted.round().astype(int), error=u.error.round().astype(int),
         prev_year_enrollment=u.prev, abs_error=u.error.abs().round().astype(int))[
    ['year', 'predicted', 'confidence', 'prev_year_enrollment', 'actual', 'error', 'error_pct', 'abs_error', 'abs_error_pct']
].to_csv(sdir / 'predictions.csv', index=False)

# ---------------------------------------------------------------- Figure 14
import compare_rolling_vs_single_year as crs  # noqa: E402
plt.show = lambda *a, **k: None
crs.create_comparison_visualization(UTD)
src14 = TREE / 'outputs' / 'University_of_Texas_at_Dallas_rolling_vs_single_comparison.png'
shutil.copy(src14, OUT / 'fig14_UTD_rolling_vs_single.png')
print('saved fig14_UTD_rolling_vs_single.png')

# ---------------------------------------------------------------- Figures 15-16
preds = {'predictions': [dict(year=int(x.year), predicted_enrollment=int(round(x.predicted)),
                              actual_enrollment=int(x.actual), confidence=float(x.confidence),
                              error=float(x.error), error_percentage=float(x.error_pct),
                              training_size=int(x.training_years)) for x in r.itertuples()]}
pj = TREE / 'prediction_results.json'
pj.write_text(json.dumps(preds, indent=1))
enr = pd.DataFrame({'year': [int(r.year.min()) - 1] + r.year.astype(int).tolist(),
                    'actual_enrollment': [int(r.prev.iloc[0])] + r.actual.astype(int).tolist()})
ec = TREE / 'enrollment.csv'
enr.to_csv(ec, index=False)
import plot_predictions as pp  # noqa: E402
pp.plt.show = lambda *a, **k: None
v = pp.PredictionVisualizer(str(pj), str(ec))
v.plot_predictions_vs_actual(str(OUT / 'fig15_UTD_rolling_predictions.png'))
v.plot_error_analysis(str(OUT / 'fig16_UTD_error_analysis.png'))
print('done ->', OUT)

# ---------------------------------------------------------------- Figures 8-9: contamination tests (both models)
import json, re
RES5 = ROOT / 'masked_eval' / 'results_sonnet5_v3'
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
for ax, (lab, d) in zip(axes, [('Claude Sonnet 5.5', RES), ('Claude Sonnet 5', RES5)]):
    pr = pd.read_json(d / 'probe.jsonl', lines=True)
    piv = pr.pivot_table(index=['inst', 'year'], columns='delta', values='predicted').dropna()
    for dl, col in [(-0.1, '#1f77b4'), (0.1, '#d62728')]:
        ch = (piv[dl] / piv[0.0] - 1) * 100
        ax.hist(ch, bins=np.arange(-14, 14.5, 0.5), color=col, alpha=0.75,
                label=f'Prior {dl:+.0%}: median change {ch.median():+.1f}%')
    ax.axvline(-10, ls='--', color='#1f77b4'); ax.axvline(10, ls='--', color='#d62728')
    ax.axvline(0, ls=':', color='black', label='0% = forecast unchanged (recall of the true value)')
    ax.set_title(f'{lab}: incorrect-prior probe ({len(piv)} forecasts)', fontsize=12)
    ax.set_xlabel('Change in unmasked forecast vs. forecast with the correct prior (%)')
    ax.legend(fontsize=9, loc='upper center'); ax.grid(alpha=0.3)
axes[0].set_ylabel('Number of forecasts')
plt.tight_layout(); plt.savefig(OUT / 'fig8_incorrect_prior_probe.png', dpi=200, bbox_inches='tight'); plt.close()
print('saved fig8')

fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 5.5))
for lab, d, mk, col in [('Claude Sonnet 5.5', RES, 'o', '#7b2ca3'), ('Claude Sonnet 5', RES5, 's', '#b9770e')]:
    _, gm = main_agg_dir = None, None
    m = pd.read_json(d / 'main.jsonl', lines=True)
    m = m[m['drop'].isna() & ~m['equal'].astype(bool) & ~m['full_history'].astype(bool)]
    g = m.groupby(['inst', 'year']).agg(pred=('predicted', 'mean'), actual=('actual', 'first')).reset_index()
    g['ape'] = (g.pred - g.actual).abs() / g.actual * 100
    pr = pd.read_json(d / 'probe.jsonl', lines=True)
    u = pr[pr.delta == 0.0].copy(); u['ape_u'] = (u.predicted - u.actual).abs() / u.actual * 100
    x = g.merge(u[['inst', 'year', 'ape_u']], on=['inst', 'year'])
    a1.scatter(x.ape_u, x.ape, marker=mk, s=28, alpha=0.6, color=col,
               label=f'{lab}: unmasked {x.ape_u.mean():.2f}% vs masked {x.ape.mean():.2f}%')
lim = 14
a1.plot([0, lim], [0, lim], 'k--', lw=1); a1.set_xlim(0, lim); a1.set_ylim(0, lim)
a1.set_xlabel('Absolute % error, unmasked prompt'); a1.set_ylabel('Absolute % error, masked prompt')
a1.set_title('Masked vs. unmasked forecasts (same 102 targets)', fontsize=12); a1.legend(fontsize=9); a1.grid(alpha=0.3)

def audit_rates(d):
    au = []
    for rr in map(json.loads, open(d / 'prompts_log.jsonl')):
        if rr['stage'] != 'audit':
            continue
        gi = re.search(r'"institution"\s*:\s*"([^"]+)"', rr['response']); gy = re.search(r'"target_year"\s*:\s*(\d{4})', rr['response'])
        inst, yr = rr['key'].split('|')
        if gi and gy:
            au.append((gi.group(1).lower() in inst.lower() or inst.lower() in gi.group(1).lower(), abs(int(gy.group(1)) - int(yr))))
    au = pd.DataFrame(au, columns=['ok', 'err'])
    an = pd.read_json(d / 'audit_nonum.jsonl', lines=True).dropna(subset=['guess_year'])
    return [au.ok.mean(), (au.err == 0).mean(), an.year_correct.mean()]

labels = ['Institution', 'Exact year', 'Exact year,\nnumbers removed']
w = 0.36
for k, (lab, d, col) in enumerate([('Claude Sonnet 5.5', RES, '#7b2ca3'), ('Claude Sonnet 5', RES5, '#b9770e')]):
    r = audit_rates(d)
    xs = np.arange(3) + (k - 0.5) * w
    a2.bar(xs, [v * 100 for v in r], w, color=col, alpha=0.8, label=lab)
    for xx, v in zip(xs, r):
        a2.text(xx, v * 100 + 1, f'{v*100:.0f}%', ha='center', fontsize=9)
a2.hlines(100 / 6, -0.5, 0.5, colors='k', linestyles='--'); a2.text(-0.62, 100 / 6 - 3.0, 'chance 16.7%', fontsize=9)
a2.hlines(100 / 17, 0.5, 2.5, colors='k', linestyles=':'); a2.text(1.55, 100 / 17 + 1.5, 'chance 5.9%', fontsize=9)
a2.set_xticks(range(3)); a2.set_xticklabels(labels); a2.set_ylabel('Correct identifications (%)'); a2.set_ylim(0, 55)
a2.set_title('Re-identification audit on masked prompts (102 per model)', fontsize=12); a2.legend(fontsize=9); a2.grid(alpha=0.3, axis='y')
plt.tight_layout(); plt.savefig(OUT / 'fig9_masking_validation.png', dpi=200, bbox_inches='tight'); plt.close()
print('saved fig9')

