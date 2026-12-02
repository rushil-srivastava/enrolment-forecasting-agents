#!/usr/bin/env python3
"""Cross-model summary for the revision: Sonnet 5 vs Sonnet 5.5 (same corrected inputs).
Unmasked condition = probe stage with delta 0 (same sub-agent outputs, real name/year/headcount).
Writes masked_eval/model_comparison.json and per_year_errors_models.csv."""
import json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / 'masked_eval'
RNG = np.random.default_rng(20261201)
MODELS = {'Sonnet 5': 'results_sonnet5_v3', 'Sonnet 5.5': 'results_sonnet55_v3'}
for _n, _d in []:   # Opus runs dropped (output-format failures)
    if (Path(__file__).resolve().parent / _d / 'main.jsonl').exists():
        MODELS[_n] = _d


def load(d, f):
    p = E / d / f
    return pd.DataFrame([json.loads(l) for l in open(p)]) if p.exists() else pd.DataFrame()


def ci(x, n=10000):
    x = np.asarray(x, float)
    m = RNG.choice(x, (n, len(x))).mean(1)
    return [round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


def dm(e1, e2, h=1):
    d = np.asarray(e1) - np.asarray(e2); n = len(d)
    v = ((d - d.mean()) ** 2).mean() / n
    s = d.mean() / np.sqrt(v) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return round(float(s), 2), round(float(2 * stats.t.sf(abs(s), df=n - 1)), 4)


base = pd.read_csv(E / 'results_sonnet55_v3' / 'baselines.csv')   # baselines on the corrected THECB series
out, per = {}, []
for name, d in MODELS.items():
    m = load(d, 'main.jsonl')
    m = m[(m['drop'].isna()) | (m['drop'] == '')] if 'drop' in m else m
    agg = m.groupby(['inst', 'year']).agg(pred=('predicted', 'mean'), actual=('actual', 'first'), prev=('prev', 'first'),
                                          conf=('confidence', 'mean')).reset_index()
    agg['ape'] = (agg.pred - agg.actual).abs() / agg.actual * 100
    agg['model'] = name
    per.append(agg)
    r = {'N': len(agg), 'masked_mape': round(agg.ape.mean(), 2), 'masked_ci': ci(agg.ape),
         'masked_median': round(agg.ape.median(), 2),
         'run_sd_of_mape': round(float(m.groupby('run')['ape'].mean().std()), 3),
         'by_inst': agg.groupby('inst')['ape'].mean().round(2).to_dict()}
    mb = agg.merge(base, on=['inst', 'year'])
    r['vs_baselines'] = {}
    for b in ['naive', 'drift', 'rwfd', 'arima', 'ets', 'prophet']:
        s, p = dm(mb.ape, mb[f'{b}_ape'])
        r['vs_baselines'][b] = {'baseline_mape': round(mb[f'{b}_ape'].mean(), 2),
                                'diff': round(float((mb.ape - mb[f'{b}_ape']).mean()), 2), 'dm': s, 'dm_p': p,
                                'wilcoxon_p': round(float(stats.wilcoxon(mb.ape, mb[f'{b}_ape']).pvalue), 4),
                                'llm_wins': int((mb.ape < mb[f'{b}_ape']).sum()), 'n': len(mb)}
    # unmasked = probe delta 0
    pr = load(d, 'probe.jsonl')
    u = pr[pr.delta == 0.0].copy()
    u['ape_u'] = (u.predicted - u.actual).abs() / u.actual * 100
    mu = agg.merge(u[['inst', 'year', 'ape_u']], on=['inst', 'year'])
    r['unmasked'] = {'N': len(mu), 'unmasked_mape': round(mu.ape_u.mean(), 2), 'unmasked_ci': ci(mu.ape_u),
                     'masked_mape_same_pairs': round(mu.ape.mean(), 2),
                     'gap': round(float((mu.ape - mu.ape_u).mean()), 2),
                     'wilcoxon_p': round(float(stats.wilcoxon(mu.ape, mu.ape_u).pvalue), 4),
                     'ks': [round(float(v), 4) for v in stats.ks_2samp(mu.ape, mu.ape_u)]}
    piv = pr.pivot_table(index=['inst', 'year'], columns='delta', values='predicted').dropna()
    pa = pr.drop_duplicates(['inst', 'year']).set_index(['inst', 'year'])
    r['probe_pull'] = {}
    for dl in (-0.1, 0.1):
        r0 = piv[0.0] / pa.loc[piv.index, 'prev']
        exp = pa.loc[piv.index, 'prev'] * (1 + dl) * r0
        pull = (exp - piv[dl]) / (exp - piv[0.0])
        r['probe_pull'][str(dl)] = {'median': round(float(pull.median()), 3), 'N': int(len(pull))}
    # audit (recover answers from slightly malformed JSON)
    au = []
    for rr in map(json.loads, open(E / d / 'prompts_log.jsonl')):
        if rr['stage'] != 'audit':
            continue
        t = rr['response']
        gi = re.search(r'"institution"\s*:\s*"([^"]+)"', t); gy = re.search(r'"target_year"\s*:\s*(\d{4})', t)
        inst, yr = rr['key'].split('|')
        if gi and gy:
            au.append({'inst_ok': gi.group(1).lower() in inst.lower() or inst.lower() in gi.group(1).lower(),
                       'year_err': abs(int(gy.group(1)) - int(yr))})
    au = pd.DataFrame(au)
    r['audit'] = {'N': len(au), 'inst_acc': round(au.inst_ok.mean(), 3), 'year_exact': round((au.year_err == 0).mean(), 3),
                  'year_within1': round((au.year_err <= 1).mean(), 3), 'year_mae': round(au.year_err.mean(), 2)}
    eq = load(d, 'equal.jsonl')
    m0 = m[m.run == 0][['inst', 'year', 'ape']]
    e = eq.merge(m0, on=['inst', 'year'], suffixes=('_eq', '_b'))
    r['equal_weight'] = {'N': len(e), 'mape_equal': round(e.ape_eq.mean(), 2), 'mape_run0': round(e.ape_b.mean(), 2),
                         'wilcoxon_p': round(float(stats.wilcoxon(e.ape_eq, e.ape_b).pvalue), 4)}
    ab = load(d, 'ablation.jsonl')
    b0 = m0[m0.year >= 2021]
    r['ablation'] = {}
    for ag, g in ab.groupby('drop'):
        x = g.merge(b0, on=['inst', 'year'], suffixes=('_d', '_b'))
        dd = x.ape_d - x.ape_b
        r['ablation'][ag] = {'N': len(x), 'dMAPE': round(float(dd.mean()), 2), 'ci': ci(dd)}
    r['ablation_base_mape_2021_25'] = round(float(b0.ape.mean()), 2)
    ro = load(d, 'rolling.jsonl')
    g = ro.groupby('year').agg(pred=('predicted', 'mean'), actual=('actual', 'first')).reset_index()
    g['ape'] = (g.pred - g.actual).abs() / g.actual * 100
    utd = agg[agg.inst.str.contains('Dallas')]
    r['rolling_utd'] = {'N': len(g), 'rolling_mape': round(g.ape.mean(), 2), 'single_year_mape_utd': round(utd.ape.mean(), 2),
                        'wilcoxon_p': round(float(stats.wilcoxon(g.sort_values('year').ape.values,
                                                                  utd.sort_values('year').ape.values).pvalue), 4)}
    r['conf_vs_error_spearman'] = [round(float(v), 3) for v in stats.spearmanr(agg.conf, agg.ape)]
    an = load(d, 'audit_nonum.jsonl')
    if len(an):
        an = an.dropna(subset=['guess_year'])
        r['audit_numbers_removed'] = {'N': len(an), 'inst_acc': round(float(an.inst_correct.mean()), 3),
                                      'year_exact': round(float(an.year_correct.mean()), 3),
                                      'year_within1': round(float((an.year_abs_err <= 1).mean()), 3),
                                      'year_mae': round(float(an.year_abs_err.mean()), 2)}
    rr = load(d, 'reddit_random.jsonl')
    if len(rr):
        pv = rr.pivot_table(index='year', columns='variant', values='sentiment').dropna()
        sk = rr.pivot(index='year', columns='variant', values='skepticism').dropna()
        r['reddit_random_sample'] = {
            'years': len(pv), 'sentiment_spearman': [round(float(v), 3) for v in stats.spearmanr(pv['engagement'], pv['random'])],
            'same_sign_years': int((np.sign(pv['engagement']) == np.sign(pv['random'])).sum()),
            'mean_abs_diff': round(float((pv['engagement'] - pv['random']).abs().mean()), 3),
            'skepticism_agree_years': int((sk['engagement'] == sk['random']).sum()), 'skepticism_years': len(sk)}
    out[name] = r

# pairwise model comparisons
names = list(MODELS)
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        x = per[i].merge(per[j], on=['inst', 'year'], suffixes=('_a', '_b'))
        s_, p_ = dm(x.ape_b, x.ape_a)
        out[f'{names[j]} vs {names[i]}'] = {'N': len(x), 'mape_a': round(x.ape_a.mean(), 2), 'mape_b': round(x.ape_b.mean(), 2),
                                            'diff_b_minus_a': round(float((x.ape_b - x.ape_a).mean()), 2),
                                            'diff_ci': ci(x.ape_b - x.ape_a), 'dm': s_, 'dm_p': p_,
                                            'wilcoxon_p': round(float(stats.wilcoxon(x.ape_b, x.ape_a).pvalue), 4)}
a, b = per[0], per[1]
mm = a.merge(b, on=['inst', 'year'], suffixes=('_5', '_55'))
s, p = dm(mm.ape_55, mm.ape_5)
out['Sonnet 5.5 vs Sonnet 5'] = {'N': len(mm), 'mape_5': round(mm.ape_5.mean(), 2), 'mape_55': round(mm.ape_55.mean(), 2),
                                 'diff': round(float((mm.ape_55 - mm.ape_5).mean()), 2), 'diff_ci': ci(mm.ape_55 - mm.ape_5),
                                 'dm': s, 'dm_p': p, 'wilcoxon_p': round(float(stats.wilcoxon(mm.ape_55, mm.ape_5).pvalue), 4),
                                 'sonnet55_wins': int((mm.ape_55 < mm.ape_5).sum()), 'ties': int((mm.ape_55 == mm.ape_5).sum()),
                                 'pred_corr': round(float(np.corrcoef(mm.pred_5, mm.pred_55)[0, 1]), 4)}
out['baselines'] = {b: {'mape': round(base[f'{b}_ape'].mean(), 2), 'ci': ci(base[f'{b}_ape'])}
                    for b in ['naive', 'drift', 'rwfd', 'arima', 'ets', 'prophet']}
pd.concat(per).merge(base, on=['inst', 'year']).to_csv(E / 'per_year_errors_models.csv', index=False)
json.dump(out, open(E / 'model_comparison.json', 'w'), indent=2)
print(json.dumps(out, indent=1))
