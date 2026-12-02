"""
Recompute every number reported in the revised manuscript from the raw run outputs, so each claim can be traced.

Usage (repo root):  python masked_eval/verify_paper_numbers.py  > masked_eval/paper_numbers_check.txt
Reads masked_eval/results_sonnet55, results_sonnet5 (main, probe, audit, audit_nonum, equal, ablation, rolling,
reddit_random, subagents, baselines.csv) (baselines.csv includes the random walk with drift).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

E = Path(__file__).resolve().parent
RNG = np.random.default_rng(0)


def boot(x, n=10000):
    x = np.asarray(x, float)
    m = [x[RNG.integers(0, len(x), len(x))].mean() for _ in range(n)]
    return round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)


def dm(e1, e2, h=1):
    d = np.asarray(e1) - np.asarray(e2)
    n = len(d)
    v = np.var(d, ddof=0) / n
    s = d.mean() / np.sqrt(v)
    s *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)          # Harvey-Leybourne-Newbold
    return round(float(2 * stats.t.sf(abs(s), n - 1)), 4)


def load(d, f):
    p = E / d / f
    return pd.read_json(p, lines=True) if p.exists() else pd.DataFrame()


def main_agg(d):
    m = load(d, 'main.jsonl')
    m = m[m['drop'].isna() & ~m['equal'].astype(bool) & ~m['full_history'].astype(bool)]
    g = m.groupby(['inst', 'year']).agg(pred=('predicted', 'mean'), actual=('actual', 'first'), prev=('prev', 'first'),
                                        conf=('confidence', 'mean')).reset_index()
    g['ape'] = (g.pred - g.actual).abs() / g.actual * 100
    return m, g


out = {}
for d, name in [('results_sonnet55_v3', 'Sonnet 5.5'), ('results_sonnet5_v3', 'Sonnet 5')]:
    print(f'\n================ {name} ================')
    m, g = main_agg(d)
    print(f'[8.1/Abstract] N={len(g)} MAPE={g.ape.mean():.2f} CI={boot(g.ape)} median={g.ape.median():.2f}')
    runs = m.groupby('run').apply(lambda r: ((r.predicted - r.actual).abs() / r.actual * 100).mean())
    print(f'[8.1] run MAPEs {runs.round(3).tolist()}  SD={runs.std(ddof=0):.3f}')
    print('[Table 1] per institution (n, MAPE, median, best, worst):')
    for i, x in g.groupby('inst'):
        print(f'   {i:38s} {len(x):3d} {x.ape.mean():5.2f} {x.ape.median():5.2f} {x.ape.min():5.2f} {x.ape.max():6.2f}')
    print(f'   median < mean for {(g.groupby("inst").ape.median() < g.groupby("inst").ape.mean()).sum()} of 6 institutions')
    b = pd.read_csv(E / d / 'baselines.csv')
    x = g.merge(b, on=['inst', 'year'], suffixes=('', '_b'))
    print('[Table 1b] baseline MAPE CI | diff | DM p | Wilcoxon p | LLM better:')
    for k in ['rwfd', 'naive', 'arima', 'ets', 'prophet', 'drift']:
        e = x[f'{k}_ape']
        print(f'   {k:8s} {e.mean():5.2f} {boot(e)} {x.ape.mean() - e.mean():+.2f} {dm(x.ape, e)} '
              f'{stats.wilcoxon(x.ape, e).pvalue:.4f} {(x.ape < e).sum()}')
    print(f'   pairs where ARIMA/ETS/Prophet fall back to naive (<3 obs): {(b.n_hist < 3).sum()}; '
          f'one-step drift falls back (<2 obs): {(b.n_hist < 2).sum()}')
    # 6.3
    pr = load(d, 'probe.jsonl')
    u = pr[pr.delta == 0.0].copy()
    u['ape_u'] = (u.predicted - u.actual).abs() / u.actual * 100
    mu = g.merge(u[['inst', 'year', 'ape_u']], on=['inst', 'year'])
    print(f'[6.3] unmasked MAPE {mu.ape_u.mean():.2f} CI {boot(mu.ape_u)} vs masked {mu.ape.mean():.2f}; '
          f'Wilcoxon p {stats.wilcoxon(mu.ape, mu.ape_u).pvalue:.4f}; KS p {stats.ks_2samp(mu.ape, mu.ape_u).pvalue:.3f}')
    piv = pr.pivot_table(index=['inst', 'year'], columns='delta', values='predicted').dropna()
    for dl in (-0.1, 0.1):
        exp = piv[0.0] * (1 + dl)
        pull = (exp - piv[dl]) / (exp - piv[0.0])
        ratio = piv[dl] / piv[0.0] - 1
        print(f'[6.3] probe delta {dl:+.0%}: median pull {pull.median():+.3f}; median forecast change {ratio.median():+.3%}')
    au = []
    for rr in map(json.loads, open(E / d / 'prompts_log.jsonl')):
        if rr['stage'] != 'audit':
            continue
        t = rr['response']
        gi = re.search(r'"institution"\s*:\s*"([^"]+)"', t)
        gy = re.search(r'"target_year"\s*:\s*(\d{4})', t)
        inst, yr = rr['key'].split('|')
        if gi and gy:
            au.append((gi.group(1).lower() in inst.lower() or inst.lower() in gi.group(1).lower(), abs(int(gy.group(1)) - int(yr))))
    au = pd.DataFrame(au, columns=['ok', 'err'])
    print(f'[6.3] audit N={len(au)} institution {au.ok.mean():.3f} year exact {(au.err == 0).mean():.3f} '
          f'within1 {(au.err <= 1).mean():.3f}')
    an = load(d, 'audit_nonum.jsonl').dropna(subset=['guess_year'])
    print(f'[6.3] audit numbers removed N={len(an)} institution {an.inst_correct.mean():.3f} '
          f'year exact {an.year_correct.mean():.3f} within1 {(an.year_abs_err <= 1).mean():.3f}')
    # 8.3
    eq = load(d, 'equal.jsonl')
    m0 = m[m.run == 0].copy()          # per-run APE as logged (identical forecasts give exactly tied APEs)
    e = eq.merge(m0[['inst', 'year', 'ape']], on=['inst', 'year'], suffixes=('_eq', '_b'))
    print(f'[8.3] equal weights {e.ape_eq.mean():.2f} vs same run {e.ape_b.mean():.2f}; identical forecasts {(e.ape_eq == e.ape_b).sum()}/{len(e)}; '
          f'Wilcoxon p {stats.wilcoxon(e.ape_eq, e.ape_b).pvalue:.3f}')
    print(f'[8.3] forecaster confidence vs APE Spearman {stats.spearmanr(g.conf, g.ape)}')
    subs = load(d, 'subagents.jsonl')
    rows = []
    for r in subs.itertuples():
        inst, py = r.key.split('|')
        for o in r.outputs:
            rows.append(dict(inst=inst, year=int(py) + 1, agent=o['agent_name'], conf=float(o.get('confidence') or 0)))
    sc = pd.DataFrame(rows)
    sc = sc.merge(g[['inst', 'year', 'ape']], on=['inst', 'year'])
    print('[Table 3] mean sub-agent confidence over all forecasts; Spearman(conf, APE):')
    for a, x2 in sc.groupby('agent'):
        print(f'   {a:24s} {x2.conf.mean():.2f}  rho={stats.spearmanr(x2.conf, x2.ape)[0]:+.2f} p={stats.spearmanr(x2.conf, x2.ape)[1]:.2f}')
    ab = load(d, 'ablation.jsonl')
    b0 = m0[m0.year >= 2021]
    print(f'[8.3] ablation base MAPE (run 0, 2021-25) {b0.ape.mean():.2f}')
    for a, x2 in ab.groupby('drop'):
        y = x2.merge(b0[['inst', 'year', 'ape']], on=['inst', 'year'], suffixes=('_d', '_b'))
        dd = y.ape_d - y.ape_b
        print(f'   drop {a:22s} N={len(y)} dMAPE {dd.mean():+.2f} CI {boot(dd)}')
    # 8.2
    ro = load(d, 'rolling.jsonl')
    r2 = ro.groupby('year').agg(pred=('predicted', 'mean'), actual=('actual', 'first')).reset_index()
    r2['ape'] = (r2.pred - r2.actual).abs() / r2.actual * 100
    s2 = g[g.inst.str.contains('Dallas')].sort_values('year').reset_index(drop=True)
    r2 = r2.sort_values('year').reset_index(drop=True)
    print(f'[Table 2] rolling runs per year {ro.groupby("year").size().unique().tolist()}')
    for lab, z in [('rolling', r2.ape), ('single', s2.ape)]:
        print(f'   {lab:8s} MAPE {z.mean():.2f} median {z.median():.2f} SD {z.std(ddof=0):.2f} best {z.min():.2f} '
              f'worst {z.max():.2f} <3% {(z < 3).sum()}/17 <5% {(z < 5).sum()}/17')
    print(f'   single better in {(s2.ape < r2.ape).sum()}/17; Wilcoxon p {stats.wilcoxon(r2.ape, s2.ape).pvalue:.3f}; '
          f'rolling years >10%: {r2.year[r2.ape > 10].tolist()}')
    # 8.4
    rr = load(d, 'reddit_random.jsonl')
    pv = rr.pivot(index='year', columns='variant', values='sentiment')
    sk = rr.pivot(index='year', columns='variant', values='skepticism')
    print(f'[8.4] engagement sentiment range {pv.engagement.min()}..{pv.engagement.max()}; Spearman {stats.spearmanr(pv.engagement, pv.random)}; '
          f'same sign {(np.sign(pv.engagement) == np.sign(pv.random)).sum()}/17; scepticism agree {(sk.engagement == sk.random).sum()}/17; '
          f'disagreeing years engagement/random {list(zip(sk.engagement[sk.engagement != sk.random], sk.random[sk.engagement != sk.random]))}')
    out[name] = g

# model comparison
a, b = out['Sonnet 5.5'], out['Sonnet 5']
x = a.merge(b, on=['inst', 'year'], suffixes=('_55', '_5'))
print('\n================ Sonnet 5.5 vs Sonnet 5 ================')
print(f'diff {x.ape_55.mean() - x.ape_5.mean():+.2f} CI {boot(x.ape_55 - x.ape_5)} DM p {dm(x.ape_55, x.ape_5)} '
      f'Wilcoxon p {stats.wilcoxon(x.ape_55, x.ape_5).pvalue:.3f}')
g55, g5 = x.pred_55 / x.prev_55 - 1, x.pred_5 / x.prev_5 - 1
print(f'correlation of predicted growth rates {np.corrcoef(g55, g5)[0, 1]:.2f}; of predicted levels {np.corrcoef(x.pred_55, x.pred_5)[0, 1]:.4f}')

# figure captions: actual growth and forecasts in the largest-error years
print('\n================ Figure captions / Discussion ================')
for inst, yrs in [('University of Texas at Dallas', [2016, 2020]), ('Texas A&M University', [2016]), ('University of Houston', [2016])]:
    for y in yrs:
        r = a[(a.inst == inst) & (a.year == y)].iloc[0]
        print(f'{inst} {y}: actual growth {r.actual / r.prev - 1:+.1%}, forecast growth {r.pred / r.prev - 1:+.1%}, APE {r.ape:.2f}')
