#!/usr/bin/env python3
"""Baselines + statistics for the R1 revision. Reads masked_eval/results/*.jsonl and writes masked_eval/results/summary.json
and per-year / summary CSVs. Baselines need no API calls."""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

warnings.filterwarnings('ignore')
ROOT = Path(__file__).resolve().parent.parent
_out_name = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == '--out'), 'results')
OUT = ROOT / 'masked_eval' / _out_name
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'masked_eval'))
RNG = np.random.default_rng(20261130)


def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    m = RNG.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def dm_test(e1, e2, h=1):
    """Diebold-Mariano on loss differential d = e1 - e2 (absolute % errors), HLN small-sample correction."""
    d = np.asarray(e1) - np.asarray(e2)
    n = len(d)
    dbar = d.mean()
    gamma0 = ((d - dbar) ** 2).mean()
    var = gamma0 / n
    dm = dbar / np.sqrt(var)
    hln = dm * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(hln), df=n - 1)
    return float(hln), float(p)


# ------------------------------------------------------------- baselines
def baselines():
    import run_masked as R
    pairs = R.all_pairs()
    rows = []
    for p in pairs:
        hist = [v for _, v in p['history']]
        y, prev = p['actual'], p['prev']
        b = {'naive': prev}
        b['drift'] = prev * (prev / hist[-2]) if len(hist) >= 2 else np.nan
        # random walk with drift (Hyndman rwf with drift): extend the average annual change over all prior years
        b['rwfd'] = prev + (prev - hist[0]) / (len(hist) - 1) if len(hist) >= 2 else np.nan
        # ARIMA / ETS / Prophet need >= 3 points
        if len(hist) >= 3:
            from statsmodels.tsa.arima.model import ARIMA
            from statsmodels.tsa.holtwinters import ExponentialSmoothing
            s = np.log(np.asarray(hist, float))
            best = None
            for order in [(0, 1, 0), (1, 1, 0), (0, 1, 1), (1, 1, 1)]:
                for trend in (['n', 't'] if order[1] else ['c']):
                    try:
                        m = ARIMA(s, order=order, trend=trend).fit()
                        if best is None or m.aicc < best[0]:
                            best = (m.aicc, m)
                    except Exception:
                        pass
            b['arima'] = float(np.exp(best[1].forecast(1)[0])) if best else np.nan
            try:
                e = ExponentialSmoothing(np.asarray(hist, float), trend='add', damped_trend=True).fit()
                b['ets'] = float(e.forecast(1)[0])
            except Exception:
                b['ets'] = np.nan
            try:
                from prophet import Prophet
                import logging
                logging.getLogger('cmdstanpy').setLevel(logging.ERROR)
                df = pd.DataFrame({'ds': pd.to_datetime([f'{yy}-09-01' for yy, _ in p['history']]), 'y': hist})
                m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False,
                            changepoint_prior_scale=0.05)
                m.fit(df)
                b['prophet'] = float(m.predict(pd.DataFrame({'ds': [pd.Timestamp(f"{p['year']}-09-01")]}))['yhat'][0])
            except Exception:
                b['prophet'] = np.nan
        else:
            b['arima'] = b['ets'] = b['prophet'] = np.nan
        # fallback rule: where a model cannot be fit (<3 obs), use naive (documented)
        for k in ['drift', 'rwfd', 'arima', 'ets', 'prophet']:
            if not np.isfinite(b[k]):
                b[k] = prev
        r = dict(inst=p['inst'], year=p['year'], actual=y, prev=prev, n_hist=len(hist))
        for k, v in b.items():
            r[f'{k}_pred'] = v
            r[f'{k}_ape'] = abs(v - y) / y * 100
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / 'baselines.csv', index=False)
    return df


def load(name):
    f = OUT / name
    return pd.DataFrame([json.loads(l) for l in open(f)]) if f.exists() else pd.DataFrame()


def main():
    base = baselines() if not (OUT / 'baselines.csv').exists() or '--rebase' in sys.argv else pd.read_csv(OUT / 'baselines.csv')
    S = {'N_pairs': len(base)}
    for k in ['naive', 'drift', 'rwfd', 'arima', 'ets', 'prophet']:
        S[f'{k}_mape'] = base[f'{k}_ape'].mean()
        S[f'{k}_ci'] = boot_ci(base[f'{k}_ape'])

    # original unmasked runs (from the existing paper outputs)
    orig = []
    for f in (ROOT / 'rolling_predictions' / 'outputs').glob('agent_single_year_*/predictions.csv'):
        d = pd.read_csv(f)
        d['inst'] = f.parent.name.replace('agent_single_year_', '').replace('_', ' ')
        orig.append(d[['inst', 'year', 'predicted', 'actual', 'abs_error_pct']])
    if orig:   # outputs of the originally submitted (pre-revision) runs; not part of this release
        orig = pd.concat(orig)
        S['unmasked_original_mape'] = orig['abs_error_pct'].mean()
        S['unmasked_original_ci'] = boot_ci(orig['abs_error_pct'])
        S['unmasked_original_mean_of_inst_mapes'] = orig.groupby('inst')['abs_error_pct'].mean().mean()

    main = load('main.jsonl')
    if len(main):
        main = main[main['drop'].isna() | (main['drop'] == '')] if 'drop' in main else main
        agg = main.groupby(['inst', 'year']).agg(pred=('predicted', 'mean'), actual=('actual', 'first'),
                                                  run_sd=('ape', 'std'), n_runs=('run', 'count')).reset_index()
        agg['ape'] = (agg['pred'] - agg['actual']).abs() / agg['actual'] * 100
        S['masked_N'] = len(agg)
        S['masked_mape'] = agg['ape'].mean()
        S['masked_ci'] = boot_ci(agg['ape'])
        S['masked_median'] = agg['ape'].median()
        per_run = main.groupby('run')['ape'].mean()
        S['masked_mape_by_run'] = per_run.to_dict()
        S['masked_run_sd_of_mape'] = float(per_run.std())
        S['masked_by_inst'] = agg.groupby('inst')['ape'].agg(['count', 'mean', 'median', 'min', 'max']).round(2).to_dict('index')
        m = agg.merge(base, on=['inst', 'year'], suffixes=('', '_b'))
        tests = {}
        for k in ['naive', 'drift', 'rwfd', 'arima', 'ets', 'prophet']:
            dm, p = dm_test(m['ape'], m[f'{k}_ape'])
            w = stats.wilcoxon(m['ape'], m[f'{k}_ape'])
            tests[k] = dict(diff=float((m['ape'] - m[f'{k}_ape']).mean()), dm=dm, dm_p=p, wilcoxon_p=float(w.pvalue),
                            llm_better=int((m['ape'] < m[f'{k}_ape']).sum()), n=len(m))
        S['tests_vs_baselines'] = tests
        mo = agg.merge(orig, on=['inst', 'year'], suffixes=('_m', '_u')) if isinstance(orig, pd.DataFrame) else None
        if mo is not None: S['masked_vs_unmasked'] = dict(N=len(mo), masked=mo['ape'].mean(), unmasked=mo['abs_error_pct'].mean(),
                                       ks=dict(zip(['D', 'p'], map(float, stats.ks_2samp(mo['ape'], mo['abs_error_pct'])))),
                                       wilcoxon_p=float(stats.wilcoxon(mo['ape'], mo['abs_error_pct']).pvalue))
        # confidence calibration
        c = main.groupby(['inst', 'year']).agg(conf=('confidence', 'mean')).reset_index().merge(agg, on=['inst', 'year'])
        S['forecaster_conf_vs_ape_spearman'] = [float(v) for v in stats.spearmanr(c['conf'], c['ape'])]
        agg.merge(base, on=['inst', 'year'], suffixes=('', '_b')).to_csv(OUT / 'per_year_errors.csv', index=False)

    au = load('audit.jsonl')
    if len(au):
        S['audit'] = dict(N=len(au), inst_acc=float(au['inst_correct'].mean()), year_acc=float(au['year_correct'].mean()),
                          year_mae=float(au['year_abs_err'].mean()), within1=float((au['year_abs_err'] <= 1).mean()))
    pr = load('probe.jsonl')
    if len(pr):
        piv = pr.pivot_table(index=['inst', 'year'], columns='delta', values='predicted').dropna()
        a = pr.drop_duplicates(['inst', 'year']).set_index(['inst', 'year'])
        out = {}
        for d in (-0.1, 0.1):
            r0 = piv[0.0] / a.loc[piv.index, 'prev']
            expected = a.loc[piv.index, 'prev'] * (1 + d) * r0
            pull = (expected - piv[d]) / (expected - piv[0.0])
            out[str(d)] = dict(median_pull=float(pull.median()), mean_pull=float(pull.clip(-2, 2).mean()), N=int(len(pull)))
        unm = pr[pr.delta == 0.0]
        out['unperturbed_unmasked_mape'] = float(((unm.predicted - unm.actual).abs() / unm.actual * 100).mean())
        S['probe'] = out
    eq = load('equal.jsonl')
    if len(eq) and len(main):
        e = eq.merge(main[main.run == 0][['inst', 'year', 'ape']], on=['inst', 'year'], suffixes=('_eq', '_base'))
        S['equal_weight'] = dict(N=len(e), mape_equal=e['ape_eq'].mean(), mape_base_run0=e['ape_base'].mean())
    ab = load('ablation.jsonl')
    if len(ab) and len(main):
        b0 = main[(main.run == 0) & (main.year >= 2021)][['inst', 'year', 'ape']]
        res = {}
        for ag, g in ab.groupby('drop'):
            m2 = g.merge(b0, on=['inst', 'year'], suffixes=('_d', '_b'))
            diff = m2['ape_d'] - m2['ape_b']
            res[ag] = dict(N=len(m2), dMAPE=float(diff.mean()), ci=boot_ci(diff), base=float(m2['ape_b'].mean()))
        S['ablation'] = res
    ro = load('rolling.jsonl')
    if len(ro):
        g = ro.groupby('year').agg(pred=('predicted', 'mean'), actual=('actual', 'first')).reset_index()
        g['ape'] = (g.pred - g.actual).abs() / g.actual * 100
        S['rolling_utd'] = dict(N=len(g), mape=g['ape'].mean(), median=g['ape'].median(), sd=g['ape'].std(), worst=g['ape'].max())
    json.dump(S, open(OUT / 'summary.json', 'w'), indent=2, default=float)
    print(json.dumps(S, indent=2, default=float))


if __name__ == '__main__':
    main()
