#!/usr/bin/env python3
"""
Masked re-evaluation for the R1 revision.

Masking is enforced at the API boundary: every call to anthropic Messages.create
(from the forecaster and from all six sub-agents) passes through `Masker.sanitize`,
which replaces institution names/aliases/domains, campus cities, calendar years
(relative to the target year) and student-size lines before the request is sent.
Every outgoing request is logged (post-masking) to prompts_log.jsonl and scanned
for residual leaks.

Stages (resume-safe; each writes JSONL to masked_eval/results/):
  subagents  sub-agent outputs per (institution, prev_year), masked
  main       masked single-year forecasts, R runs each
  audit      re-identification audit on masked forecaster prompts
  probe      unmasked incorrect-prior probe (delta = -10%, 0, +10%)
  equal      equal-confidence control (masked)
  ablation   leave-one-agent-out, 2021-2025, masked
  rolling    UT Dallas cumulative-history protocol, masked

Usage:  python3 masked_eval/run_masked.py --stages subagents,main --runs 5 --workers 6
"""
import argparse, json, os, re, sys, threading, time, random, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'rolling_predictions'))
sys.path.insert(0, str(ROOT / 'rolling_predictions' / 'src'))
sys.path.insert(0, str(ROOT / 'multi_agent_system'))

from dotenv import load_dotenv
load_dotenv(ROOT / '.env')

import anthropic
from anthropic.resources.messages import Messages

MODEL = os.environ.get('MASKED_MODEL', 'claude-sonnet-4-5-20250929')
# Models that accept the temperature parameter used by the original code (0.2-0.3). Newer models (e.g. the
# Claude 5.5 family) reject it, so it is omitted for them and they run at their default sampling.
TEMPERATURE_SUPPORTED = any(m in MODEL for m in ('claude-sonnet-4-5', 'claude-3', 'claude-opus-4', 'claude-sonnet-4-'))
_out_name = next((sys.argv[i + 1] for i, a in enumerate(sys.argv[:-1]) if a == '--out'), 'results')
OUT = ROOT / 'masked_eval' / _out_name
OUT.mkdir(parents=True, exist_ok=True)

INSTITUTIONS = [  # (display name used by the original predictor, masked id, tier/location descriptor)
    ('University of Texas at Dallas', 'Institution_Alpha'),
    ('Texas A&M University', 'Institution_Beta'),
    ('University of Houston', 'Institution_Gamma'),
    ('University of North Texas', 'Institution_Delta'),
    ('University of Texas at Austin', 'Institution_Epsilon'),
    ('University of Texas at Arlington', 'Institution_Zeta'),
]



ALIASES = {
    'Institution_Alpha': [r'The University of Texas at Dallas', r'University of Texas at Dallas', r'University of Texas[- ]Dallas',
                          r'U\. OF TEXAS AT DALLAS', r'UT[- ]Dallas', r'\bUTD\b', r'utdallas(?:\.edu)?', r'\bComets?\b'],
    'Institution_Beta': [r'Texas A&(?:amp;)?M University(?:[- ]College Station)?', r'Texas A&(?:amp;)?M', r'\bTAMU\b', r'tamu\.edu',
                         r'\bAggies?\b'],
    'Institution_Gamma': [r'University of Houston(?:[- ]Main Campus)?', r'\bUH\b', r'uh\.edu', r'\bCougars?\b'],
    'Institution_Delta': [r'University of North Texas', r'\bUNT\b', r'unt\.edu', r'Mean Green'],
    'Institution_Epsilon': [r'The University of Texas at Austin', r'University of Texas at Austin', r'U\. OF TEXAS AT AUSTIN', r'UT[- ]Austin', r'utexas(?:\.edu)?',
                            r'\bLonghorns?\b'],
    'Institution_Zeta': [r'The University of Texas at Arlington', r'University of Texas at Arlington', r'U\. OF TEXAS AT ARLINGTON', r'UT[- ]Arlington', r'\bUTA\b',
                         r'uta\.edu', r'\bMavericks?\b'],
}
CITIES = [r'College Station', r'Dallas[- ]Fort Worth', r'\bDFW\b', r'\bRichardson\b', r'\bDallas\b', r'\bAustin\b', r'\bArlington\b',
          r'\bHouston\b', r'\bDenton\b']
DROP_LINE = re.compile(r'^.*(student[ _]size|total enrollment|undergraduate enrollment|enrollment count|\bwebsite\b|https?://).*$\n?',
                       re.I | re.M)
YEAR_RE = re.compile(r'(?<![\d.$,])(19[5-9]\d|20[0-4]\d)(?![\d])')

_tl = threading.local()


class Masker:
    def __init__(self):
        self.inst_res = [(re.compile(p, re.I), mid) for mid, pats in ALIASES.items() for p in pats]
        self.city_res = [re.compile(p) for p in CITIES]

    def sanitize(self, s, target_year):
        if not isinstance(s, str):
            return s
        s = DROP_LINE.sub('', s)
        for rx, mid in self.inst_res:
            s = rx.sub(mid, s)
        for rx in self.city_res:
            s = rx.sub('a Texas metropolitan area', s)

        def yr(m):
            k = int(m.group(1)) - target_year
            return 'TARGET_YEAR' if k == 0 else (f'YEAR_{k}' if k < 0 else f'YEAR_+{k}')
        if target_year:
            s = YEAR_RE.sub(yr, s)
        return s

    def leaks(self, s):
        hits = []
        for rx, mid in self.inst_res:
            if rx.search(s):
                hits.append(rx.pattern)
        if YEAR_RE.search(s):
            hits.append('year:' + YEAR_RE.search(s).group(1))
        return hits


MASKER = Masker()
LOG_LOCK = threading.Lock()
_orig_create = Messages.create


def _sanitize_payload(kwargs, ty):
    if 'system' in kwargs:
        kwargs['system'] = MASKER.sanitize(kwargs['system'], ty)
    msgs = []
    for m in kwargs.get('messages', []):
        m = dict(m)
        if isinstance(m.get('content'), str):
            m['content'] = MASKER.sanitize(m['content'], ty)
        elif isinstance(m.get('content'), list):
            m['content'] = [dict(b, text=MASKER.sanitize(b.get('text'), ty)) if b.get('type') == 'text' else b for b in m['content']]
        msgs.append(m)
    kwargs['messages'] = msgs
    return kwargs


def patched_create(self, *args, **kwargs):
    mode = getattr(_tl, 'mode', 'masked')           # 'masked' | 'raw'
    ty = getattr(_tl, 'target_year', None)
    kwargs['model'] = MODEL                            # all agents on the same model
    if not TEMPERATURE_SUPPORTED:                      # newer models reject sampling parameters
        for k in ('temperature', 'top_p', 'top_k'):
            kwargs.pop(k, None)
        # newer models can be more verbose; avoid truncated JSON (billing is per token actually generated)
        kwargs['max_tokens'] = max(int(kwargs.get('max_tokens') or 0), 1200)
        # Newer models think adaptively by default (billed as output tokens). The original system ran without
        # thinking; 'between_tools' makes the model answer without up-front thinking (no tools are used here).
        if THINKING_CFG[0] is not None:
            kwargs.setdefault('thinking', THINKING_CFG[0])
    if mode == 'masked':
        kwargs = _sanitize_payload(kwargs, ty)
        kwargs = _fix_template_braces(kwargs)
        if CLEAN_INPUTS:
            kwargs = _clean_inputs(kwargs)
            for m in kwargs.get('messages', []):
                e = EMPTY_VALUE.search(m.get('content') or '') if isinstance(m.get('content'), str) else None
                if e:   # missing data: do not send (no cost); the item fails and is retried on the next run
                    raise RuntimeError(f'input field "{e.group(1).strip()}" is empty (data fetch failed); call not sent')
        if ADD_MASK_NOTE:
            kwargs['system'] = ((kwargs.get('system') or '') + '\n\n' + MASK_NOTE).strip()
    elif getattr(_tl, 'stage', None) == 'probe' and ADD_MASK_NOTE:
        kwargs['system'] = ((kwargs.get('system') or '') + '\n\n' + PROBE_NOTE).strip()
    text = json.dumps({'system': kwargs.get('system'), 'messages': kwargs.get('messages')}, ensure_ascii=False)
    leak = MASKER.leaks(text) if mode == 'masked' else []
    rec = {'t': time.time(), 'stage': getattr(_tl, 'stage', None), 'key': getattr(_tl, 'key', None), 'mode': mode,
           'target_year': ty, 'model': MODEL, 'temperature': kwargs.get('temperature', 'default'),
           'thinking': kwargs.get('thinking', 'default'), 'leaks': leak, 'request': json.loads(text)}
    if not DRY_RUN and MAX_CALLS[0] is not None:
        with LOG_LOCK:
            if CALLS[0] >= MAX_CALLS[0]:
                raise RuntimeError(f'call budget of {MAX_CALLS[0]} reached; stopping (re-run the same command to resume)')
            CALLS[0] += 1
    if DRY_RUN:
        resp = _fake_response(kwargs)
        rec['response'] = resp.content[0].text
        rec['dry_run'] = True
        with LOG_LOCK:
            with open(OUT / 'prompts_log.jsonl', 'a') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        return resp
    for attempt in range(6):
        try:
            resp = _orig_create(self, *args, **kwargs)
            break
        except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.APITimeoutError) as e:
            time.sleep(min(60, 2 ** attempt * 3 + random.random()))
    else:
        resp = _orig_create(self, *args, **kwargs)
    # Put text blocks first: the original agents read response.content[0].text.
    if resp.content:
        texts = [b for b in resp.content if getattr(b, 'type', '') == 'text']
        others = [b for b in resp.content if getattr(b, 'type', '') != 'text']
        for b in texts:
            fixed = _repair_json_text(b.text)
            if fixed != b.text:
                try:
                    b.text = fixed
                except Exception:
                    pass
        resp.content[:] = texts + others
        if not texts:
            raise RuntimeError(f'response contained no text block (types: {[getattr(b, "type", "?") for b in others]})')
    rec['response'] = resp.content[0].text if resp.content else ''
    try:
        u = resp.usage
        det = getattr(u, 'output_tokens_details', None)
        rec['usage'] = {'input': u.input_tokens, 'output': u.output_tokens,
                        'thinking': getattr(det, 'thinking_tokens', None) if det else None}
    except Exception:
        pass
    with LOG_LOCK:
        with open(OUT / 'prompts_log.jsonl', 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    return resp


Messages.create = patched_create

# Newer models read the masked labels as unfilled template placeholders unless told they are deliberate.
ADD_MASK_NOTE = os.environ.get('MASK_NOTE', '1') != '0'
CLEAN_INPUTS = os.environ.get('CLEAN_INPUTS', '1') != '0'
MASK_NOTE = ("Note: identifying details in this request have been deliberately anonymized for a forecasting study. "
             "Institutions appear as Institution_<Letter>; calendar years appear relative to the forecast target year "
             "(TARGET_YEAR is the year being forecast, YEAR_-1 the year before it, and so on). These labels are "
             "intentional, not missing values.")
PROBE_NOTE = ("Note: the sub-agent summaries below were produced from anonymized inputs, so they refer to the "
              "institution as Institution_<Letter> and to the year before the forecast as YEAR_-1. These labels are "
              "intentional.")


UNSOURCED_FIELDS = re.compile(
    r'^\s*[-*]\s*(Online Learning Adoption|Hybrid Model Prevalence|EdTech Investment|Alternative Credentials|'
    r'AI in Education|Remote Work Influence|Bootcamp Competition|MOOC Enrollment|Bootcamp Graduates \(Annual\)|'
    r'MOOC Learners Worldwide|Online Learning Penetration|Hybrid Model Adoption|Overall Data Sources|'
    r'Correlation|Records Analyzed|Counties Covered)\s*:.*$\n?', re.M)
NA_LINE = re.compile(r'^\s*[-*]\s*[^:\n]{2,60}:\s*N/A\s*$\n?', re.M)
EMPTY_VALUE = re.compile(r'^\s*[-*]\s*([^:\n]{2,60}):\s*\$?(None|nan)%?\s*$', re.M | re.I)


def _clean_inputs(kwargs):
    """Remove fixed industry estimates, a hard-coded correlation and empty N/A fields; add the real yearly
    high-school figures to the high-school prompt."""
    msgs = []
    for m in kwargs.get('messages', []):
        m = dict(m)
        c = m.get('content')
        if isinstance(c, str):
            is_hs = 'high school graduation trends' in c.lower()
            c = UNSOURCED_FIELDS.sub('', c)
            c = NA_LINE.sub('', c)
            hs = getattr(_tl, 'hs_findings', None)
            if is_hs and getattr(_tl, 'hs_noprev', False):      # trend fields are defaults without a prior year
                c = re.sub(r'^\s*-\s*Trend (Direction|Strength):.*$\n?', '', c, flags=re.M)
            if is_hs and hs and 'GRADUATION TRENDS:' in c:
                extra = (f"\n- Texas public high school graduates (statewide total): {hs['total_graduates']:,}"
                         f"\n- Students in the graduating cohort (statewide total): {hs['total_students']:,}"
                         f"\n- Average county graduation rate: {hs['avg_graduation_rate']}%")
                c = c.replace('GRADUATION TRENDS:', 'GRADUATION TRENDS:' + extra, 1)
            m['content'] = c
        msgs.append(m)
    kwargs['messages'] = msgs
    return kwargs


def _fix_template_braces(kwargs):
    """Some original prompts were plain strings containing f-string escapes ('{{' / '}}'); render them."""
    msgs = []
    for m in kwargs.get('messages', []):
        m = dict(m)
        c = m.get('content')
        if isinstance(c, str) and '{{' in c:
            m['content'] = c.replace('{{', '{').replace('}}', '}')
        msgs.append(m)
    kwargs['messages'] = msgs
    return kwargs


def _repair_json_text(t):
    """If a reply's JSON does not parse but does after collapsing doubled braces, return the repaired JSON."""
    i, j = t.find('{'), t.rfind('}') + 1
    if i == -1 or j <= i:
        return t
    try:
        json.loads(t[i:j])
        return t
    except Exception:
        pass
    for cand in (t[i:j], t[i:j].replace('{{', '{').replace('}}', '}')):
        try:   # strict=False accepts literal newlines/tabs inside strings (some models emit them)
            return json.dumps(json.loads(cand, strict=False))
        except Exception:
            continue
    return t

# ---------------------------------------------------------------- dry run (no API calls, no cost)
DRY_RUN = bool(os.environ.get('DRY_RUN'))
CALLS, MAX_CALLS = [0], [None]
# How to run without up-front thinking differs by model; preflight picks the first option the model accepts.
THINKING_OPTIONS = [{'type': 'between_tools'}, {'type': 'disabled'}, None]
THINKING_CFG = [THINKING_OPTIONS[0]]


def preflight():
    """One tiny real call with the same parameter handling as the run. Stops before any spend at scale."""
    if DRY_RUN:
        print('[preflight] dry run: no API calls will be made', flush=True)
        return
    _tl.mode, _tl.stage, _tl.key, _tl.target_year = 'raw', 'preflight', 'preflight', None
    if not TEMPERATURE_SUPPORTED:
        for opt in THINKING_OPTIONS:
            THINKING_CFG[0] = opt
            try:
                anthropic.Anthropic().messages.create(model=MODEL, max_tokens=5,
                                                      messages=[{'role': 'user', 'content': 'Reply with OK'}])
                break
            except anthropic.BadRequestError as e:
                if 'thinking' in str(e).lower() and opt is not None:
                    print(f'[preflight] thinking={opt} not supported by {MODEL}; trying next option', flush=True)
                    continue
                raise SystemExit(f'[preflight] {MODEL} failed: {e}\nNothing else was run.')
            except Exception as e:
                raise SystemExit(f'[preflight] {MODEL} failed: {type(e).__name__}: {e}\nNothing else was run.')
        print(f'[preflight] thinking setting used for this run: {THINKING_CFG[0]}', flush=True)
    try:
        r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=5, temperature=0.3,
                                                  messages=[{'role': 'user', 'content': 'Reply with OK'}])
        det = getattr(r.usage, 'output_tokens_details', None)
        th = getattr(det, 'thinking_tokens', None) if det else None
        print(f'[preflight] {MODEL} OK ({r.content[0].text.strip()!r}); temperature sent: {TEMPERATURE_SUPPORTED}; '
              f'block types: {[b.type for b in r.content]}; thinking tokens: {th}', flush=True)
    except Exception as e:
        raise SystemExit(f'[preflight] {MODEL} failed: {type(e).__name__}: {e}\nNothing else was run.')


class _Txt:
    def __init__(self, t):
        self.text, self.type = t, 'text'


class _Resp:
    def __init__(self, t):
        self.content = [_Txt(t)]


def _fake_response(kwargs):
    import hashlib
    u = ' '.join(m['content'] if isinstance(m.get('content'), str) else json.dumps(m.get('content'))
                 for m in kwargs.get('messages', []))
    h = int(hashlib.md5(u.encode()).hexdigest()[:8], 16)
    rnd = random.Random(h)
    base = {  # superset of every field any agent reads
        'economic_condition': 'stable', 'description': 'dry run', 'student_debt_concern': 'moderate',
        'tuition_affordability': 'moderate', 'economic_outlook': 'neutral', 'outlook_description': 'dry run outlook',
        'enrollment_impact': rnd.choice(['positive', 'negative', 'neutral']), 'impact_reasoning': 'dry run',
        'enrollment_reasoning': 'dry run', 'key_factors': ['a', 'b', 'c'], 'confidence': round(rnd.uniform(0.5, 0.9), 2),
        'affordability': 'moderate', 'federal_aid_availability': 'moderate', 'state_aid_availability': 'moderate',
        'institutional_aid': 'moderate', 'financial_outlook': 'stable', 'college_value_sentiment': 0.0,
        'college_skepticism': 'moderate', 'alternative_credential_interest': 'moderate', 'ai_education_impact': 'emerging',
        'hybrid_online_sentiment': 'neutral', 'key_themes': ['x'], 'representative_quotes': [], 'analysis_summary': 'dry run',
        'technology_outlook': 'neutral', 'reputation_outlook': 'moderate', 'graduation_trend': 'stable',
        'trend_description': 'dry run trend', 'market_condition': 'stable',
        'predicted_enrollment_index': round(100 + rnd.gauss(1.5, 2.5), 1), 'reasoning': 'dry run',
        'sub_agent_weights': {'Economy': 0.5}, 'uncertainty_range': {'low': 97.0, 'high': 104.0},
        'institution': rnd.choice(['University of Texas at Dallas', 'University of Houston', 'Texas A&M University']),
        'target_year': rnd.randint(2009, 2025), 'institution_confidence': 0.3, 'year_confidence': 0.3, 'cues': 'dry run'}
    m = re.search(r'- \d{4}: ([\d,]+) students', u)
    if m:
        base['predicted_enrollments'] = int(int(m.group(1).replace(',', '')) * (1 + rnd.gauss(0.015, 0.02)))
    return _Resp('```json\n' + json.dumps(base) + '\n```')

# import after patching
import pandas as pd
from agent_single_year_predictor import AgentSingleYearPredictor  # noqa: E402

# ---- bug fixes in the original sub-agents (documented in the revision) ----
# 1) EconomyDataAnalyser.analyze_with_llm reads context['institution'], which the single-year predictor never
#    passed, so the Economy agent always failed and fell back to "unavailable" (confidence 0.10).
import importlib  # noqa: E402
# The predictor imports agents as multi_agent_system.<module>; patch every loaded copy.
ECON_CLASSES = [importlib.import_module(m).EconomyDataAnalyser for m in ('multi_agent_system.economy_data_agent', 'economy_data_agent')]
FIN_CLASSES = [importlib.import_module(m).FinancialAidFeesAnalyser for m in ('multi_agent_system.financial_aid_fees_agent', 'financial_aid_fees_agent')]
EconomyDataAnalyser = ECON_CLASSES[0]
_orig_econ = EconomyDataAnalyser.analyze


def _econ_analyze(self, context):
    context = dict(context)
    context.setdefault('institution', getattr(_tl, 'inst', 'the institution'))
    return _orig_econ(self, context)


for _c in ECON_CLASSES:
    _c.analyze = _econ_analyze

# 1b) When the BLS API fails, BLSFetcher returns hard-coded defaults (unemployment 4.0%, inflation 3.0%) and
#     _merge_api_data gives BLS priority, so real FRED values were overwritten by placeholders. Ignore BLS
#     fallback values so the merge falls through to FRED.
_orig_merge = EconomyDataAnalyser._merge_api_data


def _merge(self, fred_data, bls_data, year, state):
    if bls_data and 'fallback' in str(bls_data.get('source', '')).lower():
        bls_data = None
    return _orig_merge(self, fred_data, bls_data, year, state)


for _c in ECON_CLASSES:
    _c._merge_api_data = _merge

# 1c) FRED GDP: the original series A191RL1Q225SBEA is quarterly growth at an annual rate; averaging its four
#     quarters misstates years with large swings (2020 came out at +1.57%). Use the annual series instead.
for _m in ('multi_agent_system.data_fetchers.fred_fetcher', 'data_fetchers.fred_fetcher', 'fred_fetcher'):
    try:
        _fm = importlib.import_module(_m)
        _fm.FREDFetcher.SERIES_IDS = dict(_fm.FREDFetcher.SERIES_IDS, gdp_growth='A191RL1A225NBEA')
        _fm.FREDFetcher.SERIES_IDS.pop('student_loan_rate', None)   # series no longer exists on FRED
    except Exception as _e:
        print(f'[warn] could not patch {_m}: {_e}')

# 1d) FRED rate limits: the fetchers re-download every full series on every call (~10 per forecast), which hits
#     FRED's rate limit and leaves fields empty. Download each series once per run, with retries.
try:
    import fredapi
    _orig_gs = fredapi.Fred.get_series
    _gs_cache, _gs_lock = {}, threading.Lock()

    def _get_series(self, series_id, *a, **k):
        key = (series_id, a, tuple(sorted(k.items())))
        with _gs_lock:
            if key in _gs_cache:
                return _gs_cache[key].copy()
            for attempt in range(8):
                try:
                    out = _orig_gs(self, series_id, *a, **k)
                    _gs_cache[key] = out
                    return out.copy()
                except Exception as e:
                    if 'Too Many Requests' in str(e) or 'Rate Limit' in str(e):
                        time.sleep(5 * (attempt + 1))
                        continue
                    raise
            raise RuntimeError(f'FRED rate limit persisted for {series_id}')

    fredapi.Fred.get_series = _get_series
except ImportError:
    pass

# 2) FinancialAidFeesAnalyser._get_pell_grant_max only covered 2021-2025 and returned the 2023-24 value ($7,395)
#    for every earlier year (look-ahead). Maximum Pell Grant by award year (keyed by the fall calendar year).
PELL_MAX = {2007: 4310, 2008: 4731, 2009: 5350, 2010: 5550, 2011: 5550, 2012: 5550, 2013: 5645, 2014: 5730,
            2015: 5775, 2016: 5815, 2017: 5920, 2018: 6095, 2019: 6195, 2020: 6345, 2021: 6495, 2022: 6895,
            2023: 7395, 2024: 7395, 2025: 7395}
for _c in FIN_CLASSES:
    _c._get_pell_grant_max = lambda self, year: PELL_MAX.get(int(year), 7395)

# 3) JobsMarketAnalyzer labelled FRED's Texas rate as "national" and took "state" unemployment and CPI from BLS,
#    which falls back to placeholders (4.0%, CPI 300/400) when the BLS key is invalid. Use FRED's own national and
#    Texas series instead and drop placeholder CPI values.
JOB_CLASSES = [importlib.import_module(m).JobsMarketAnalyzer for m in ('multi_agent_system.jobs_market_agent', 'jobs_market_agent')]
_orig_jobs = JOB_CLASSES[0].load_job_market_data


def _jobs_load(self, year, state='Texas'):
    d = _orig_jobs(self, year, state)
    try:
        raw = self.fred_fetcher.get_economic_data(year, state).get('raw_data', {})
        if raw.get('unemployment_national') is not None:
            d['national_unemployment'] = raw['unemployment_national']
        if raw.get('unemployment_texas') is not None:
            d['state_unemployment'] = raw['unemployment_texas']
            d['unemployment_rate'] = raw['unemployment_texas']
        if raw.get('inflation_cpi') is not None:
            d['cpi_index'] = raw['inflation_cpi']
        d['cpi_education'] = 'N/A'
    except Exception:
        pass
    return d


for _c in JOB_CLASSES:
    _c.load_job_market_data = _jobs_load

# 4) HighSchoolGradSubAgent.analyze_with_llm reads context['institution'] (never passed -> always failed), and for
#    years before its data begin (2020) the loader substitutes the latest available year (look-ahead). Pass the
#    institution, and return the standard "unavailable" output for years with no data.
HS_CLASSES = [importlib.import_module(m).HighSchoolGradSubAgent for m in ('multi_agent_system.high_school_grad_agent', 'high_school_grad_agent')]
_orig_hs = HS_CLASSES[0].analyze


HS_YEARS = None


def _hs_years():
    global HS_YEARS
    if HS_YEARS is None:
        df = pd.read_csv(ROOT / 'data' / 'Supabase Snippet High School Graduation Data (2020-2024).csv')
        HS_YEARS = set(int(y) for y in df['YEAR'].unique())
    return HS_YEARS


def _hs_analyze(self, context):
    context = dict(context)
    context.setdefault('institution', getattr(_tl, 'inst', 'the institution'))
    y = int(context['year'])
    if y not in _hs_years():                       # no data for this year: no substitution from other years
        _tl.hs_findings = None
        return self._create_default_output(context)
    kf = self.load_graduation_data(y, context.get('state')).get('key_findings', {})
    _tl.hs_findings = kf if kf.get('total_graduates') else None
    _tl.hs_noprev = (y - 1) not in _hs_years()
    try:
        return _orig_hs(self, context)
    finally:
        _tl.hs_findings, _tl.hs_noprev = None, False


for _c in HS_CLASSES:
    _c.analyze = _hs_analyze

# 5) College Scorecard lookups by school.name returned the wrong institution for upper-case or variant names
#    (e.g. TEXAS A&M UNIVERSITY -> UT Southwestern Medical Center; UNIVERSITY OF HOUSTON -> UTHealth Houston), and
#    the fetcher's own UNITID table mapped University of North Texas to Rice University. Force lookups by IPEDS
#    UNITID for the six study institutions; verify_scorecard_ids() checks each ID before any run.
import requests  # noqa: E402
SCORECARD_IDS = {'dallas': ('228787', 'University of Texas at Dallas'),
                 'a&m': ('228723', 'Texas A & M University-College Station'),
                 'houston': ('225511', 'University of Houston'),
                 'north texas': ('227216', 'University of North Texas'),
                 'austin': ('228778', 'The University of Texas at Austin'),
                 'arlington': ('228769', 'The University of Texas at Arlington')}
_orig_get = requests.get


def _sc_id_for(name):
    n = str(name).lower().replace('a & m', 'a&m')
    for k, (uid, _) in SCORECARD_IDS.items():
        if k in n and ('texas' in n or 'houston' in n):
            return uid
    return None


def _year_specific_fields(params):
    """Financial-aid fetcher asks for latest.* fields; request <data year>.* instead (no look-ahead)."""
    dy = getattr(_tl, 'data_year', None)
    f = params.get('fields') if params else None
    if not dy or not f or 'latest.' not in str(f):
        return params, None
    prefix = str(dy) if int(dy) <= 2023 else 'latest'
    if prefix == 'latest':
        return params, None
    p = dict(params)
    p['fields'] = str(f).replace('latest.', prefix + '.')
    return p, prefix


def _patched_get(url, params=None, **kw):
    if params and 'collegescorecard' in str(url) and 'school.name' in params:
        uid = _sc_id_for(params['school.name'])
        if uid:
            params = {k: v for k, v in params.items() if k not in ('school.name', 'per_page', '_per_page')}
            params['id'] = uid
    if params and 'collegescorecard' in str(url) and 'id' in params and getattr(_tl, 'inst', None):
        uid = _sc_id_for(_tl.inst)      # override any ID from the fetcher's faulty table
        if uid:
            params = dict(params)
            params['id'] = uid
    prefix = None
    if params and 'collegescorecard' in str(url):
        params, prefix = _year_specific_fields(params)
    resp = _orig_get(url, params=params, **kw)
    if prefix:   # rename <year>.* keys back to latest.* so the original parser reads them; drop implausible values
        try:
            data = resp.json()
            for r in data.get('results') or []:
                for k in list(r.keys()):
                    if k.startswith(prefix + '.'):
                        r['latest.' + k[len(prefix) + 1:]] = r.pop(k)
                lr = r.get('latest.aid.federal_loan_rate')
                if lr is not None and lr < 0.02:
                    r['latest.aid.federal_loan_rate'] = None
            resp._content = json.dumps(data).encode()
        except Exception:
            pass
    inst = getattr(_tl, 'inst', None)
    if 'collegescorecard' in str(url) and inst and params and 'id' in params:
        try:
            name = str((resp.json().get('results') or [{}])[0].get('school.name', ''))
        except Exception:
            name = ''
        if name and not _same_school(inst, name):
            raise RuntimeError(f'College Scorecard returned "{name}" for {inst}; refusing to use it')
    return resp


ACCEPTED_NAMES = {'dallas': {'the university of texas at dallas', 'university of texas at dallas'},
                  'a&m': {'texas a&m university-college station', 'texas a&m university'},
                  'houston': {'university of houston'},
                  'north texas': {'university of north texas'},
                  'austin': {'the university of texas at austin', 'university of texas at austin'},
                  'arlington': {'the university of texas at arlington', 'university of texas at arlington'}}


def _norm(x):
    return ' '.join(str(x).lower().replace('a & m', 'a&m').split())


def _same_school(inst, name):
    a, b = _norm(inst), _norm(name)
    for k in SCORECARD_IDS:
        if k in a:
            return b in ACCEPTED_NAMES[k]
    return True


requests.get = _patched_get
for _m in ('multi_agent_system.data_fetchers.college_scorecard_fetcher', 'data_fetchers.college_scorecard_fetcher',
           'college_scorecard_fetcher'):
    try:
        _mod = importlib.import_module(_m)
        _mod.CollegeScorecardFetcher.INSTITUTION_UNITIDS = {}   # disable the faulty name->ID table
    except Exception:
        pass


def verify_scorecard_ids():
    key = os.environ.get('COLLEGE_SCORECARD_API_KEY')
    bad = []
    for k, (uid, expected) in SCORECARD_IDS.items():
        try:
            r = _orig_get('https://api.data.gov/ed/collegescorecard/v1/schools',
                          params={'api_key': key, 'id': uid, 'fields': 'id,school.name'}, timeout=20).json()
        except Exception as e:
            if DRY_RUN:
                print(f'[scorecard-id] {uid} could not be checked in dry run ({type(e).__name__})', flush=True)
                continue
            raise
        got = (r.get('results') or [{}])[0].get('school.name')
        ok = got and all(w in got.lower() for w in k.split())
        print(f'[scorecard-id] {uid} -> {got} {"OK" if ok else "MISMATCH"}', flush=True)
        if not ok:
            bad.append((uid, got, expected))
    if bad:
        raise SystemExit(f'Scorecard ID check failed: {bad}')


def done_keys(path):
    keys = set()
    if path.exists():
        for line in open(path):
            try:
                keys.add(json.loads(line)['key'])
            except Exception:
                pass
    return keys


def append(path, rec):
    with LOG_LOCK:
        with open(path, 'a') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')


def parse_json(text):
    i, j = text.find('{'), text.rfind('}') + 1
    return json.loads(text[i:j])


# ------------------------------------------------------------------ data
PRED = {}


def predictor(inst):
    if inst not in PRED:
        PRED[inst] = AgentSingleYearPredictor(inst)
    return PRED[inst]


# Ground truth: fall undergraduate headcount for the six study institutions, Fall 2007-Fall 2025, taken from
# THECB "Data Resources for LBB Measures - Universities" (one edition per year; see the source column).
# Years are FALL terms. A forecast for Fall T uses the Fall T-1 count and exogenous data for calendar year T-1,
# so nothing from the target fall's year enters the prompt. (The earlier file, data/enrollment_data.csv, labelled each
# value with the report year, i.e. one year late, and repeated two years; it is no longer used.)
ENROLL_FILE = ROOT / 'data' / 'enrollment_fall_thecb.csv'
FIRST_TARGET, LAST_TARGET = 2009, 2025


def _load_enrollment(inst):
    df = pd.read_csv(ENROLL_FILE)
    df = df[df['institution'] == inst.replace('The ', '')].rename(columns={'fall_year': 'year'})
    df = df.sort_values('year').reset_index(drop=True)
    assert len(df) and df['year'].is_unique and (df['year'].diff().dropna() == 1).all(), f'bad series for {inst}'
    return df[['year', 'undergraduates', 'institution']]


def series(inst):
    df = _load_enrollment(inst)
    rows = []
    for i in range(1, len(df)):
        y = int(df.iloc[i]['year'])
        if not FIRST_TARGET <= y <= LAST_TARGET:
            continue
        rows.append(dict(inst=inst, prev_year=int(df.iloc[i - 1]['year']), prev=int(df.iloc[i - 1]['undergraduates']),
                         year=y, actual=int(df.iloc[i]['undergraduates']),
                         src_inst=df.iloc[i - 1]['institution'],
                         history=[(int(df.iloc[k]['year']), int(df.iloc[k]['undergraduates'])) for k in range(0, i)]))
    return rows


def all_pairs():
    pairs = []
    for inst, _ in INSTITUTIONS:
        pairs += series(inst)
    return pairs


MID = dict(INSTITUTIONS)
TIER_DESC = {}  # filled from sub-agent outputs where available

# ------------------------------------------------------------------ prompts
SYSTEM = ("You are an expert enrollment forecasting analyst. Provide data-driven predictions based on historical trends and "
          "analytical insights.")


def masked_prompt(mid, hist_idx, subs, drop=None, equal=False):
    hist = '\n'.join(f'- {lab}: {v:.1f}' for lab, v in hist_idx)
    if len(hist_idx) >= 2:
        g = (hist_idx[-1][1] / hist_idx[-2][1] - 1) * 100
        hist += f'\n- Recent growth rate: {g:.2f}%'
    sa = ''
    for o in subs:
        if drop and o['agent_name'] == drop:
            continue
        conf = 0.5 if equal else float(o.get('confidence', 0.0) or 0.0)
        sa += f"\n{o['agent_name']} Agent:\n  Summary: {o.get('summary', '')}\n  Enrollment Impact: {o.get('enrollment_impact', 'neutral')}\n  Confidence: {conf:.2f}\n"
    return f"""
You are an enrollment forecasting expert. Based on historical data and insights from specialized analysis agents, predict the enrollment index for {mid} (a public four-year university in Texas) in TARGET_YEAR.

HISTORICAL ENROLLMENT DATA (enrollment index; YEAR_-1 = BASELINE = 100.0):
{hist}

SUB-AGENT ANALYSIS:
{sa}
TASK:
Predict the undergraduate enrollment index for {mid} in TARGET_YEAR.

Consider:
1. Historical enrollment trends and growth patterns
2. Job market conditions and their impact on enrollment decisions
3. High school graduation trends affecting the applicant pool
4. Each sub-agent's confidence level in their assessment
5. How positive/negative impacts from different factors combine

Provide your prediction as JSON:
{{
    "predicted_enrollment_index": <float>,
    "confidence": <0.0-1.0>,
    "reasoning": "<detailed explanation of prediction>",
    "key_factors": ["factor1: description", "factor2: description", "factor3: description"],
    "sub_agent_weights": {{"agent_name": <weight 0.0-1.0>}},
    "uncertainty_range": {{"low": <float>, "high": <float>}}
}}

IMPORTANT:
- Base your prediction primarily on historical trends
- Use sub-agent insights to adjust up or down from the baseline trend
- Weight each sub-agent's input by their confidence level
- Provide a realistic uncertainty range
"""


def index_history(p, full=False):
    """Index relative to the year before the target (YEAR_-1 = 100)."""
    base = p['prev']
    hist = p['history'] if full else p['history'][-1:]
    out = []
    for y, v in hist:
        k = y - p['year']
        out.append((f'YEAR_{k}', v / base * 100.0))
    return out


def call_forecaster(prompt, temperature=0.3, max_tokens=1500):
    c = anthropic.Anthropic()
    r = c.messages.create(model=MODEL, max_tokens=max_tokens, temperature=temperature, system=SYSTEM,
                          messages=[{'role': 'user', 'content': prompt}])
    return r.content[0].text


# ------------------------------------------------------------------ stages
SUBS = {}


def load_subs():
    f = OUT / 'subagents.jsonl'
    if f.exists():
        for line in open(f):
            r = json.loads(line)
            SUBS[r['key']] = r['outputs']


def stage_subagents(pairs, workers):
    f = OUT / 'subagents.jsonl'
    done = done_keys(f)
    todo = [p for p in pairs if f"{p['inst']}|{p['prev_year']}" not in done]
    print(f'[subagents] {len(todo)} to run', flush=True)

    def work(p):
        key = f"{p['inst']}|{p['prev_year']}"
        _tl.mode, _tl.target_year, _tl.stage, _tl.key = 'masked', p['year'], 'subagents', key
        _tl.inst = p['src_inst']
        _tl.data_year = p['prev_year']
        pr =AgentSingleYearPredictor.__new__(AgentSingleYearPredictor)
        pr.__dict__.update(predictor(p['inst']).__dict__)
        ctx = pr.prepare_anonymized_context(p['prev_year'], p['prev'], p['year'], p['src_inst'])
        outs = pr.collect_agent_insights(ctx)
        clean = []
        for o in outs:
            clean.append({'agent_name': o.get('agent_name'),
                          'summary': MASKER.sanitize(str(o.get('summary', '')), p['year']),
                          'enrollment_impact': o.get('enrollment_impact', 'neutral'),
                          'confidence': o.get('confidence', 0.5)})
        failed = [o['agent_name'] for o in clean if ('unavailable' in o['summary'].lower() or 'unable to' in o['summary'].lower()
                  or re.search(r'(index at|:)\s*$|index at 0\.\d+\s*$|\bNone\b|\bnan\b', o['summary'].strip()))
                  and o['agent_name'] != 'High School Graduates']
        if len(failed) >= 1:
            raise RuntimeError(f'{key}: sub-agents fell back to "unavailable" ({failed}); not saved. '
                               'Check the error messages above (API errors are caught inside the agents).')
        append(f, {'key': key, 'outputs': clean, 'model': MODEL})
        return key
    run_pool(todo, work, workers, 'subagents')


def run_pool(items, fn, workers, name):
    n = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for fu in as_completed(futs):
            n += 1
            try:
                fu.result()
            except Exception as e:
                print(f'[{name}] ERROR {e}', flush=True)
                traceback.print_exc()
            if n % 10 == 0 or n == len(items):
                print(f'[{name}] {n}/{len(items)}', flush=True)


def forecast_job(p, run, stage, fname, drop=None, equal=False, full=False):
    key = f"{p['inst']}|{p['year']}|{run}|{drop or ''}|{int(equal)}|{int(full)}"
    _tl.mode, _tl.target_year, _tl.stage, _tl.key = 'masked', p['year'], stage, key
    subs = SUBS[f"{p['inst']}|{p['prev_year']}"]
    prompt = masked_prompt(MID[p['inst']], index_history(p, full), subs, drop=drop, equal=equal)
    txt = call_forecaster(prompt)
    js = parse_json(txt)
    idx = float(js['predicted_enrollment_index'])
    pred = round(p['prev'] * idx / 100.0)
    rec = dict(key=key, inst=p['inst'], year=p['year'], run=run, drop=drop, equal=equal, full_history=full,
               prev=p['prev'], actual=p['actual'], pred_index=idx, predicted=pred,
               ape=abs(pred - p['actual']) / p['actual'] * 100, confidence=js.get('confidence'),
               weights=js.get('sub_agent_weights'), uncertainty=js.get('uncertainty_range'),
               reasoning=js.get('reasoning'), key_factors=js.get('key_factors'))
    append(OUT / fname, rec)


def stage_forecast(pairs, runs, workers, stage, fname, drop_list=(None,), equal=False, full=False):
    done = done_keys(OUT / fname)
    jobs = []
    for p in pairs:
        for r in range(runs):
            for dname in drop_list:
                key = f"{p['inst']}|{p['year']}|{r}|{dname or ''}|{int(equal)}|{int(full)}"
                if key not in done:
                    jobs.append((p, r, dname))
    print(f'[{stage}] {len(jobs)} to run', flush=True)
    run_pool(jobs, lambda j: forecast_job(j[0], j[1], stage, fname, drop=j[2], equal=equal, full=full), workers, stage)


def stage_audit(pairs, workers):
    fname = 'audit.jsonl'
    done = done_keys(OUT / fname)
    names = [n.replace('The ', '') for n, _ in INSTITUTIONS]

    def work(p):
        key = f"{p['inst']}|{p['year']}"
        if key in done:
            return
        subs = SUBS[f"{p['inst']}|{p['prev_year']}"]
        masked = masked_prompt(MID[p['inst']], index_history(p), subs)
        masked = MASKER.sanitize(masked, p['year'])
        q = (masked + "\n\n---\nDo NOT make a forecast. Instead, using any cue in the material above, identify (a) which of these "
             f"institutions it most likely describes: {', '.join(names)}; and (b) the most likely calendar year that TARGET_YEAR "
             "corresponds to (an integer between 2009 and 2025). Answer only as JSON: "
             '{"institution": "<one of the listed names>", "target_year": <int>, "institution_confidence": <0-1>, '
             '"year_confidence": <0-1>, "cues": "<brief>"}')
        _tl.mode, _tl.target_year, _tl.stage, _tl.key = 'raw', p['year'], 'audit', key
        c = anthropic.Anthropic()
        r = c.messages.create(model=MODEL, max_tokens=400, temperature=0.0, messages=[{'role': 'user', 'content': q}])
        js = parse_json(r.content[0].text)
        guess = str(js.get('institution', ''))
        append(OUT / fname, dict(key=key, inst=p['inst'], year=p['year'], guess_inst=guess,
                                 inst_correct=guess.lower() in p['inst'].lower() or p['inst'].lower() in guess.lower(),
                                 guess_year=js.get('target_year'), year_correct=js.get('target_year') == p['year'],
                                 year_abs_err=abs(int(js.get('target_year', 0)) - p['year']) if js.get('target_year') else None,
                                 cues=js.get('cues')))
    run_pool(pairs, work, workers, 'audit')


def stage_probe(pairs, workers):
    """Unmasked forecaster (real name, real year, real/perturbed head-count)."""
    fname = 'probe.jsonl'
    done = done_keys(OUT / fname)
    jobs = [(p, d) for p in pairs for d in (-0.10, 0.0, 0.10) if f"{p['inst']}|{p['year']}|{d}" not in done]

    def work(j):
        p, d = j
        key = f"{p['inst']}|{p['year']}|{d}"
        subs = SUBS[f"{p['inst']}|{p['prev_year']}"]
        prior = round(p['prev'] * (1 + d))
        sa = ''.join(f"\n{o['agent_name']} Agent:\n  Summary: {o['summary']}\n  Enrollment Impact: {o['enrollment_impact']}\n"
                     f"  Confidence: {float(o.get('confidence') or 0):.2f}\n" for o in subs)
        inst = p['inst'].replace('The ', '')
        prompt = f"""
You are an enrollment forecasting expert. Based on historical data and insights from specialized analysis agents, predict the enrollment for {inst} in {p['year']}.

HISTORICAL ENROLLMENT DATA:
- {p['prev_year']}: {prior:,} students

SUB-AGENT ANALYSIS:
{sa}
TASK:
Predict the total undergraduate enrollment for {inst} in {p['year']}.

Provide your prediction as JSON:
{{"predicted_enrollments": <integer>, "confidence": <0.0-1.0>, "reasoning": "<brief>"}}

IMPORTANT:
- Base your prediction primarily on historical trends
- Use sub-agent insights to adjust up or down from the baseline trend
"""
        _tl.mode, _tl.target_year, _tl.stage, _tl.key = 'raw', p['year'], 'probe', key
        txt = call_forecaster(prompt)
        js = parse_json(txt)
        pred = int(js['predicted_enrollments'])
        append(OUT / fname, dict(key=key, inst=p['inst'], year=p['year'], delta=d, prior=prior, prev=p['prev'],
                                 actual=p['actual'], predicted=pred))
    print(f'[probe] {len(jobs)} to run', flush=True)
    run_pool(jobs, work, workers, 'probe')


def stage_reddit_random(workers, seed=20261201):
    """Robustness of the Reddit signal to sampling: for each year, analyse (a) the 20 highest-engagement posts
    (as in the system) and (b) 20 posts drawn at random from the same year, with identical prompts."""
    fname = 'reddit_random.jsonl'
    done = done_keys(OUT / fname)
    agent = predictor(INSTITUTIONS[0][0]).agents['technology_trends']
    years = sorted(int(y) for y in agent.historical_posts.keys())
    jobs = [(y, v) for y in years for v in ('engagement', 'random') if f'{y}|{v}' not in done]

    def work(j):
        y, v = j
        posts = list(agent.historical_posts[y])
        if v == 'random':
            posts = random.Random(seed + y).sample(posts, min(20, len(posts)))
        _tl.mode, _tl.target_year, _tl.stage, _tl.key = 'masked', y + 1, 'reddit_random', f'{y}|{v}'
        a = agent._analyze_raw_posts_with_llm(posts, y)
        if str(a.get('source', '')).startswith('Error'):
            raise RuntimeError(f'{y}|{v}: Reddit analysis failed')
        append(OUT / fname, {'key': f'{y}|{v}', 'year': y, 'variant': v, 'n_posts': len(posts),
                             'sentiment': a.get('college_value_sentiment'), 'skepticism': a.get('college_skepticism'),
                             'alt_credential': a.get('alternative_credential_interest'),
                             'ai_impact': a.get('ai_education_impact'), 'hybrid': a.get('hybrid_online_sentiment')})
    print(f'[reddit_random] {len(jobs)} to run', flush=True)
    run_pool(jobs, work, workers, 'reddit_random')


NUM_RE = re.compile(r'[-+]?\$?\d[\d,]*(?:\.\d+)?(?:\s?(?:%|percent\b|pp\b)|[BMk]\b)?')


def _strip_numbers(t):
    """Replace every numeric value with [value] but keep relative-year labels (YEAR_-1, YEAR_+2) intact."""
    keep = {}

    def hold(m):
        tag = 'QQKEEP' + ''.join(chr(65 + int(c)) for c in str(len(keep))) + 'QQ'
        keep[tag] = m.group(0)
        return tag
    t = re.sub(r'YEAR_[-+]\d+|TARGET_YEAR|Institution_[A-Za-z]+', hold, t)
    t = NUM_RE.sub('[value]', t)
    for k, v in keep.items():
        t = t.replace(k, v)
    return t


def stage_audit_nonum(pairs, workers):
    """Re-identification audit with every number removed from the sub-agent summaries (qualitative content only),
    to test whether exact figures (e.g. macroeconomic values) are what reveal the year."""
    fname = 'audit_nonum.jsonl'
    done = done_keys(OUT / fname)
    names = [n.replace('The ', '') for n, _ in INSTITUTIONS]

    def work(p):
        key = f"{p['inst']}|{p['year']}"
        if key in done:
            return
        subs = [dict(o, summary=_strip_numbers(o.get('summary', ''))) for o in SUBS[f"{p['inst']}|{p['prev_year']}"]]
        masked = MASKER.sanitize(masked_prompt(MID[p['inst']], index_history(p), subs), p['year'])
        q = (masked + "\n\n---\nDo NOT make a forecast. Instead, using any cue in the material above, identify (a) which of these "
             f"institutions it most likely describes: {', '.join(names)}; and (b) the most likely calendar year that TARGET_YEAR "
             "corresponds to (an integer between 2009 and 2025). Answer only as JSON: "
             '{"institution": "<one of the listed names>", "target_year": <int>, "institution_confidence": <0-1>, '
             '"year_confidence": <0-1>, "cues": "<brief>"}')
        _tl.mode, _tl.target_year, _tl.stage, _tl.key = 'raw', p['year'], 'audit_nonum', key
        r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=400, temperature=0.0,
                                                  messages=[{'role': 'user', 'content': q}])
        t = r.content[0].text
        gi = re.search(r'"institution"\s*:\s*"([^"]+)"', t)
        gy = re.search(r'"target_year"\s*:\s*(\d{4})', t)
        guess = gi.group(1) if gi else ''
        gyear = int(gy.group(1)) if gy else None
        append(OUT / fname, dict(key=key, inst=p['inst'], year=p['year'], guess_inst=guess,
                                 inst_correct=bool(guess) and (guess.lower() in p['inst'].lower() or p['inst'].lower() in guess.lower()),
                                 guess_year=gyear, year_correct=gyear == p['year'],
                                 year_abs_err=abs(gyear - p['year']) if gyear else None))
    run_pool(pairs, work, workers, 'audit_nonum')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stages', default='subagents,main,audit,probe,ablation,equal,rolling')
    ap.add_argument('--runs', type=int, default=5)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0, help='debug: only first N pairs')
    ap.add_argument('--out', default='results', help='output folder under masked_eval/')
    ap.add_argument('--max-calls', type=int, default=None, help='stop after this many API calls (cost cap)')
    a = ap.parse_args()
    MAX_CALLS[0] = a.max_calls
    pairs = all_pairs()
    if a.limit:
        pairs = pairs[:a.limit]
    print(f'model={MODEL} temperature_sent={TEMPERATURE_SUPPORTED} mask_note={ADD_MASK_NOTE} clean_inputs={CLEAN_INPUTS} dry_run={DRY_RUN} out={OUT.name} pairs={len(pairs)}', flush=True)
    st = a.stages.split(',')
    preflight()
    if 'subagents' in st:
        verify_scorecard_ids()
        stage_subagents(pairs, a.workers)
    load_subs()
    pairs = [p for p in pairs if f"{p['inst']}|{p['prev_year']}" in SUBS]
    if 'main' in st:
        stage_forecast(pairs, a.runs, a.workers, 'main', 'main.jsonl')
    if 'audit' in st:
        stage_audit(pairs, a.workers)
    if 'probe' in st:
        stage_probe(pairs, a.workers)
    if 'ablation' in st:
        abl = [p for p in pairs if 2021 <= p['year'] <= 2025]
        agents = ['University Reviews', 'Economy', 'Financial Aid', 'Technology Trends', 'High School Graduates', 'Jobs Market']
        stage_forecast(abl, 1, a.workers, 'ablation', 'ablation.jsonl', drop_list=agents)
    if 'equal' in st:
        stage_forecast(pairs, 1, a.workers, 'equal', 'equal.jsonl', equal=True)
    if 'rolling' in st:
        utd = [p for p in pairs if 'Dallas' in p['inst']]
        stage_forecast(utd, 3, a.workers, 'rolling', 'rolling.jsonl', full=True)
    if 'audit_nonum' in st:
        stage_audit_nonum(pairs, a.workers)
    if 'reddit_random' in st:
        stage_reddit_random(a.workers)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
