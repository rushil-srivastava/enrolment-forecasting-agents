"""Render Figures 1-7 (system diagrams) as PNG from HTML, matching the implemented pipeline."""
import asyncio
from pathlib import Path
from playwright.async_api import async_playwright

OUT = Path(__file__).resolve().parent
MODEL = 'Claude Sonnet 5 / Sonnet 5.5'

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:Inter,'DejaVu Sans',sans-serif;background:#fff;color:#1f2328;width:1300px;padding:28px 30px 30px}
.top{margin:0 auto 6px;width:max-content;border:2.5px solid #1f7a4d;background:#e6f4ec;border-radius:14px;padding:12px 36px;
     font-family:'DejaVu Sans Mono',monospace;font-weight:700;font-size:26px;color:#145c39}
.arrow{height:44px;position:relative}
.arrow:before{content:'';position:absolute;left:50%;top:4px;bottom:10px;border-left:2.5px solid #57606a}
.arrow:after{content:'';position:absolute;left:calc(50% - 8px);bottom:2px;border:8px solid transparent;border-top:11px solid #57606a;border-bottom:0}
.sec{position:relative;border:2.5px solid;border-radius:18px;padding:40px 26px 24px;margin-top:6px}
.lab{position:absolute;top:-19px;left:26px;background:#fff;border:2.5px solid;border-radius:10px;padding:4px 14px;
     font-weight:700;letter-spacing:.08em;font-size:19px}
.row{display:flex;gap:22px;align-items:stretch}
.card{flex:1;background:#fff;border:2px solid #57606a;border-radius:12px;padding:16px 20px}
.card h3{font-size:22px;text-align:center;margin-bottom:8px}
.card ul{margin-left:22px;font-size:19px;line-height:1.5}
.card p{font-size:19px;text-align:center;line-height:1.45}
.harrow{align-self:center;font-size:34px;color:#57606a}
.c-data{border-color:#b9770e;background:#fff8ec}.c-data .lab{border-color:#b9770e;color:#b9770e}
.c-mask{border-color:#475569;background:#f6f8fa}.c-mask .lab{border-color:#475569;color:#475569}
.c-proc{border-color:#127a73;background:#f0faf8}.c-proc .lab{border-color:#127a73;color:#127a73}
.c-llm{border-color:#7b2ca3;background:#faf5fc}.c-llm .lab{border-color:#7b2ca3;color:#7b2ca3}
.llm{background:#f3e8fa;border-color:#7b2ca3}.llm h3{color:#5b1f7a}
.out{margin:0 auto;width:78%;background:#fdf2cc;border:2.5px solid #a8740f;border-radius:14px;padding:16px 22px}
.out h3{color:#7a520a;text-align:center;font-size:23px;margin-bottom:6px}.out ul{margin-left:30px;font-size:19px;line-height:1.5}
.note{font-size:16px;color:#57606a;text-align:center;margin-top:10px}
"""

MASK = """<div class="sec c-mask"><div class="lab">MASKING AT THE API BOUNDARY</div><div class="row">
<div class="card"><p>Institution name &rarr; <b>Institution_&lt;X&gt;</b> &nbsp;·&nbsp; calendar years &rarr; <b>YEAR_-k</b> &nbsp;·&nbsp;
city names &rarr; “a Texas metropolitan area” &nbsp;·&nbsp; anonymization notice added &nbsp;·&nbsp; request logged and checked for residual names and years</p></div></div></div>"""


def card(title, items=None, text=None, cls=''):
    body = ''.join(f'<li>{i}</li>' for i in items) if items else ''
    body = f'<ul>{body}</ul>' if items else f'<p>{text}</p>'
    return f'<div class="card {cls}"><h3>{title}</h3>{body}</div>'


def sec(kind, label, inner):
    return f'<div class="sec c-{kind}"><div class="lab">{label}</div><div class="row">{inner}</div></div>'


def out(items):
    return '<div class="out"><h3>Standardized output (shared schema)</h3><ul>' + ''.join(f'<li>{i}</li>' for i in items) + '</ul></div>'


A = '<div class="arrow"></div>'
H = '<div class="harrow">&#10132;</div>'
STD = ['enrollment_impact: positive | neutral | negative', 'summary (free text, masked)', 'confidence in [0, 1]']

FIGS = {}

FIGS['fig2_economy'] = ('analyze()  —  Economy Data Analyser', [
    sec('data', 'DATA (YEAR BEFORE THE TARGET)', card('FRED — annual values, frozen JSON cache', [
        'Real GDP growth (A191RL1A225NBEA)', 'Texas unemployment rate (TXUR)',
        'CPI inflation, year over year (from CPIAUCSL)'])),
    MASK,
    sec('llm', 'LLM REASONING  (' + MODEL + ')',
        card('Step 1 — classify', ['Economic condition', 'Student-debt concern', 'Tuition affordability'], cls='llm') + H +
        card('Step 2 — enrolment effect', ['Opportunity-cost channel vs. affordability channel',
                                           'Inflation and student-debt concern', 'Outlook, impact label, confidence'], cls='llm')),
    out(STD)])

FIGS['fig3_jobs'] = ('analyze()  —  Jobs Market Analyser', [
    sec('data', 'DATA (YEAR BEFORE THE TARGET)', card('FRED — annual values, frozen JSON cache', [
        'U.S. unemployment rate (UNRATE)', 'Texas unemployment rate (TXUR)', 'Real GDP growth (A191RL1A225NBEA)',
        'Consumer price index (CPIAUCSL)'])),
    MASK,
    sec('llm', 'LLM REASONING  (' + MODEL + ')',
        card('Single step — labour-market assessment', ['Condition: improving | stable | declining',
                                                        'Direction of the effect on enrolment, with reasoning',
                                                        'Confidence'], cls='llm')),
    out(STD)])

FIGS['fig4_reviews'] = ('get_university_reputation_context()  —  University Reviews', [
    sec('data', 'DATA (YEAR BEFORE THE TARGET)', card('College Scorecard — year-specific fields, fixed IPEDS UNITID', [
        'Four-year graduation rate', 'Retention rate', 'Median earnings 10 years after entry',
        'Three-year repayment rate', 'Admission rate', 'Faculty salary'])),
    A,
    sec('proc', 'PROCESSING (NO LLM CALL)', card('Quality index, 0–100', [
        'Weighted average of available components:', 'graduation 25% · retention 20% · earnings 20%',
        'repayment 15% · selectivity (1 − admission rate) 10% · faculty salary 10%'])),
    A,
    out(['summary: “Academic quality index at &lt;value&gt;”', 'enrollment_impact: neutral (fixed)',
         'confidence: 0.60 (fixed) — enters the forecast as context, not as a directional signal'])])

FIGS['fig5_reddit'] = ('analyze()  —  Technology & Education-Trend Analyser (Reddit)', [
    sec('data', 'DATA (YEAR BEFORE THE TARGET)', card('PullPush archive of public Reddit submissions, 2008–2024', [
        'r/college · r/ApplyingToCollege · r/GradSchool · r/education · r/cscareerquestions',
        'Up to 100 posts per subreddit per year (7,358 posts in total)', 'Retrieved by subreddit and year, not by keyword'])),
    A,
    sec('proc', 'SELECTION', card('Engagement ranking', ['Rank by score + number of comments; keep the top 50',
                                                         'Pass the top 20 to the LLM (title ≤ 200 and text ≤ 500 characters)',
                                                         'Robustness check: 20 random posts per year (Section 8.4)'])),
    MASK,
    sec('llm', 'LLM REASONING  (' + MODEL + ')',
        card('Step 1 — discourse analysis', ['College-value sentiment (−1 to 1)', 'Scepticism, alternative-credential interest',
                                             'AI impact, online/hybrid sentiment, key themes'], cls='llm') + H +
        card('Step 2 — enrolment effect', ['Impact label', 'Confidence'], cls='llm')),
    out(STD)])

FIGS['fig6_finaid'] = ('analyze()  —  Financial Aid & Fees Analyser', [
    sec('data', 'DATA (YEAR BEFORE THE TARGET)', card('College Scorecard — year-specific fields, fixed IPEDS UNITID', [
        'In-state tuition and fees', 'Average net price after aid', 'Share of undergraduates with Pell grants',
        'Share of undergraduates with federal loans', 'Median debt at completion',
        'Federal maximum Pell grant for the award year'])),
    MASK,
    sec('llm', 'LLM REASONING  (' + MODEL + ')',
        card('Step 1 — classify', ['Overall affordability', 'Federal, state and institutional aid availability'], cls='llm') + H +
        card('Step 2 — enrolment effect', ['Price sensitivity and aid', 'Impact label, confidence'], cls='llm')),
    out(STD)])

FIGS['fig7_hs'] = ('analyze()  —  High School Graduation Analyser', [
    sec('data', 'DATA (YEAR BEFORE THE TARGET)', card('Texas Education Agency four-year cohort data (classes of 2020–2023)', [
        'Statewide number of public high-school graduates', 'Size of the graduating cohort',
        'Average county graduation rate', 'Trend direction and strength'])),
    A,
    sec('proc', 'DATA AVAILABLE FOR THAT YEAR?',
        card('Yes', text='Indicators sent to the LLM (masked)') + '<div class="harrow" style="font-size:22px">or</div>' +
        card('No (years outside 2020–2023)', text='No LLM call · “insufficient data” · impact neutral · confidence 0.30')),
    A,
    sec('llm', 'LLM REASONING  (' + MODEL + ')',
        card('Single step — applicant-supply assessment', ['Graduation trend: improving | stable | declining',
                                                            'Effect on the applicant pool and on enrolment', 'Confidence'], cls='llm')),
    out(STD)])


ARCH_CSS = CSS + """
body{width:1700px;height:auto}html{height:auto}
.grid{display:grid;grid-template-columns:300px 50px 330px 50px 330px 50px 360px;align-items:center}
.col{display:flex;flex-direction:column;gap:14px}
.box{border:2px solid #57606a;border-radius:12px;padding:12px 14px;background:#fff;font-size:18px;line-height:1.35}
.box b{font-size:19px}
.big{font-size:40px;color:#57606a;text-align:center}
.band{margin-top:22px;border:2.5px dashed #475569;border-radius:14px;background:#f6f8fa;padding:14px 20px;font-size:18px;text-align:center}
"""


def arch():
    src = ''.join(f'<div class="box">{t}</div>' for t in [
        '<b>FRED API</b><br>GDP growth, U.S. and Texas unemployment, CPI',
        '<b>College Scorecard API</b><br>year-specific institutional metrics',
        '<b>PullPush Reddit archive</b><br>5 subreddits, 2008–2024',
        '<b>TEA cohort data</b><br>Texas high-school graduates, 2020–2023',
        '<b>THECB enrolment reports</b><br>fall undergraduate headcount (ground truth)'])
    agents = ''.join(f'<div class="box" style="background:#f0faf8;border-color:#127a73">{t}</div>' for t in [
        '<b>Economy</b>', '<b>Jobs Market</b>', '<b>University Reviews</b> (no LLM)', '<b>Technology &amp; Education Trends</b>',
        '<b>Financial Aid &amp; Fees</b>', '<b>High School Graduation</b>'])
    fc = ('<div class="box" style="background:#f3e8fa;border-color:#7b2ca3"><b>Forecasting agent</b><br>' + MODEL +
          '<br><br>Input: enrolment index (YEAR_-1 = 100.0) and the six sub-agent summaries, impact labels and confidences'
          '<br><br>Output (JSON): predicted index, confidence, reasoning, key factors, sub-agent weights, uncertainty range</div>'
          '<div class="box" style="background:#fdf2cc;border-color:#a8740f"><b>Back-translation (outside the LLM)</b><br>'
          'predicted index × previous fall headcount = forecast; scored against the THECB count (5 runs per forecast)</div>')
    snap = ('<div class="box" style="background:#fff8ec;border-color:#b9770e"><b>Frozen JSON snapshots</b><br>'
            'one file per source and year; data for the year before the target only</div>'
            '<div class="box" style="background:#fff8ec;border-color:#b9770e"><b>Enrolment history</b><br>'
            'converted to an index; head-counts never sent to the LLM</div>')
    html = (f'<style>{ARCH_CSS}</style><div class="grid"><div class="col">{src}</div><div class="big">&#10132;</div>'
            f'<div class="col">{snap}</div><div class="big">&#10132;</div><div class="col">{agents}</div>'
            f'<div class="big">&#10132;</div><div class="col">{fc}</div></div>'
            '<div class="band"><b>Masking at the API boundary</b> — every LLM request (sub-agents and forecaster) passes through one '
            'sanitizer: institution &rarr; Institution_&lt;X&gt;, years &rarr; YEAR_-k, cities &rarr; “a Texas metropolitan area”; '
            'an anonymization notice is added; each request and response is logged and checked for residual names and years.</div>')
    return html


async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(device_scale_factor=3, viewport={'width': 1300, 'height': 300})
        for name, (title, parts) in FIGS.items():
            html = f'<style>{CSS}</style><div class="top">{title}</div>{A}' + A.join(x for x in parts if x != A)
            await pg.set_content(f'<div id="w" style="display:inline-block;width:100%">{html}</div>')
            el = await pg.query_selector('body')
            await el.screenshot(path=str(OUT / f'{name}.png'))
            print('saved', name)
        await pg.set_viewport_size({'width': 1700, 'height': 300})
        await pg.set_content(arch())
        await pg.evaluate("document.body.style.height='auto'")
        el = await pg.query_selector('body')
        await el.screenshot(path=str(OUT / 'fig1_architecture.png'))
        print('saved fig1')
        await b.close()

asyncio.run(main())
