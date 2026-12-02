# Multi-agent LLM enrolment forecasting: code, data and results

This repository contains everything needed to check and reproduce the results reported in the paper:
the evaluation code, the enrolment ground truth, the frozen API snapshots used by the sub-agents,
the complete logged model outputs for both models, and the scripts that recompute every number,
table and figure.

## Contents

```
data/
  enrollment_fall_thecb.csv          Ground truth: fall undergraduate headcount, six universities, Fall 2007-2025.
                                     Each row names the THECB "Data Resources for LBB Performance Measures"
                                     edition it was taken from.
  Supabase Snippet High School Graduation Data (2020-2024).csv
                                     TEA county-level graduate counts used by the high-school agent.
  reddit/post_ids.csv                Identifiers and engagement counts of the archived Reddit posts
                                     (see "Reddit data" below).
multi_agent_system/                  The six sub-agents, the forecasting agent and the data fetchers.
  data_cache/                        Frozen College Scorecard and FRED (Texas) API responses.
rolling_predictions/                 Single-year predictor wrapper, anonymizer, and two plotting scripts
                                     reused for Figures 14-16.
masked_eval/
  run_masked.py                      Runs every experiment (masking is enforced at the API boundary).
  analyze.py                         Computes the statistical baselines and per-run summaries.
  compare_models.py                  Model comparison and tests -> model_comparison.json (canonical numbers).
  verify_paper_numbers.py            Recomputes every number quoted in the paper from the logged outputs.
  make_paper_figures.py              Regenerates Figures 8-16.
  paper_figures/                     All figures; make_diagrams.py renders Figures 1-7.
  results_sonnet55_v3/               Claude Sonnet 5.5 (primary model): all outputs and logs.
  results_sonnet5_v3/                Claude Sonnet 5: all outputs and logs.
  model_comparison.json, per_year_errors_models.csv, paper_numbers_check_v3.txt
```

Each results folder holds one JSONL file per experiment (`subagents`, `main`, `audit`, `audit_nonum`,
`probe`, `equal`, `ablation`, `rolling`, `reddit_random`), the statistical baselines (`baselines.csv`),
per-year errors, and `prompts_log.jsonl`: every request sent to the model (after masking) and every
response, with the automatic leak check for each request.

## Checking the reported numbers (no API key needed)

```bash
pip install -r requirements.txt
python3 masked_eval/compare_models.py          # writes model_comparison.json
python3 masked_eval/verify_paper_numbers.py    # prints every number used in the paper
python3 masked_eval/make_paper_figures.py      # regenerates Figures 8-16
```

`verify_paper_numbers.py` reproduces `paper_numbers_check_v3.txt` exactly, and `compare_models.py`
reproduces `model_comparison.json` exactly. Deleting a `baselines.csv` and running
`python3 masked_eval/analyze.py --out results_sonnet55_v3` recomputes the naive, drift, ARIMA, ETS and
Prophet baselines from the ground truth alone.

`summary.json` in each results folder was written during the original run. Its `unmasked_original_*`
and `masked_vs_unmasked` fields compare against earlier exploratory outputs, which are not part of this
release and are not used in the paper; the paper's masked-versus-unmasked comparison comes from the
incorrect-prior probe (`probe.jsonl`, prior change 0) via `compare_models.py`. If `analyze.py` is
re-run without those outputs, those fields are omitted and its bootstrap intervals can differ in the
second decimal place, because the random draws are consumed in a different order.

## Re-running the experiments

Copy `.env.example` to `.env` and add an Anthropic API key (and the optional data-API keys), then:

```bash
MASKED_MODEL=claude-sonnet-5-5 python3 masked_eval/run_masked.py --out my_run \
  --stages subagents,main,audit,probe,ablation,equal,rolling,audit_nonum,reddit_random --runs 5 --workers 3
```

Stages are resume-safe. The `subagents` stage reads the frozen snapshots in `multi_agent_system/data_cache`
first and calls the public APIs (College Scorecard, FRED, BLS) only for values not in the cache. Before
running, it checks the College Scorecard ID of each institution against the live API. Every later stage
reuses the sub-agent outputs in `subagents.jsonl`, so copying a released `subagents.jsonl` into a new
output folder re-runs the forecaster with exactly the inputs used in the paper. Model outputs vary
between calls, so a new run will not match the logged forecasts exactly.

## Reddit data

Raw Reddit post text and author names are not redistributed. `data/reddit/post_ids.csv` lists the
identifier, subreddit, creation time, score and comment count of every archived post (7,358 posts,
2008-2024), so the archive can be re-collected from PullPush. In the released logs, post titles and
bodies sent to the model are replaced by `[withheld]`, as are the example quotes the Reddit agent
returned. Post titles quoted or paraphrased in the agents' summaries are replaced by
`[post title withheld]`. To re-run the
Reddit agent, place the re-collected posts in
`multi_agent_system/data_fetchers/social_media_historical_raw_posts.json` with the structure
`{"posts_by_year": {"<year>": [{"id", "subreddit", "title", "selftext", "score", "num_comments"}, ...]}}`.
