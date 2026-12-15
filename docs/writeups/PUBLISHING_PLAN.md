# Publishing plan for the undercut study

Goal: put one honest, reproducible piece of F1 strategy analysis in front of people who hire ML staff in motorsport.

## What to publish

`docs/writeups/undercut_label_study.md` as a standalone post (about 1,800 words, three figures). The lead is a modest, checkable result:
head-to-head undercut success is almost entirely a function of the gap, and the "position after five laps" label mostly measures
other cars' stops. Keep the limits section in the post. It is the part a team engineer will check first.

## Before posting (owner: Red)

1. Run the full pipeline on your own machine once (`make ingest`, `uv run python scripts/undercut_study.py`, `uv run python scripts/render_undercut_writeup.py`) and confirm the numbers match `docs/writeups/data/undercut_study.json`. OpenF1 is a live API, so small differences are possible; if any appear, publish your numbers.
2. Remove or clearly caveat `docs/writeups/2024_monaco_strategy.md` and the three `retrospective_*.md` files. Their numbers do not all trace to committed code, and the simulator they use does worse than "finish where you started" on two of the three races.
3. Make sure the README opens with the question and the headline result, not the architecture. A suggested order: question, result with intervals, baselines, what does not work, data provenance, how to reproduce.
4. Tag a release (for example `undercut-study-v1`) so the post can link to an immutable commit.

## Where to post (in order)

1. A personal blog or GitHub Pages (permanent home; link to the tagged commit and the three figures).
2. LinkedIn: a short post with the success-vs-gap figure and one sentence on the label finding. Link the blog. Tag no one at a team.
3. r/F1Technical or a similar technical forum: post the method and ask what a real strategy group would check. Expect corrections and answer them in the repo.
4. A short message to a few strategy or data people you can reach honestly, with the link and the limits. Do not claim the result is what teams do internally.

## Tone

State what was measured, then what was not. Say "among attempts the rival answered", not "undercuts work under 1.6 s". Report the bounds table.
Do not name or imply endorsement by any team. Credit FastF1 and OpenF1 as data sources and note their licences before posting.

## What would make a second post stronger

- Real-time intervals instead of lap-end clocks, and 2020 and 2022 once the data is reachable.
- Rival-response timing as a survival model. The rival's answer is the biggest source of variation in the outcome.
- A decision framing with explicit costs, which needs a payoff you can defend. This post deliberately does not claim one.
