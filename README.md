# New onboarding: did it improve retention?

**English** · [Русский](README.ru.md)

An interactive dashboard (Streamlit + Plotly) that walks through one product story,
from a randomized A/B test to causal inference without an experiment.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ab-test-causal.streamlit.app/)

**Live demo:** https://ab-test-causal.streamlit.app/ (Russian version: [?lang=ru](https://ab-test-causal.streamlit.app/?lang=ru))

The data are synthetic and the true effect is set in the generator in advance (**+1.7 pp to Retention D7**),
so every method can be checked honestly against the ground truth: you can see which methods recover it and which ones lie.

The app is bilingual: switch between English and Russian in the sidebar, or open it with `?lang=ru`.

## Tabs

| # | Question | What's inside |
|---|----------|---------------|
| 1 | How much data do we need? | Power calculator (MDE, α, power, CUPED), "MDE ↔ test duration" curve, SRM check (χ²) with a simulated logging bug, covariate balance (SMD) |
| 2 | Is there an effect, and how big is it? | Forest plot for primary, secondary and guardrail metrics; naive estimate vs. CUPED |
| 3 | Can we trust the result? | Peeking simulation on 3,000 A/A tests, novelty effect by day, multiple comparisons (Bonferroni, BH) |
| 4 | Who benefits the most? | CATE by segment and region vs. the true effects, uplift curve (S-learner) |
| 5 | What if we can't run an A/B test? | Diff-in-diff, propensity score matching, synthetic control and a naive comparison on one chart, against the truth and the A/B estimate |

Design principles: a chart title states the takeaway; every tab opens with a "Decision" card;
methodology lives in expandable sections; blue is test, teal is control, gray is background,
red means "danger" only.

## Screenshots

![Test design](screenshots/en/tab1.png)
![A/B result](screenshots/en/tab2.png)
![Pitfalls](screenshots/en/tab3.png)
![Heterogeneity](screenshots/en/tab4.png)
![Without an experiment](screenshots/en/tab5.png)

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. You can change the generator seed in the sidebar:
the whole story is recomputed on a new sample while the true effects stay the same.

Tests (ground truth vs. the generator, and "change the seed, switch the language, the numbers stay"):

```bash
pip install -r requirements-dev.txt
pytest
```

## Deploying to Streamlit Community Cloud

The app needs no secrets, data files or external services: all data are generated at startup
(about 6 seconds, ~400 MB of memory), and heavy computations are cached with `st.cache_data`.

1. Sign in to [share.streamlit.io](https://share.streamlit.io) with GitHub and click **Create app → Deploy a public app from GitHub**.
2. Repository: `algird42/AB_test`, Branch: `main`, Main file path: `app.py`.
3. Under **Advanced settings**, pick Python **3.12** (also tested on 3.13 and 3.14).
4. Choose an App URL such as `ab-test-causal.streamlit.app` and click **Deploy**.

Versions in `requirements.txt` are pinned (tested on Python 3.12–3.14) so the cloud build matches the local one.
The theme comes from `.streamlit/config.toml`. A free app goes to sleep after a period without visitors;
a button on the page wakes it up.

## Project structure

```
app.py           # UI: 5 tabs, charts, "Decision" cards
analysis.py      # statistics: power, SRM, CUPED, peeking, BH, CATE, uplift, DiD, PSM, synthetic control
data_gen.py      # synthetic data generator with known effects
i18n.py          # English / Russian strings and label translation
requirements.txt
tests/          # pytest: ground truth vs. generator, language switch keeps parameters
.streamlit/config.toml
```

## Synthetic worlds

- **Experiment:** 60,000 users over 14 days, 50/50 split. True effect by segment:
  new Android +4.0 pp, new iOS +2.5, returning Android +0.6, returning iOS +0.2 (+1.7 on average).
  The effect is added to each user's retention probability, which is then capped at 99.9%, so for the most
  engaged users part of it is cut off. The ground truth on the dashboard is therefore the expected difference
  the generator actually produces (`TRUE_ATE` ≈ 1.7166 pp), not the plain weighted sum of the set effects (1.7273 pp).
- **Novelty:** daily activity where the effect = a long-run +1 pp plus a decaying boost.
- **Regions:** 20 regions × 16 weeks; onboarding rolled out in 6 regions that already had higher retention
  (for DiD and synthetic control).
- **Self-selection:** users decide whether to take the tutorial, and the decision depends on latent engagement
  (for PSM and the naive comparison). The data only contain a noisy engagement proxy, so PSM leaves some bias:
  this is hidden confounding that matching can't fix.

## License

[MIT](LICENSE)
