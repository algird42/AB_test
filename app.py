"""Dashboard "New onboarding: did it improve retention?" - from an A/B test to causal inference.

Bilingual (English / Russian): switch in the sidebar or open with ?lang=ru.

Run:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import analysis as an
import data_gen as dg
from i18n import LANGS, lbl, num, tr

# ---------------------------------------------------------------- language
if "lang" not in st.session_state:
    st.session_state["lang"] = "ru" if st.query_params.get("lang") == "ru" else "en"

# ---------------------------------------------------------------- styling
TEST = "#257de0"      # test
CONTROL = "#00a888"   # control
GRAY = "#9aa0a6"      # background, not significant
INK = "#2b2f33"       # text, reference
MUTED = "#6b7075"
GRID = "#ececec"
DANGER = "#d93a3b"    # "danger" only
FONT = "Inter, -apple-system, Segoe UI, Roboto, sans-serif"

st.set_page_config(page_title=tr("Онбординг: A/B и causal inference", "Onboarding: A/B and causal inference"),
                   page_icon="📊", layout="wide")
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.decision {border-left: 4px solid #257de0; background: #f5f8fc; padding: 0.8rem 1.1rem;
           border-radius: 6px; margin: 0.2rem 0 1.2rem 0; font-size: 1.05rem; color: #2b2f33;}
.decision.warn {border-left-color: #d93a3b; background: #fdf5f5;}
.decision b.lbl {display:block; font-size: 0.75rem; letter-spacing: .06em; text-transform: uppercase;
                 color: #6b7075; margin-bottom: .2rem;}
.question {color:#6b7075; font-size: 1.0rem; margin-bottom: .3rem;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
</style>
""",
    unsafe_allow_html=True,
)

PP = tr("п.п.", "pp")


def pp(x: float, sign: bool = True) -> str:
    return f"{x * 100:+.1f}".replace("-", "−") if sign else f"{x * 100:.1f}"


def ci_txt(lo: float, hi: float) -> str:
    return f"[{pp(lo, False)}; {pp(hi, False)}]".replace("-", "−")


def decision(text: str, warn: bool = False) -> None:
    st.markdown(f'<div class="decision{" warn" if warn else ""}"><b class="lbl">{tr("Решение", "Decision")}</b>'
                f'{text}</div>', unsafe_allow_html=True)


def question(text: str) -> None:
    st.markdown(f"<div class='question'>{text}</div>", unsafe_allow_html=True)


def style(fig: go.Figure, title: str, height: int = 380, subtitle: str | None = None) -> go.Figure:
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:12px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(
        title=dict(text=t, x=0, xanchor="left", font=dict(size=16, color=INK)),
        font=dict(family=FONT, size=12, color=INK),
        plot_bgcolor="white", paper_bgcolor="white", height=height,
        margin=dict(l=10, r=20, t=70 if subtitle else 50, b=95),
        legend=dict(orientation="h", yanchor="top", y=-0.22, x=0, xanchor="left", font=dict(color=MUTED)),
        hoverlabel=dict(bgcolor="white", font=dict(family=FONT, color=INK)),
    )
    fig.update_xaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#d0d0d0", tickfont=dict(color=MUTED))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#d0d0d0", tickfont=dict(color=MUTED))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


# ---------------------------------------------------------------- data (cached, language-independent)
@st.cache_data(show_spinner=False)
def load(seed: int):
    e = dg.experiment(seed)
    return dict(
        exp=e,
        metrics=an.metric_table(e),
        cuped=an.cuped(e),
        smd=an.smd(e, "group", "Test"),
        novelty=an.novelty_effects(dg.novelty_panel(seed)),
        mult=an.multiple_tests(e),
        cate=an.cate_segments(e),
        uplift=an.uplift_curve(e, seed=seed),
        panel=dg.region_panel(seed),
        obs=dg.observational(seed),
    )


@st.cache_data(show_spinner=False)
def causal(seed: int):
    d = load(seed)
    panel = d["panel"]
    return dict(did=an.did(panel), trends=an.did_trends(panel), sc=an.synthetic_control(panel), psm=an.psm(d["obs"]))


@st.cache_data(show_spinner=False)
def peeking(alpha: float):
    return an.peeking_sim(alpha=alpha)


with st.sidebar:
    st.radio("Language / Язык", list(LANGS), format_func=LANGS.get, key="lang", horizontal=True)
    st.query_params["lang"] = st.session_state["lang"]
    st.markdown(tr("### Параметры симуляции", "### Simulation settings"))
    seed = st.number_input(tr("Seed генератора", "Generator seed"), 0, 10_000, 42, 1, key="seed",
                           help=tr("Сменить seed = прогнать всю историю на новой выборке. Истина остаётся той же.",
                                   "Change the seed to rerun the whole story on a new sample. The truth stays the same."))
    st.markdown(f"**{tr('Истинный эффект на Retention D7', 'True effect on Retention D7')}:** {pp(dg.TRUE_ATE)} {PP}")
    st.caption(tr("По сегментам: ", "By segment: ")
               + ", ".join(f"{lbl(s)} {p} {pp(t)}" for (s, p), t in dg.TRUE_TAU.items()))
    st.caption(tr(f"{num(dg.N_USERS)} пользователей, {dg.N_DAYS} дней набора, сплит 50/50.",
                  f"{num(dg.N_USERS)} users, {dg.N_DAYS} days of enrollment, 50/50 split."))
    st.divider()
    st.caption(tr("Данные синтетические: истинный эффект известен заранее, поэтому каждый метод можно сверить с ним.",
                  "The data are synthetic: the true effect is known in advance, so every method can be checked against it."))

with st.spinner(tr("Генерирую синтетические данные…", "Generating synthetic data…")):
    D = load(int(seed))
exp_df, M, CU = D["exp"], D["metrics"], D["cuped"]
TRUE = dg.TRUE_ATE

st.markdown(tr("## Новый онбординг: помог ли он удержанию?", "## New onboarding: did it improve retention?"))
question(tr("Одна история от рандомизированного теста до причинного вывода без эксперимента. "
            "Каждая вкладка отвечает на один вопрос.",
            "One story from a randomized test to causal inference without an experiment. "
            "Each tab answers one question."))
k1, k2, k3, k4 = st.columns(4)
k1.metric(tr("Retention D7, контроль", "Retention D7, control"), f"{pp(M.loc[0, 'control'], False)}%")
k2.metric(tr("Эффект (CUPED)", "Effect (CUPED)"), f"{pp(CU['CUPED']['est'])} {PP}",
          help=tr("95% ДИ ", "95% CI ") + ci_txt(CU['CUPED']['lo'], CU['CUPED']['hi']))
k3.metric(tr("Истинный эффект", "True effect"), f"{pp(TRUE)} {PP}",
          help=tr("Задан в генераторе данных", "Set in the data generator"))
k4.metric(tr("Пользователей в тесте", "Users in the test"), num(len(exp_df)))

tabs = st.tabs([tr("1 · Дизайн теста", "1 · Test design"), tr("2 · Результат A/B", "2 · A/B result"),
                tr("3 · Подводные камни", "3 · Pitfalls"), tr("4 · Гетерогенность", "4 · Heterogeneity"),
                tr("5 · Без эксперимента", "5 · Without an experiment")])
METHOD = tr("Методика", "Methodology")
WEEK = tr("Неделя", "Week")

# ================================================================= 1. Design
with tabs[0]:
    question(tr("Сколько данных нужно?", "How much data do we need?"))
    daily = len(exp_df) / dg.N_DAYS
    c_in, c_out = st.columns([1, 2], gap="large")
    with c_in:
        base = st.slider(tr("Базовый Retention D7, %", "Baseline Retention D7, %"), 5.0, 60.0, 25.0, 0.5, key="base") / 100
        mde = st.slider(f"MDE, {PP}", 0.5, 5.0, 2.0, 0.1, key="mde") / 100
        alpha = st.select_slider(tr("α (уровень значимости)", "α (significance level)"), [0.01, 0.025, 0.05, 0.1], 0.05,
                                 key="alpha")
        power = st.select_slider(tr("Мощность", "Power"), [0.7, 0.8, 0.85, 0.9, 0.95], 0.8, key="power")
        use_cuped = st.toggle(tr("Учесть CUPED", "Apply CUPED"), value=False, key="use_cuped",
                              help=tr(f"Снижение дисперсии на {CU['var_reduction']:.0%}, как в нашем тесте",
                                      f"Variance reduction of {CU['var_reduction']:.0%}, as in our test"))
    vr = CU["var_reduction"] if use_cuped else 0.0
    n_grp = an.sample_size(base, mde, alpha, power, vr)
    days = int(np.ceil(2 * n_grp / daily))
    with c_out:
        decision(tr(f"Чтобы заметить <b>{pp(mde)} п.п.</b> к Retention D7 при α = {alpha:g} и мощности {power:.0%}, "
                    f"нужно <b>{num(n_grp)}</b> пользователей на группу — это <b>{days} дн.</b> при трафике "
                    f"{num(daily)} в день.",
                    f"To detect <b>{pp(mde)} pp</b> in Retention D7 at α = {alpha:g} and {power:.0%} power, "
                    f"we need <b>{num(n_grp)}</b> users per group, which is <b>{days} days</b> at "
                    f"{num(daily)} users a day."))
        mdes = np.linspace(0.005, 0.05, 91)
        dd = np.array([2 * an.sample_size(base, m, alpha, power, vr) / daily for m in mdes])
        detect_14 = mdes[np.argmax(dd <= dg.N_DAYS)] if (dd <= dg.N_DAYS).any() else np.nan
        f = go.Figure()
        f.add_hrect(y0=0, y1=dg.N_DAYS, fillcolor="#f4f6f8", line_width=0, layer="below")
        f.add_trace(go.Scatter(x=mdes * 100, y=dd, mode="lines", line=dict(color=TEST, width=2),
                               name=tr("Нужно дней", "Days needed"),
                               customdata=np.c_[[an.sample_size(base, m, alpha, power, vr) for m in mdes]],
                               hovertemplate=tr("MDE %{x:.1f} п.п.<br>%{y:.0f} дн. · %{customdata[0]:,.0f} на группу",
                                                "MDE %{x:.1f} pp<br>%{y:.0f} days · %{customdata[0]:,.0f} per group")
                               + "<extra></extra>"))
        f.add_trace(go.Scatter(x=[mde * 100], y=[2 * n_grp / daily], mode="markers", name=tr("Ваш выбор", "Your choice"),
                               marker=dict(size=11, color=TEST, line=dict(color="white", width=2)),
                               hovertemplate=tr("Выбрано: %{x:.1f} п.п. → %{y:.0f} дн.",
                                                "Selected: %{x:.1f} pp → %{y:.0f} days") + "<extra></extra>"))
        f.add_annotation(x=4.8, y=dg.N_DAYS, text=tr(f"план: {dg.N_DAYS} дней", f"plan: {dg.N_DAYS} days"),
                         showarrow=False, yshift=10, font=dict(color=MUTED), xanchor="right")
        f.update_yaxes(title=tr("Дней теста", "Test duration, days"),
                       range=[0, max(2 * dg.N_DAYS, 2 * n_grp / daily * 1.2)])
        f.update_xaxes(title=tr("Минимальный детектируемый эффект, п.п.", "Minimum detectable effect, pp"))
        style(f, tr(f"За {dg.N_DAYS} дней тест надёжно заметит эффект от {pp(detect_14, False)} п.п.",
                    f"In {dg.N_DAYS} days the test reliably detects effects of {pp(detect_14, False)} pp and up"),
              subtitle=tr("Длительность растёт как 1/MDE²: вдвое меньший эффект — вчетверо дольше тест",
                          "Duration grows as 1/MDE²: half the effect means a test four times as long"), height=360)
        f.update_layout(showlegend=False)
        show(f)

    st.divider()
    c1, c2 = st.columns(2, gap="large")
    with c1:
        bug = st.toggle(tr("Симулировать баг логирования (теряем 3% теста)",
                           "Simulate a logging bug (lose 3% of the test group)"), value=False, key="log_bug")
        e = exp_df
        if bug:
            rng = np.random.default_rng(1)
            e = exp_df[~((exp_df["group"] == "Test") & (rng.random(len(exp_df)) < 0.03))]
        cnt = e.groupby(["day", "group"]).size().unstack()
        share = cnt["Test"] / cnt.sum(axis=1)
        na, nb = int(cnt["Test"].sum()), int(cnt["Control"].sum())
        p_srm = an.srm_test(na, nb)
        bad = p_srm < 0.001
        f = go.Figure()
        f.add_hline(y=50, line=dict(color=GRAY, dash="dash", width=1))
        f.add_trace(go.Scatter(x=share.index, y=share * 100, mode="lines+markers",
                               line=dict(color=DANGER if bad else TEST, width=2),
                               marker=dict(size=8), name=tr("Доля теста", "Test share"),
                               hovertemplate=tr("День %{x}: %{y:.1f}% в тесте", "Day %{x}: %{y:.1f}% in test")
                               + "<extra></extra>"))
        f.update_yaxes(range=[45, 55], title=tr("Доля теста, %", "Test share, %"))
        f.update_xaxes(title=tr("День набора", "Enrollment day"), dtick=2)
        title = (tr(f"Сплит сломан: χ² p = {p_srm:.1e}, результатам верить нельзя",
                    f"The split is broken: χ² p = {p_srm:.1e}, results can't be trusted") if bad
                 else tr(f"Сплит 50/50 соблюдён: χ² p = {p_srm:.2f}", f"The 50/50 split holds: χ² p = {p_srm:.2f}"))
        style(f, title, subtitle=tr(f"Тест {num(na)} · контроль {num(nb)}", f"Test {num(na)} · control {num(nb)}"),
              height=340)
        f.update_layout(showlegend=False)
        show(f)
    with c2:
        s = D["smd"].sort_values("smd", key=abs)
        mx = s["smd"].abs().max()
        f = go.Figure()
        f.add_vrect(x0=-0.1, x1=0.1, fillcolor="#f4f6f8", line_width=0, layer="below")
        f.add_vline(x=0, line=dict(color=GRAY, width=1))
        f.add_trace(go.Scatter(x=s["smd"], y=s["covariate"].map(lbl), mode="markers",
                               marker=dict(size=10, color=[DANGER if abs(v) > 0.1 else TEST for v in s["smd"]],
                                           line=dict(color="white", width=2)),
                               hovertemplate="%{y}: SMD = %{x:.3f}<extra></extra>"))
        f.update_xaxes(range=[-0.25, 0.25], title=tr("SMD (тест − контроль)", "SMD (test − control)"))
        style(f, tr(f"Группы сбалансированы: все |SMD| < 0.1 (макс. {mx:.3f})",
                    f"Groups are balanced: all |SMD| < 0.1 (max {mx:.3f})") if mx < 0.1
              else tr("Есть дисбаланс ковариат", "Covariates are imbalanced"),
              subtitle=tr("Серая зона — допустимый дисбаланс ±0.1", "Gray band: acceptable imbalance of ±0.1"),
              height=340)
        f.update_layout(showlegend=False)
        show(f)

    with st.expander(METHOD):
        st.markdown(tr(f"""
- **Размер выборки:** двусторонний z-тест для долей, $n = (z_{{1-α/2}} + z_{{1-β}})^2 · [p_0(1-p_0) + p_1(1-p_1)] / MDE^2$ на группу. С CUPED дисперсия умножается на $(1-ρ^2)$; в нашем тесте $1-ρ^2 ≈ {1 - CU['var_reduction']:.2f}$.
- **SRM (sample ratio mismatch):** χ²-тест фактического сплита против ожидаемого 50/50. Порог тревоги p < 0.001: при SRM рандомизация сломана, и любые эффекты подозрительны.
- **Баланс ковариат:** стандартизированная разница средних $(\\bar x_T - \\bar x_C)/\\sqrt{{(s_T^2+s_C^2)/2}}$; |SMD| < 0.1 считается хорошим балансом.
""", f"""
- **Sample size:** two-sided z-test for proportions, $n = (z_{{1-α/2}} + z_{{1-β}})^2 · [p_0(1-p_0) + p_1(1-p_1)] / MDE^2$ per group. With CUPED the variance is multiplied by $(1-ρ^2)$; in our test $1-ρ^2 ≈ {1 - CU['var_reduction']:.2f}$.
- **SRM (sample ratio mismatch):** χ² test of the observed split against the expected 50/50. Alarm threshold p < 0.001: with SRM the randomization is broken and any effect is suspect.
- **Covariate balance:** standardized mean difference $(\\bar x_T - \\bar x_C)/\\sqrt{{(s_T^2+s_C^2)/2}}$; |SMD| < 0.1 is considered good balance.
"""))

# ================================================================= 2. Result
with tabs[1]:
    question(tr("Есть ли эффект и насколько он велик?", "Is there an effect, and how big is it?"))
    key = M.iloc[0]
    gr = M[M["kind"] == "Guardrail"]
    gr_bad = gr[(gr["lo"] > 0)]  # for guardrails, "up" is bad
    ok = CU["CUPED"]["lo"] > 0 and gr_bad.empty
    bad_names = ", ".join(gr_bad["name"].map(lbl))
    decision(
        tr(f"Retention D7 <b>{pp(CU['CUPED']['est'])} п.п.</b> {ci_txt(CU['CUPED']['lo'], CU['CUPED']['hi'])} "
           f"(относительно {key['rel']:+.1%}), guardrail-метрики "
           + ("не просели → <b>катим</b>." if ok else f"просели ({bad_names}) → <b>не катим</b>."),
           f"Retention D7 <b>{pp(CU['CUPED']['est'])} pp</b> {ci_txt(CU['CUPED']['lo'], CU['CUPED']['hi'])} "
           f"({key['rel']:+.1%} relative), guardrail metrics "
           + ("held up → <b>ship it</b>." if ok else f"degraded ({bad_names}) → <b>don't ship</b>.")),
        warn=not ok)

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        order = ["Primary", "Secondary", "Guardrail"]
        m = M.assign(o=M["kind"].map(order.index)).sort_values(["o", "rel"], ascending=[False, True])
        labels = [f"{lbl(n)}  <span style='color:{MUTED}'>· {lbl(k)}</span>" for n, k in zip(m["name"], m["kind"])]

        def colour(r):
            if r["good"] == "down" and r["lo"] > 0:
                return DANGER
            if r["lo"] > 0 or r["hi"] < 0:
                return TEST
            return GRAY
        cols = [colour(r) for _, r in m.iterrows()]
        f = go.Figure()
        f.add_vline(x=0, line=dict(color=INK, width=1))
        for lab, (_, r), c in zip(labels, m.iterrows(), cols):
            f.add_trace(go.Scatter(x=[r["lo"] * 100, r["hi"] * 100], y=[lab, lab], mode="lines",
                                   line=dict(color=c, width=2), hoverinfo="skip", showlegend=False))
        f.add_trace(go.Scatter(
            x=m["rel"] * 100, y=labels, mode="markers", showlegend=False,
            marker=dict(size=11, color=cols, line=dict(color="white", width=2)),
            customdata=np.c_[m["lo"] * 100, m["hi"] * 100, m["control"], m["test"], m["p"]],
            hovertemplate=tr("%{y}<br>Эффект %{x:+.1f}% [%{customdata[0]:.1f}; %{customdata[1]:.1f}]"
                             "<br>Контроль %{customdata[2]:.4f} → тест %{customdata[3]:.4f}<br>p = %{customdata[4]:.4f}",
                             "%{y}<br>Effect %{x:+.1f}% [%{customdata[0]:.1f}; %{customdata[1]:.1f}]"
                             "<br>Control %{customdata[2]:.4f} → test %{customdata[3]:.4f}<br>p = %{customdata[4]:.4f}")
            + "<extra></extra>"))
        f.update_xaxes(title=tr("Относительный эффект, % (95% ДИ)", "Relative effect, % (95% CI)"), ticksuffix="%")
        style(f, tr(f"Ключевая метрика выросла на {key['rel']:.1%}, ни один guardrail не ухудшился",
                    f"The primary metric grew {key['rel']:.1%}, no guardrail got worse")
              if gr_bad.empty else tr("Guardrail-метрика ухудшилась", "A guardrail metric got worse"),
              subtitle=tr("Синий — значимо, серый — ≈ 0, красный — значимо хуже. Guardrail: влево — хорошо",
                          "Blue: significant, gray: ≈ 0, red: significantly worse. Guardrails: left is good"),
              height=400)
        show(f)
    with c2:
        rows = [("Naive", CU["Naive"]), ("CUPED", CU["CUPED"])]
        f = go.Figure()
        f.add_vline(x=TRUE * 100, line=dict(color=INK, dash="dot", width=1.5))
        f.add_annotation(x=TRUE * 100, y=1.0, yref="paper", text=tr(f"истина {pp(TRUE)}", f"truth {pp(TRUE)}"),
                         showarrow=False, yshift=8, font=dict(color=MUTED, size=11))
        for name, r in rows:
            c = TEST if name == "CUPED" else GRAY
            nm = lbl(name)
            f.add_trace(go.Scatter(x=[r["lo"] * 100, r["hi"] * 100], y=[nm] * 2, mode="lines",
                                   line=dict(color=c, width=6), hoverinfo="skip", showlegend=False))
            f.add_trace(go.Scatter(x=[r["est"] * 100], y=[nm], mode="markers", showlegend=False,
                                   marker=dict(size=13, color=c, line=dict(color="white", width=2)),
                                   hovertemplate=f"{nm}: {pp(r['est'])} {PP} {ci_txt(r['lo'], r['hi'])}<br>"
                                                 + tr("ширина ДИ", "CI width")
                                                 + f" {(r['hi'] - r['lo']) * 100:.2f} {PP}<extra></extra>"))
        f.update_xaxes(title=tr("Эффект на Retention D7, п.п.", "Effect on Retention D7, pp"))
        f.update_yaxes(range=[-0.7, 1.7])
        equiv = 1 / (1 - CU["var_reduction"]) - 1
        style(f, tr(f"CUPED сужает ДИ на {CU['reduction']:.0%}", f"CUPED narrows the CI by {CU['reduction']:.0%}"),
              subtitle=tr(f"Это как получить +{equiv:.0%} трафика бесплатно",
                          f"Like getting +{equiv:.0%} traffic for free"), height=400)
        show(f)

    with st.expander(tr("Таблица метрик", "Metrics table")):
        t = M[["name", "kind", "control", "test", "rel", "lo", "hi", "p"]].copy()
        t["name"], t["kind"] = t["name"].map(lbl), t["kind"].map(lbl)
        pct = [tr("Эффект, %", "Effect, %"), tr("ДИ низ, %", "CI low, %"), tr("ДИ верх, %", "CI high, %")]
        t.columns = [tr("Метрика", "Metric"), tr("Тип", "Type"), tr("Контроль", "Control"), tr("Тест", "Test"),
                     *pct, "p-value"]
        for c in pct:
            t[c] = (t[c] * 100).round(2)
        st.dataframe(t.round(4), hide_index=True, width="stretch")
    with st.expander(METHOD):
        st.markdown(tr(f"""
- **Относительный эффект** и его ДИ считаются дельта-методом: $Var(\\bar y_T/\\bar y_C)$ через линеаризацию отношения.
- **CUPED** в регрессионной форме: $Y = α + τ·T + θ·X_{{pre}} + ε$, где $X_{{pre}}$ — вовлечённость до теста, сегмент и платформа. Ковариаты измерены до рандомизации, поэтому оценка τ остаётся несмещённой, а дисперсия падает на {CU['var_reduction']:.0%}.
- Робастные стандартные ошибки (HC1).
- **Правило решения:** ключевая метрика значимо > 0 и ни одна guardrail-метрика не ухудшилась значимо.
""", f"""
- **Relative effect** and its CI use the delta method: $Var(\\bar y_T/\\bar y_C)$ via linearization of the ratio.
- **CUPED** in regression form: $Y = α + τ·T + θ·X_{{pre}} + ε$, where $X_{{pre}}$ is pre-test engagement, segment and platform. The covariates are measured before randomization, so the estimate of τ stays unbiased while the variance drops by {CU['var_reduction']:.0%}.
- Robust standard errors (HC1).
- **Decision rule:** the primary metric is significantly > 0 and no guardrail metric is significantly worse.
"""))

# ================================================================= 3. Pitfalls
with tabs[2]:
    question(tr("Можно ли верить результату?", "Can we trust the result?"))
    with st.spinner(tr("Симулирую 3000 A/A-тестов…", "Simulating 3,000 A/A tests…")):
        pk = peeking(0.05)
    nv = D["novelty"]
    mu = D["mult"]
    fpr14 = pk.loc[pk["day"] == 14, "peeking"].item()
    fpr28 = pk["peeking"].iloc[-1]
    early = nv.loc[nv["day"] <= 3, "effect"].mean()
    late = nv.loc[nv["day"] >= 15, "effect"].mean()
    n_raw, n_bh = int(mu["sig_raw"].sum()), int(mu["sig_bh"].sum())
    decision(tr(
        f"Результату можно верить, потому что мы <b>не подглядывали</b> (иначе ложных срабатываний было бы "
        f"{fpr14:.0%} вместо 5%), <b>не судили по первым дням</b> (новизна завышает эффект в {early / late:.1f} раза) "
        f"и <b>поправили на множественные сравнения</b> ({n_raw} «находок» без поправки против {n_bh} после BH).",
        f"We can trust the result because we <b>didn't peek</b> (otherwise the false positive rate would be "
        f"{fpr14:.0%} instead of 5%), <b>didn't judge by the first days</b> (novelty inflates the effect "
        f"{early / late:.1f}×) and <b>corrected for multiple comparisons</b> ({n_raw} \"findings\" uncorrected "
        f"vs. {n_bh} after BH)."))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        f = go.Figure()
        f.add_hline(y=5, line=dict(color=GRAY, dash="dash", width=1))
        f.add_trace(go.Scatter(x=pk["day"], y=pk["fixed"] * 100, mode="lines",
                               name=tr("Один взгляд в конце", "One look at the end"),
                               line=dict(color=GRAY, width=2),
                               hovertemplate=tr("День %{x}: %{y:.1f}% ложных срабатываний<extra>фиксированный горизонт</extra>",
                                                "Day %{x}: %{y:.1f}% false positives<extra>fixed horizon</extra>")))
        f.add_trace(go.Scatter(x=pk["day"], y=pk["peeking"] * 100, mode="lines",
                               name=tr("Смотрим каждый день", "Checking every day"),
                               line=dict(color=DANGER, width=2),
                               hovertemplate=tr("К дню %{x}: %{y:.1f}% A/A-тестов хоть раз «прокрасились»<extra>peeking</extra>",
                                                "By day %{x}: %{y:.1f}% of A/A tests were \"significant\" at least once"
                                                "<extra>peeking</extra>")))
        f.add_annotation(x=pk["day"].iloc[-1], y=fpr28 * 100, text=f"{fpr28:.0%}", showarrow=False, xshift=18,
                         font=dict(color=DANGER, size=13))
        f.update_yaxes(title=tr("Доля ложных срабатываний, %", "False positive rate, %"), rangemode="tozero")
        f.update_xaxes(title=tr("День теста", "Test day"))
        style(f, tr(f"Подглядывание каждый день: {fpr28:.0%} ложных срабатываний",
                    f"Peeking every day: {fpr28:.0%} false positives"),
              subtitle=tr("3000 A/A-тестов без эффекта, номинально — 5%", "3,000 A/A tests with no effect, nominal rate is 5%"),
              height=380)
        show(f)
    with c2:
        f = go.Figure()
        f.add_trace(go.Scatter(x=np.r_[nv["day"], nv["day"][::-1]], y=np.r_[nv["hi"], nv["lo"][::-1]] * 100,
                               fill="toself", fillcolor="rgba(37,125,224,0.12)", line=dict(width=0),
                               hoverinfo="skip", showlegend=False))
        f.add_trace(go.Scatter(x=nv["day"], y=nv["effect"] * 100, mode="lines+markers",
                               name=tr("Эффект дня", "Daily effect"),
                               line=dict(color=TEST, width=2), marker=dict(size=6),
                               hovertemplate=tr("День %{x}: %{y:+.2f} п.п.", "Day %{x}: %{y:+.2f} pp") + "<extra></extra>"))
        f.add_hline(y=nv["long_run"].iloc[0] * 100, line=dict(color=INK, dash="dot", width=1.5))
        f.add_annotation(x=nv["day"].iloc[-1], y=nv["long_run"].iloc[0] * 100,
                         text=tr("долгосрочный эффект", "long-run effect"),
                         showarrow=False, yshift=10, xanchor="right", font=dict(color=MUTED))
        f.add_vrect(x0=0.5, x1=3.5, fillcolor="#fdf0f0", line_width=0, layer="below")
        f.update_yaxes(title=tr("Эффект на долю активных, п.п.", "Effect on active share, pp"))
        f.update_xaxes(title=tr("День после показа онбординга", "Days since seeing the onboarding"))
        style(f, tr(f"Первые 3 дня эффект завышен в {early / late:.1f} раза: это новизна",
                    f"In the first 3 days the effect is inflated {early / late:.1f}×: that's novelty"),
              subtitle=tr("Эффект затухает к ~10-му дню, решение — по стабильному участку",
                          "The effect fades by ~day 10; decide on the stable stretch"), height=380)
        f.update_layout(showlegend=False)
        show(f)

    m = len(mu)
    f = go.Figure()
    f.add_trace(go.Scatter(x=mu["rank"], y=mu["bh_thr"], mode="lines", name=tr("Порог BH (FDR 5%)", "BH threshold (FDR 5%)"),
                           line=dict(color=TEST, width=2), hoverinfo="skip"))
    f.add_hline(y=0.05, line=dict(color=GRAY, dash="dash", width=1))
    f.add_hline(y=0.05 / m, line=dict(color=INK, dash="dot", width=1))
    f.add_annotation(x=m, y=np.log10(0.05), text=tr("p = 0.05 без поправки", "p = 0.05 uncorrected"), showarrow=False,
                     yshift=9, xanchor="right", font=dict(color=MUTED))
    f.add_annotation(x=m, y=np.log10(0.05 / m), text=tr(f"Бонферрони 0.05/{m}", f"Bonferroni 0.05/{m}"), showarrow=False,
                     yshift=9, xanchor="right", font=dict(color=MUTED))
    colors = [TEST if b else (DANGER if r else GRAY) for b, r in zip(mu["sig_bh"], mu["sig_raw"])]
    f.add_trace(go.Scatter(
        x=mu["rank"], y=mu["p"].clip(lower=1e-12), mode="markers", name=tr("Проверка (метрика × срез)", "Check (metric × slice)"),
        marker=dict(size=10, color=colors, symbol=["circle-open" if n else "circle" for n in mu["true_null"]],
                    line=dict(width=2, color=colors)),
        customdata=np.c_[mu["metric"].map(lbl), mu["slice"].map(lbl),
                         mu["true_null"].map({True: tr("истинный эффект = 0", "true effect = 0"),
                                              False: tr("эффект есть", "real effect")})],
        hovertemplate="%{customdata[0]} · %{customdata[1]}<br>p = %{y:.2g}<br>%{customdata[2]}<extra></extra>"))
    f.update_yaxes(type="log", title=tr("p-value (лог. шкала)", "p-value (log scale)"))
    f.update_xaxes(title=tr("Ранг p-value", "p-value rank"))
    lost = n_raw - n_bh
    style(f, tr(f"Из {m} проверок {n_raw} значимы без поправки, {n_bh} — после BH",
                f"Of {m} checks, {n_raw} are significant uncorrected and {n_bh} after BH"),
          subtitle=tr(f"Красные — {lost} «находок», которые исчезают после поправки. Полые — метрики, где истинного эффекта нет",
                      f"Red: {lost} \"findings\" that vanish after correction. Hollow: metrics with no true effect"),
          height=380)
    show(f)

    with st.expander(METHOD):
        st.markdown(tr("""
- **Peeking:** 3000 A/A-тестов по 1000 пользователей в группе в день, z-тест каждый день. Считаем долю тестов, где p < 0.05 случилось хотя бы раз к дню *t*. Лечится фиксированным горизонтом или последовательными методами (mSPRT, always-valid p-values, alpha spending).
- **Новизна:** доля активных пользователей на *t*-й день после показа онбординга. Истинный эффект = долгосрочный + затухающая экспонента; решение принимаем по стабильному участку или по когортам, давно увидевшим изменение.
- **Множественные сравнения:** 7 метрик × 5 срезов = 35 проверок. Бонферрони контролирует FWER (строго), Бенджамини–Хохберг — FDR (мягче, рекомендуется для исследовательских срезов).
""", """
- **Peeking:** 3,000 A/A tests with 1,000 users per group per day and a z-test every day. We count the share of tests where p < 0.05 happened at least once by day *t*. The fix is a fixed horizon or sequential methods (mSPRT, always-valid p-values, alpha spending).
- **Novelty:** share of active users on day *t* after seeing the onboarding. True effect = long-run effect + a decaying exponential; decide on the stable stretch or on cohorts that saw the change long ago.
- **Multiple comparisons:** 7 metrics × 5 slices = 35 checks. Bonferroni controls the FWER (strict), Benjamini–Hochberg controls the FDR (softer, recommended for exploratory slices).
"""))

# ================================================================= 4. Heterogeneity
with tabs[3]:
    question(tr("Кому онбординг помогает больше всего?", "Who benefits from the onboarding the most?"))
    cate = D["cate"]
    seg = cate[cate["group"] == "Segment × platform"].sort_values("est")
    top = seg.iloc[-1]
    top_lbl = lbl(top["label"])
    zero = seg[(seg["lo"] < 0) & (seg["hi"] > 0)]
    zero_lbl = ", ".join(zero["label"].map(lbl))
    curve, auuc = D["uplift"]
    total = curve["uplift"].iloc[-1]
    at30 = np.interp(0.3, curve["frac"], curve["uplift"])
    decision(tr(f"Эффект сосредоточен у сегмента <b>{top_lbl}</b>: {pp(top['est'])} п.п. {ci_txt(top['lo'], top['hi'])}"
                + (f"; у сегмента «{zero_lbl}» эффект неотличим от нуля" if len(zero) else "")
                + ". Онбординг важнее всего для новых пользователей — их и приоритизируем.",
                f"The effect is concentrated in the <b>{top_lbl}</b> segment: {pp(top['est'])} pp "
                f"{ci_txt(top['lo'], top['hi'])}"
                + (f"; for \"{zero_lbl}\" the effect is indistinguishable from zero" if len(zero) else "")
                + ". Onboarding matters most for new users, so they are the priority."))
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        c = cate.copy()
        c["o"] = c["group"].map({"Region": 0, "Segment × platform": 1})
        c = c.sort_values(["o", "est"])
        labels = [f"{lbl(l)}  <span style='color:{MUTED}'>· n={num(n)}</span>" for l, n in zip(c["label"], c["n"])]
        f = go.Figure()
        f.add_vline(x=0, line=dict(color=INK, width=1))
        f.add_vline(x=TRUE * 100, line=dict(color=GRAY, dash="dash", width=1))
        f.add_annotation(x=TRUE * 100, y=1.0, yref="paper",
                         text=tr(f"средний эффект {pp(TRUE)}", f"average effect {pp(TRUE)}"), showarrow=False,
                         yshift=8, font=dict(color=MUTED, size=11))
        for lab, (_, r) in zip(labels, c.iterrows()):
            col = TEST if r["lo"] > 0 else GRAY
            f.add_trace(go.Scatter(x=[r["lo"] * 100, r["hi"] * 100], y=[lab, lab], mode="lines",
                                   line=dict(color=col, width=2), hoverinfo="skip", showlegend=False))
        f.add_trace(go.Scatter(x=c["est"] * 100, y=labels, mode="markers", name=tr("Оценка CATE", "CATE estimate"),
                               marker=dict(size=11, color=[TEST if v > 0 else GRAY for v in c["lo"]],
                                           line=dict(color="white", width=2)),
                               customdata=np.c_[c["lo"] * 100, c["hi"] * 100, c["true"] * 100],
                               hovertemplate=tr("%{y}<br>Оценка %{x:+.2f} п.п. [%{customdata[0]:.2f}; %{customdata[1]:.2f}]"
                                                "<br>Истина %{customdata[2]:+.2f}",
                                                "%{y}<br>Estimate %{x:+.2f} pp [%{customdata[0]:.2f}; %{customdata[1]:.2f}]"
                                                "<br>Truth %{customdata[2]:+.2f}") + "<extra></extra>"))
        f.add_trace(go.Scatter(x=c["true"] * 100, y=labels, mode="markers", name=tr("Истинный эффект", "True effect"),
                               marker=dict(size=10, symbol="diamond-open", color=INK, line=dict(width=1.5)),
                               hovertemplate=tr("Истина %{x:+.2f} п.п.", "Truth %{x:+.2f} pp") + "<extra></extra>"))
        f.add_hline(y=3.5, line=dict(color=GRID, width=1))
        f.update_xaxes(title=tr("Эффект на Retention D7, п.п. (95% ДИ)", "Effect on Retention D7, pp (95% CI)"))
        style(f, tr(f"Эффект сосредоточен у сегмента «{top_lbl}»", f"The effect is concentrated in \"{top_lbl}\""),
              subtitle=tr("Сверху сегменты, снизу регионы (там истинный эффект одинаков)",
                          "Segments on top, regions below (where the true effect is the same)"),
              height=430)
        show(f)
    with c2:
        f = go.Figure()
        f.add_trace(go.Scatter(x=curve["frac"] * 100, y=curve["random"], mode="lines",
                               name=tr("Случайный таргетинг", "Random targeting"),
                               line=dict(color=GRAY, dash="dash", width=1.5),
                               hovertemplate=tr("Топ-%{x:.0f}%: +%{y:.0f} удержанных<extra>случайно</extra>",
                                                "Top %{x:.0f}%: +%{y:.0f} retained<extra>random</extra>")))
        f.add_trace(go.Scatter(x=curve["frac"] * 100, y=curve["uplift"], mode="lines",
                               name=tr("Модель uplift", "Uplift model"),
                               line=dict(color=TEST, width=2),
                               hovertemplate=tr("Топ-%{x:.0f}%: +%{y:.0f} удержанных<extra>модель</extra>",
                                                "Top %{x:.0f}%: +%{y:.0f} retained<extra>model</extra>")))
        f.update_xaxes(title=tr("Топ-% пользователей по прогнозу uplift", "Top % of users by predicted uplift"),
                       ticksuffix="%")
        f.update_yaxes(title=tr("Доп. удержанные пользователи", "Extra retained users"), rangemode="tozero")
        rnd30 = np.interp(0.3, curve["frac"], curve["random"])
        style(f, tr(f"Топ-30% по модели дают в {at30 / rnd30:.1f} раза больше прироста, чем случайные 30%",
                    f"The model's top 30% bring {at30 / rnd30:.1f}× the uplift of a random 30%"),
              subtitle=tr("Uplift-кривая на отложенной половине теста", "Uplift curve on the held-out half of the test"),
              height=430)
        show(f)

    with st.expander(METHOD):
        st.markdown(tr("""
- **CATE по сегментам:** разница долей внутри сегмента с 95% ДИ. Ромбы — истинный эффект из генератора. Регионы показывают, как выглядит «гетерогенность» из шума: в генераторе эффект по регионам одинаков.
- **Uplift-кривая:** S-learner — логистическая регрессия с взаимодействиями «тритмент × признаки», uplift = P(Y|T=1,X) − P(Y|T=0,X). Обучение на 50% данных, кривая на оставшихся 50%. Ось Y — сколько дополнительных удержанных пользователей даёт показ онбординга топ-k% по прогнозу.
- Сегменты выбраны **до** анализа. Поиск сегментов post-hoc требует поправки на множественные сравнения (см. вкладку 3).
""", """
- **CATE by segment:** difference in proportions within a segment with a 95% CI. Diamonds show the true effect from the generator. Regions show what "heterogeneity" from pure noise looks like: in the generator the effect is the same in every region.
- **Uplift curve:** S-learner, a logistic regression with treatment × feature interactions, uplift = P(Y|T=1,X) − P(Y|T=0,X). Trained on 50% of the data, the curve is computed on the other 50%. The Y axis shows how many extra users are retained by showing the onboarding to the predicted top k%.
- Segments were chosen **before** the analysis. Post-hoc segment hunting needs a multiple-comparisons correction (see tab 3).
"""))

# ================================================================= 5. Without an experiment
with tabs[4]:
    question(tr("А если A/B провести нельзя?", "What if we can't run an A/B test?"))
    with st.spinner(tr("Считаю методы без эксперимента…", "Running the non-experimental methods…")):
        C = causal(int(seed))
    di, sc, ps = C["did"], C["sc"], C["psm"]
    ab = CU["CUPED"]
    NAIVE = tr("Наивное сравнение", "Naive comparison")
    rows = [
        (tr("A/B-тест (CUPED)", "A/B test (CUPED)"), ab, tr("эталон", "benchmark")),
        ("Diff-in-diff", di, tr("регионы, 6 из 20", "regions, 6 of 20")),
        ("Synthetic control", sc, tr("регион A против синтетики", "region A vs. its synthetic twin")),
        ("Propensity score matching", ps, tr("сами выбрали онбординг", "self-selected into onboarding")),
        (NAIVE, ps["naive"], tr("прошли vs не прошли", "took vs. didn't take")),
    ]
    covers = {n: r["lo"] <= TRUE <= r["hi"] for n, r, _ in rows}
    naive_x = ps["naive"]["est"] / TRUE
    decision(tr(
        f"Без эксперимента эффект восстанавливают <b>diff-in-diff</b> ({pp(di['est'])} п.п.) и <b>synthetic control</b> "
        f"({pp(sc['est'])} п.п.). PSM даёт {pp(ps['est'])} п.п.: он убирает только наблюдаемый конфаундинг. "
        f"<b>Наивное сравнение завышает эффект в {naive_x:.0f} раз</b> — так выглядит ошибка, которую "
        f"и должен ловить аналитик.",
        f"Without an experiment, <b>diff-in-diff</b> ({pp(di['est'])} pp) and <b>synthetic control</b> "
        f"({pp(sc['est'])} pp) recover the effect. PSM gives {pp(ps['est'])} pp: it only removes observed "
        f"confounding. <b>The naive comparison overstates the effect {naive_x:.0f}×</b>, which is exactly the "
        f"kind of error an analyst should catch."))

    xmax = max(r["hi"] for n, r, _ in rows if n != NAIVE) * 100 + 1.0
    f = go.Figure()
    f.add_vline(x=0, line=dict(color=GRID, width=1))
    f.add_vline(x=TRUE * 100, line=dict(color=INK, dash="dot", width=1.5))
    f.add_vline(x=ab["est"] * 100, line=dict(color=TEST, dash="dash", width=1.5))
    f.add_annotation(x=TRUE * 100, y=1.0, yref="paper", text=tr(f"истина {pp(TRUE)}", f"truth {pp(TRUE)}"),
                     showarrow=False, yshift=8, xanchor="right", font=dict(color=MUTED, size=11))
    f.add_annotation(x=ab["est"] * 100, y=1.0, yref="paper", text=f"A/B {pp(ab['est'])}", showarrow=False, yshift=8,
                     xanchor="left", font=dict(color=TEST, size=11))
    ylabels = [f"<b>{n}</b><br><span style='color:{MUTED};font-size:11px'>{d}</span>" for n, _, d in rows][::-1]
    for (n, r, d), yl in zip(rows[::-1], ylabels):
        col = INK if n.startswith("A/B") else (TEST if covers[n] else DANGER)
        lo, hi, est = r["lo"] * 100, r["hi"] * 100, r["est"] * 100
        off = est > xmax
        f.add_trace(go.Scatter(x=[min(lo, xmax), min(hi, xmax)], y=[yl, yl], mode="lines",
                               line=dict(color=col, width=3), hoverinfo="skip", showlegend=False))
        f.add_trace(go.Scatter(
            x=[min(est, xmax)], y=[yl], mode="markers+text" if off else "markers", showlegend=False,
            marker=dict(size=14, color=col, symbol="triangle-right" if off else "circle", line=dict(color="white", width=2)),
            text=[f"{pp(r['est'])} {PP} →"] if off else None, textposition="middle left",
            textfont=dict(color=DANGER, size=12),
            hovertemplate=f"{n}: {pp(r['est'])} {PP} {ci_txt(r['lo'], r['hi'])}<br>"
                          + (tr("ДИ накрывает истину", "CI covers the truth") if covers[n]
                             else tr("ДИ НЕ накрывает истину", "CI does NOT cover the truth")) + "<extra></extra>"))
    f.update_xaxes(title=tr("Оценка эффекта на Retention D7, п.п. (95% ДИ)", "Estimated effect on Retention D7, pp (95% CI)"),
                   range=[-0.5, xmax + 0.3])
    n_ok = sum(covers[n] for n, _, _ in rows[1:])
    style(f, tr(f"{n_ok} из 4 методов без эксперимента попадают в истину; наивное сравнение врёт в {naive_x:.0f} раз",
                f"{n_ok} of 4 non-experimental methods hit the truth; the naive comparison is off {naive_x:.0f}×"),
          subtitle=tr("Синий — 95% ДИ накрывает истинный эффект, красный — нет. Точка вне шкалы — стрелка с подписью",
                      "Blue: the 95% CI covers the true effect, red: it doesn't. Off-scale points are labeled arrows"),
          height=430)
    show(f)

    st.markdown(tr("#### Diff-in-diff: регионы, где онбординг раскатили без рандомизации",
                   "#### Diff-in-diff: regions where onboarding was rolled out without randomization"))
    c1, c2 = st.columns([3, 2], gap="large")
    tr_ = C["trends"]
    with c1:
        f = go.Figure()
        f.add_vrect(x0=dg.LAUNCH_WEEK - 0.5, x1=dg.N_WEEKS + 0.5, fillcolor="#f4f6f8", line_width=0, layer="below")
        f.add_annotation(x=dg.LAUNCH_WEEK - 0.4, y=1, yref="paper", text=tr("запуск", "launch"), showarrow=False,
                         xanchor="left", yshift=-6, font=dict(color=MUTED))
        f.add_trace(go.Scatter(x=tr_["week"], y=tr_["control"] * 100, name=tr("Без онбординга (14)", "Without onboarding (14)"),
                               mode="lines+markers", line=dict(color=CONTROL, width=2), marker=dict(size=6),
                               hovertemplate=f"{WEEK} %{{x}}: %{{y:.2f}}%<extra>"
                                             + tr("контрольные регионы", "control regions") + "</extra>"))
        f.add_trace(go.Scatter(x=tr_["week"], y=tr_["treated"] * 100, name=tr("С онбордингом (6)", "With onboarding (6)"),
                               mode="lines+markers", line=dict(color=TEST, width=2), marker=dict(size=6),
                               hovertemplate=f"{WEEK} %{{x}}: %{{y:.2f}}%<extra>"
                                             + tr("регионы запуска", "launch regions") + "</extra>"))
        post = tr_[tr_["week"] >= dg.LAUNCH_WEEK - 1]
        f.add_trace(go.Scatter(x=post["week"], y=post["counterfactual"] * 100, name=tr("Контрфакт", "Counterfactual"),
                               mode="lines", line=dict(color=TEST, width=1.5, dash="dash"),
                               hovertemplate=f"{WEEK} %{{x}}: %{{y:.2f}}%<extra>"
                                             + tr("без онбординга было бы", "without onboarding") + "</extra>"))
        f.update_yaxes(title="Retention D7, %")
        f.update_xaxes(title=WEEK, dtick=1)
        style(f, tr(f"Тренды до запуска параллельны, после — разрыв {pp(di['est'])} п.п.",
                    f"Trends are parallel before launch, then a gap of {pp(di['est'])} pp opens"),
              subtitle=tr(f"Сравнение «в лоб» после запуска дало бы {pp(di['naive_post'])} п.п.: регионы запуска изначально сильнее",
                          f"A head-on post-launch comparison would give {pp(di['naive_post'])} pp: launch regions were stronger to begin with"),
              height=380)
        show(f)
    with c2:
        st.markdown(tr(f"""
**Оценка:** {pp(di['est'])} п.п. {ci_txt(di['lo'], di['hi'])}

Регионы запуска выбирали не случайно: в них удержание и так на ~3 п.п. выше. Сравнение после запуска смешивает
эффект с этим уровнем. DiD вычитает разницу «до», поэтому уровень уходит, и остаётся только эффект — при условии,
что без онбординга тренды шли бы параллельно.
""", f"""
**Estimate:** {pp(di['est'])} pp {ci_txt(di['lo'], di['hi'])}

Launch regions were not picked at random: their retention was already ~3 pp higher. A post-launch comparison mixes
the effect with that level gap. DiD subtracts the pre-launch difference, so the level gap drops out and only the
effect remains, provided that without the onboarding the trends would have stayed parallel.
"""))

    st.markdown(tr("#### Propensity score matching: пользователи сами выбирали обучение",
                   "#### Propensity score matching: users chose the tutorial themselves"))
    c1, c2 = st.columns(2, gap="large")
    with c1:
        d = ps["ps"]
        stages = ["Before matching", "After matching"]
        f = make_subplots(rows=1, cols=2, subplot_titles=[lbl(s) for s in stages], shared_yaxes=True,
                          horizontal_spacing=0.06)
        for j, stage in enumerate(stages, start=1):
            for g, col in [("Did not take", CONTROL), ("Took onboarding", TEST)]:
                x = d[(d["stage"] == stage) & (d["group"] == g)]["ps"]
                f.add_trace(go.Histogram(x=x, histnorm="probability density", name=lbl(g), opacity=0.55,
                                         marker=dict(color=col), xbins=dict(start=0, end=1, size=0.025),
                                         showlegend=j == 1, legendgroup=g,
                                         hovertemplate=f"{lbl(g)}<br>" + tr("скор", "score") + " %{x}<br>"
                                                       + tr("плотность", "density") + " %{y:.2f}<extra></extra>"), 1, j)
        f.update_layout(barmode="overlay")
        f.update_xaxes(title="Propensity score")
        style(f, tr("После матчинга распределения скоров совпадают", "After matching the score distributions overlap"),
              subtitle=tr(f"Сматчено {ps['matched_share']:.1%} прошедших онбординг (калипер 0.2 SD logit)",
                          f"{ps['matched_share']:.1%} of onboarding takers matched (caliper 0.2 SD of logit)"),
              height=360)
        f.update_annotations(font=dict(size=12, color=MUTED), yshift=4)
        f.update_layout(margin=dict(t=100, b=110), legend=dict(y=-0.3))
        show(f)
    with c2:
        b, a = ps["smd_before"].copy(), ps["smd_after"].copy()
        b["covariate"], a["covariate"] = b["covariate"].map(lbl), a["covariate"].map(lbl)
        order_ = b.reindex(b["smd"].abs().sort_values().index)["covariate"]
        f = go.Figure()
        f.add_vrect(x0=-0.1, x1=0.1, fillcolor="#f4f6f8", line_width=0, layer="below")
        f.add_vline(x=0, line=dict(color=GRAY, width=1))
        bb, aa = b.set_index("covariate").loc[order_], a.set_index("covariate").loc[order_]
        for cov in order_:
            f.add_trace(go.Scatter(x=[bb.loc[cov, "smd"], aa.loc[cov, "smd"]], y=[cov, cov], mode="lines",
                                   line=dict(color=GRID, width=2), hoverinfo="skip", showlegend=False))
        f.add_trace(go.Scatter(x=bb["smd"], y=order_, mode="markers", name=tr("До", "Before"),
                               marker=dict(size=10, color=GRAY, symbol="circle-open", line=dict(width=2)),
                               hovertemplate="%{y}: " + tr("SMD до", "SMD before") + " = %{x:.3f}<extra></extra>"))
        f.add_trace(go.Scatter(x=aa["smd"], y=order_, mode="markers", name=tr("После", "After"),
                               marker=dict(size=10, color=TEST, line=dict(color="white", width=2)),
                               hovertemplate="%{y}: " + tr("SMD после", "SMD after") + " = %{x:.3f}<extra></extra>"))
        f.update_xaxes(title=tr("Стандартизированная разница", "Standardized difference"))
        style(f, tr(f"Матчинг убрал дисбаланс: макс. |SMD| {b['smd'].abs().max():.2f} → {a['smd'].abs().max():.2f}",
                    f"Matching removed the imbalance: max |SMD| {b['smd'].abs().max():.2f} → {a['smd'].abs().max():.2f}"),
              subtitle=tr("Love plot. Но баланс по наблюдаемым ≠ баланс по ненаблюдаемым",
                          "Love plot. But balance on observables ≠ balance on unobservables"), height=360)
        show(f)
    st.markdown(tr(f"""
**Оценка PSM:** {pp(ps['est'])} п.п. {ci_txt(ps['lo'], ps['hi'])} против наивных {pp(ps['naive']['est'])} п.п.
Матчинг убрал бо́льшую часть смещения, но не всё: настоящая причина выбора — латентная вовлечённость, а мы видим только её
шумный индикатор «вовлечённость до теста». Остаток — скрытый конфаундинг, который PSM в принципе не лечит.
""", f"""
**PSM estimate:** {pp(ps['est'])} pp {ci_txt(ps['lo'], ps['hi'])} vs. a naive {pp(ps['naive']['est'])} pp.
Matching removed most of the bias, but not all of it: the real driver of the choice is latent engagement, and we only
see a noisy proxy for it, "pre-test engagement". What remains is hidden confounding, which PSM fundamentally can't fix.
"""))

    st.markdown(tr("#### Synthetic control: один регион против взвешенной смеси доноров",
                   "#### Synthetic control: one region vs. a weighted blend of donors"))
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        s = sc["series"]
        f = go.Figure()
        f.add_vrect(x0=dg.LAUNCH_WEEK - 0.5, x1=dg.N_WEEKS + 0.5, fillcolor="#f4f6f8", line_width=0, layer="below")
        f.add_trace(go.Scatter(x=s["week"], y=s["synthetic"] * 100, name=tr("Синтетический регион A", "Synthetic region A"),
                               mode="lines", line=dict(color=GRAY, width=2, dash="dash"),
                               hovertemplate=f"{WEEK} %{{x}}: %{{y:.2f}}%<extra>"
                                             + tr("контрфакт", "counterfactual") + "</extra>"))
        f.add_trace(go.Scatter(x=s["week"], y=s["actual"] * 100, name=tr("Регион A (факт)", "Region A (actual)"),
                               mode="lines+markers", line=dict(color=TEST, width=2), marker=dict(size=6),
                               hovertemplate=f"{WEEK} %{{x}}: %{{y:.2f}}%<extra>"
                                             + tr("факт", "actual") + "</extra>"))
        f.update_yaxes(title="Retention D7, %")
        f.update_xaxes(title=WEEK, dtick=1)
        n_pl = len(sc["placebo"])
        style(f, tr(f"После запуска факт обгоняет синтетику на {pp(sc['est'])} п.п.",
                    f"After launch the actual series beats the synthetic one by {pp(sc['est'])} pp"),
              subtitle=tr(f"Плацебо-тест по {n_pl} донорам: p = {sc['p']:.2f} (минимально возможный {1 / (n_pl + 1):.2f})",
                          f"Placebo test over {n_pl} donors: p = {sc['p']:.2f} (smallest possible {1 / (n_pl + 1):.2f})"),
              height=360)
        show(f)
    with c2:
        w = sc["weights"][sc["weights"] > 0.01]
        f = go.Figure(go.Bar(x=w.values, y=[lbl(i) for i in w.index], orientation="h",
                             marker=dict(color=TEST, cornerradius=4),
                             hovertemplate="%{y}: " + tr("вес", "weight") + " %{x:.1%}<extra></extra>"))
        f.update_yaxes(autorange="reversed")
        f.update_xaxes(tickformat=".0%", title=tr("Вес в синтетике", "Weight in the synthetic control"))
        style(f, tr(f"Синтетика собрана из {len(w)} регионов-доноров", f"The synthetic control blends {len(w)} donor regions"),
              height=360)
        show(f)

    with st.expander(METHOD):
        st.markdown(tr(f"""
- **Наблюдательные миры** сгенерированы с тем же истинным эффектом {pp(TRUE)} п.п., но без рандомизации.
- **Diff-in-diff:** двусторонние фиксированные эффекты, `retention ~ post_treat + C(region) + C(week)`, ошибки кластеризованы по регионам (20 кластеров). Ключевое допущение — параллельные тренды; проверяется визуально на периоде до запуска.
- **PSM:** логистическая регрессия на сегмент, платформу, регион, возраст и вовлечённость до теста; 1:1 ближайший сосед по logit скора с возвращением, калипер 0.2 SD. Оценивается ATT; SE — по парным разностям (упрощение для прототипа).
- **Synthetic control:** веса доноров ≥ 0, сумма 1, подгонка по периоду до запуска на центрированных рядах (регион запуска выше всех доноров по уровню). ДИ — ±1.96 SD плацебо-эффектов доноров, p-value — ранговый плацебо-тест.
- **Наивное сравнение:** среднее у прошедших обучение минус среднее у остальных — смешивает эффект с самоотбором вовлечённых.
""", f"""
- **Observational worlds** are generated with the same true effect of {pp(TRUE)} pp, but without randomization.
- **Diff-in-diff:** two-way fixed effects, `retention ~ post_treat + C(region) + C(week)`, errors clustered by region (20 clusters). The key assumption is parallel trends, checked visually on the pre-launch period.
- **PSM:** logistic regression on segment, platform, region, age and pre-test engagement; 1:1 nearest neighbor on the logit of the score with replacement, caliper 0.2 SD. Estimates the ATT; SE from paired differences (a simplification for the prototype).
- **Synthetic control:** donor weights ≥ 0 summing to 1, fitted on the pre-launch period using demeaned series (the launch region sits above every donor in level). CI is ±1.96 SD of donor placebo effects; the p-value comes from a rank placebo test.
- **Naive comparison:** mean among tutorial takers minus mean among everyone else, which mixes the effect with self-selection of engaged users.
"""))

st.caption(tr("Прототип на синтетических данных · Streamlit + Plotly · все расчёты воспроизводимы по seed.",
              "Prototype on synthetic data · Streamlit + Plotly · every result is reproducible from the seed."))
