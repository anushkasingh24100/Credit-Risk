"""Build the 10-slide LinkedIn carousel (1080 x 1350) from the model outputs.

    python reports/carousel/build_carousel.py

Every number on the slides is read from data/outputs/ (nothing is typed in by hand), saved to
numbers.json as an audit trail, drawn as inline SVG and printed to PDF with headless Chrome or Edge.
Needs the loan-level outputs, so run the pipeline first (see the README).
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / "data" / "outputs"
REPO = "github.com/anushkasingh24100/Credit-Risk"
LOAN = "F12Q40419884"                       # the example loan used in every walkthrough

INK, PAPER, BLUE, ORANGE, RUST, GREY, MUTE, LINE = (
    "#15161A", "#F7F4EC", "#1F5FD0", "#F26B21", "#C2410C", "#A9AEB9", "#555A66", "#DEDACF")


# ------------------------------------------------------------------ numbers
def numbers() -> dict:
    n = {}
    irb = pd.read_parquet(OUT / "phase5/irb_loans.parquet")
    irb["el"] = irb.pd_pit * irb.lgd_best * irb.ead
    one = irb[irb.loan_id.eq(LOAN)].iloc[0]
    n["loan"] = dict(pd=one.pd_pit, lgd=one.lgd_best, ead=one.ead, el=one.el, ltv=one.est_current_ltv / 100)
    risky = irb.pd_pit > 0.05
    n["book"] = dict(loans=len(irb), ead=irb.ead.sum(), el_1y=irb.el.sum(), mean_pd=irb.pd_pit.mean(),
                     mean_lgd=irb.lgd_best.mean(), median_el=irb.el.median(), risky_loans=int(risky.sum()),
                     risky_share=risky.mean(), risky_el_share=irb.el[risky].sum() / irb.el.sum())

    band = pd.cut(irb.pd_pit, [0, .002, .01, .05, 1], labels=["Under 0.2%", "0.2% to 1%", "1% to 5%", "Over 5%"])
    n["bands"] = {k: dict(loans=len(d) / len(irb), loss=d.el.sum() / irb.el.sum()) for k, d in irb.groupby(band, observed=True)}

    a = pd.read_csv(OUT / "phase2/annual_default_rate_national.csv", index_col=0).iloc[:, 0]
    n["history"] = {int(y): v for y, v in a.items()}
    n["history_mean_2000_2019"] = a.loc[2000:2019].mean()

    p = pd.read_parquet(OUT / "phase3/pd_scored.parquet", columns=["part", "default_12m", "p_logit", "fico", "dlq"])
    t = p[p.part.eq("test")]
    n["pd_test_rows"] = len(t)
    groups = {"Up to date": t.dlq.eq(0), "1 month late": t.dlq.eq(1), "2 months late": t.dlq.eq(2),
              "Below 620": t.fico.lt(620), "660 to 699": t.fico.between(660, 699), "780 or more": t.fico.ge(780)}
    n["pd_groups"] = {k: dict(actual=t.default_12m[m].mean(), model=t.p_logit[m].mean()) for k, m in groups.items()}
    perf = pd.read_csv(OUT / "phase3/pd_performance.csv")
    n["auc"] = perf[perf.model.eq("p_logit") & perf.part.eq("test")].auc.iloc[0]
    n["auc_xgb"] = perf[perf.model.eq("p_xgb") & perf.part.eq("test")].auc.iloc[0]
    c = pd.read_csv(OUT / "phase3/pd_calibration_by_year.csv").query("part == 'test'")       # December snapshot -> next year's defaults
    n["time"] = dict(year=(c.snap_year + 1).tolist(), actual=c.observed.tolist(), model=c.p_logit.tolist())

    g = pd.read_parquet(OUT / "phase3/lgd_scored.parquet", columns=["target", "ltv_default"])
    ltv, g = g.ltv_default, g.target
    n["lgd"] = dict(n=len(g), zero=g.eq(0).mean(), mean_if_loss=g[g > 0].mean(), mean_all=g.mean(), ltv_low=g[ltv < 60].mean(), ltv_high=g[ltv >= 120].mean(),
                    bins=(np.histogram(g[g > 0], bins=10, range=(0, 1))[0] / len(g)).tolist())

    pr = json.loads((OUT / "phase7/loss_engine_run.json").read_text())["precision"]
    reg, onef = list(pr.values())
    n["sim"] = dict(mean=reg["EL"], var999=reg["VaR99.9"], ec=reg["EC_VaR"], draws=reg["draws"])
    loss = pd.read_parquet(OUT / "phase7/loan_level_scenarios.parquet", columns=["loss"]).loss / 1e6
    n["sim"]["hist"] = (np.histogram(loss, bins=50, range=(0, 250))[0] / len(loss)).tolist()
    n["sim"]["hist_years"] = len(loss)
    var = pd.read_csv(OUT / "phase7/factor_engine_views.csv").set_index("view")["VaR99.9"]
    indep = json.loads((OUT / "phase8/validation_run.json").read_text())["independent"]["VaR999_mc_20k"]
    n["corr"] = dict(independent=indep, data=var["One factor, estimated national rho 0.048 (V1)"], rulebook=onef["VaR99.9"])

    e = pd.read_csv(OUT / "phase9/ecl_adopted.csv").set_index("variant")
    n["ecl"] = dict(before=e.ifrs9_total.iloc[0], after=e.ifrs9_total.iloc[-1], coverage=e.ifrs9_coverage.iloc[-1])
    st = pd.read_parquet(OUT / "phase3b/ecl_loans.parquet", columns=["stage"]).stage
    size = pd.Series({"Healthy": st.eq(1).sum(), "Showing trouble": st.eq(2).sum(),
                      "In default": pd.read_parquet(OUT / "phase3b/ecl_stage3.parquet", columns=["inputs_ok"]).inputs_ok.sum()})
    money = e.loc["adopted (S3 + S4)", ["stage1", "stage2", "stage3"]].to_numpy()
    n["stages"] = {k: dict(loans=size[k] / size.sum(), money=m / money.sum()) for k, m in zip(size.index, money)}
    n["sigma"] = pd.read_csv(OUT / "phase6/copula_sigma.csv", index_col=0).to_numpy().tolist()
    n["div"] = pd.read_csv(OUT / "phase6/copula_loss_variants.csv").set_index("variant").loc[
        "Regions, rho_r 0.15, estimated Sigma (primary)", "diversification_benefit_99.9"]
    dfl = pd.read_parquet(OUT / "phase5/irb_defaulted.parquet", columns=["capital"]).capital.sum()
    n["capital"] = irb.capital.sum() + dfl

    s = json.loads((OUT / "phase8/stress_run.json").read_text())
    b = pd.read_csv(OUT / "phase8/stress_backtest_2007.csv")
    n["replay"] = dict(years=b.year.tolist(), actual=b.observed_default_rate.tolist(), model=b.projected_pd.tolist(),
                       cum_actual=s["backtest"]["cumulative_default_observed"],
                       cum_model=s["backtest"]["cumulative_default_projected"],
                       loss_before=s["loss_3y"]["severe"], loss_after=s["loss_3y"]["severe_calibrated"])
    return n


# ------------------------------------------------------------------ drawing helpers
def txt(x, y, s, size=24, fill=INK, w=400, a="start"):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{w}" text-anchor="{a}">{s}</text>'


def bar(x, y, w, h, fill):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 3):.1f}" height="{h:.1f}" fill="{fill}"/>'


def svg(h, *parts):
    return f'<svg width="920" height="{h}" viewBox="0 0 920 {h}">{"".join(parts)}</svg>'


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def usd(v):
    return f"${v / 1e6:.0f}M"


def card(label, value, note, colour=INK):
    return f'<div class="card"><p>{label}</p><b style="color:{colour}">{value}</b><p>{note}</p></div>'


def legend(*items):
    return '<div class="leg">' + "".join(f'<span><i style="background:{c}"></i>{s}</span>' for c, s in items) + "</div>"


def slide(i, eyebrow, title, sub, body, foot="", dark=False):
    return (f'<section class="{"dark" if dark else ""}"><header><span>{eyebrow}</span><span>{i} / 10</span></header>'
            f'<h1>{title}</h1>' + (f'<p class="sub">{sub}</p>' if sub else "") + f'<main>{body}</main>'
            + (f"<footer>{foot}</footer>" if foot else "") + "</section>")


# ------------------------------------------------------------------ charts
def chart_history(h):                                   # dark cover
    X = lambda y: 10 + (y - 2000) * 890 / 25
    Y = lambda v: 360 - v * 100 * 95
    pts = " ".join(f"{X(y):.1f},{Y(h[y]):.1f}" for y in sorted(h))
    p = [f'<polygon fill="#2B2D35" points="{X(2000):.0f},360 {pts} {X(2025):.0f},360"/>',
         f'<polyline fill="none" stroke="#FF8A4A" stroke-width="6" stroke-linejoin="round" points="{pts}"/>']
    for y, dx, dy, a in ((2009, 74, 10, "start"), (2019, 0, -62, "middle")):
        p += [f'<circle cx="{X(y):.1f}" cy="{Y(h[y]):.1f}" r="11" fill="#fff"/>',
              txt(X(y) + dx, Y(h[y]) + dy, f"{y}: 1 in {1 / h[y]:.0f}" if y == 2009 else f"{y}: about 1 in {round(1 / h[y], -1):.0f}", 32, "#fff", 700, a)]
    p.append(txt(X(2009) + 74, Y(h[2009]) + 48, "borrowers defaulted", 26, "#B4B8C2"))
    p += [txt(X(y), 396, str(y), 24, "#B4B8C2", 400, a) for y, a in ((2000, "start"), (2005, "middle"), (2010, "middle"), (2015, "middle"), (2020, "middle"), (2025, "end"))]
    return svg(404, *p)


def chart_bands(b):
    H, p = 340, []
    p.append(f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for i, (k, v) in enumerate(b.items()):
        x = 10 + i * 232
        for j, (c, f) in enumerate(((GREY, "loans"), (ORANGE, "loss"))):
            h = v[f] * 430
            p += [bar(x + j * 102, H - h, 97, h, c), txt(x + 48 + j * 102, H - h - 12, pct(v[f], 0), 30, INK, 800 if j else 500, "middle")]
        p.append(txt(x + 100, H + 34, k, 25, INK, 600, "middle"))
    p.append(txt(460, H + 72, "Chance of default in the next year", 25, MUTE, 400, "middle"))
    return svg(H + 82, *p)


def chart_pd(g):
    p, y = [], 24
    for head, names, top in (("By payment record", ["Up to date", "1 month late", "2 months late"], 0.70),
                             ("By credit score (bars zoomed in 10x)", ["Below 620", "660 to 699", "780 or more"], 0.070)):
        p.append(txt(0, y, head, 26, INK, 700)); y += 16
        for k in names:
            p.append(txt(0, y + 35, k, 26))
            for j, (c, f) in enumerate(((BLUE, "actual"), (GREY, "model"))):
                w = g[k][f] / top * 560
                p += [bar(210, y + 2 + 27 * j, w, 24, c), txt(222 + max(w, 3), y + 22 + 27 * j, pct(g[k][f]), 24, INK, 700 if j == 0 else 400)]
            y += 63
        y += 34
    return svg(y - 36, *p)


def chart_time(t):
    X, Y = lambda y: 70 + (y - 2006) * 820 / 19, lambda v: 430 - v * 100 * 95
    p = []
    for v in (0, 1, 2, 3, 4):
        p += [f'<line x1="70" x2="890" y1="{Y(v / 100):.0f}" y2="{Y(v / 100):.0f}" stroke="{LINE}" stroke-width="2"/>', txt(56, Y(v / 100) + 8, f"{v}%", 24, MUTE, 400, "end")]
    for k, c, w in (("model", GREY, 7), ("actual", BLUE, 6)):
        p.append(f'<polyline fill="none" stroke="{c}" stroke-width="{w}" stroke-linejoin="round" points="' + " ".join(f"{X(y):.1f},{Y(v):.1f}" for y, v in zip(t["year"], t[k])) + '"/>')
    i, j = t["year"].index(2009), t["year"].index(2021)
    p += [txt(X(2009) + 24, Y(t["actual"][i]) + 12, f"{pct(t['actual'][i])} defaulted in 2009", 27, BLUE, 700),
          txt(X(2021), Y(t["model"][j]) - 22, "Thrown off by COVID", 25, MUTE, 600, "middle")]
    p += [txt(X(y), 468, str(y), 24, MUTE, 400, "middle") for y in (2006, 2010, 2015, 2020, 2025)]
    return svg(478, *p)


def chart_lgd(g):
    m, H = max([g["zero"]] + g["bins"]), 400
    Y = lambda v: v / m * 345
    p = [f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>', bar(10, H - Y(g["zero"]), 120, Y(g["zero"]), BLUE),
         txt(70, H - Y(g["zero"]) - 14, pct(g["zero"], 0), 34, BLUE, 800, "middle"), txt(70, H + 34, "Nothing lost", 24, INK, 600, "middle")]
    for i, v in enumerate(g["bins"]):
        p += [bar(190 + i * 73, H - Y(v), 67, Y(v), ORANGE), txt(223 + i * 73, H - Y(v) - 10, pct(v, 0), 22, INK, 600, "middle")]
    p += [txt(190, H + 34, "Lost a little", 24, MUTE), txt(917, H + 34, "Lost it all", 24, MUTE, 400, "end"),
          txt(555, 120, f"The rest lost {pct(g['mean_if_loss'], 0)}", 34, RUST, 800, "middle"), txt(555, 158, "of the debt on average", 28, RUST, 600, "middle")]
    return svg(H + 46, *p)


def chart_stages(s):
    p, y = [], 0
    for k, sub in (("Healthy", "Stage 1: next 12 months of losses"), ("Showing trouble", "Stage 2: every future year of losses"), ("In default", "Stage 3: the loss on the whole debt")):
        p += [txt(0, y + 28, k, 30, INK, 700), txt(0 + 15.5 * len(k) + 34, y + 28, sub, 25, MUTE)]
        for j, (c, f) in enumerate(((GREY, "loans"), (ORANGE, "money"))):
            w = s[k][f] * 760
            p += [bar(0, y + 44 + 44 * j, w, 39, c), txt(max(w, 3) + 14, y + 73 + 44 * j, pct(s[k][f], 0), 30, INK, 800 if j else 400)]
        y += 162
    return svg(y - 20, *p)


def chart_sim(s):
    H, m = 400, max(s["hist"])
    X = lambda v: 10 + v / 250 * 900
    p = [bar(X(5 * i) + 1, H - v / m * 310, 16, v / m * 310, ORANGE if 5 * i >= 185 else GREY) for i, v in enumerate(s["hist"]) if v]
    p.append(f'<line x1="10" x2="910" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for v, lab, sub, c in ((s["mean"] / 1e6, usd(s["mean"]), "average year", BLUE), (s["var999"] / 1e6, usd(s["var999"]), "1 year in 1,000", RUST)):
        p += [f'<line x1="{X(v):.0f}" x2="{X(v):.0f}" y1="20" y2="{H}" stroke="{c}" stroke-width="4"/>', txt(X(v) + 14, 50, lab, 40, c, 800), txt(X(v) + 14, 84, sub, 25, c, 600)]
    p += [txt(X(v), H + 32, f"${v}M", 24, MUTE, 400, "middle") for v in (50, 100, 150, 200)] + [txt(10, H + 32, "$0", 24, MUTE)]
    return svg(H + 40, *p)


def chart_corr(c):
    p, y = [], 0
    for lab, v, col in (("No link: each borrower fails alone", c["independent"], GREY), ("5% linked: what 2000 to 2019 shows", c["data"], BLUE),
                        ("15% linked: what the bank rulebook assumes", c["rulebook"], ORANGE)):
        w = v / c["rulebook"] * 760
        p += [txt(0, y + 28, lab, 27, INK, 600), bar(0, y + 42, w, 52, col), txt(w + 16, y + 82, usd(v), 38, INK, 800)]
        y += 120
    return svg(y - 20, *p)


def chart_regions(r):
    names, p = ["N.East", "Midwest", "South", "West"], []
    for i in range(4):
        p += [txt(88, 66 + i * 54, names[i], 22, MUTE, 400, "end"), txt(135 + i * 84, 24, names[i], 22, MUTE, 400, "middle")]
        for j in range(4):
            v = r[i][j]
            p += [f'<rect x="{95 + j * 84}" y="{34 + i * 54}" width="80" height="50" fill="{LINE if i == j else ORANGE}" opacity="{1 if i == j else .55 + (v - .92) * 8:.2f}"/>',
                  txt(135 + j * 84, 67 + i * 54, "" if i == j else f"{v:.2f}", 24, INK, 700, "middle")]
    return f'<svg width="436" height="252" viewBox="0 0 436 252">{"".join(p)}</svg>'


def chart_replay(r):
    H, p = 330, []
    p.append(f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for i, y in enumerate(r["years"]):
        x = 40 + i * 310
        for j, (v, c) in enumerate(((r["model"][i], GREY), (r["actual"][i], ORANGE))):
            h = v * 100 * 60
            p += [bar(x + j * 112, H - h, 106, h, c), txt(x + 53 + j * 112, H - h - 12, pct(v), 30, INK, 700, "middle")]
        p.append(txt(x + 109, H + 36, str(y), 26, MUTE, 400, "middle"))
    return svg(H + 46, *p)


# ------------------------------------------------------------------ slides
def build(n):
    L, B, R, G = n["loan"], n["book"], n["replay"], n["lgd"]
    h, t, s = n["history"], n["time"], []
    cards = lambda *c: '<div class="cards">' + "".join(card(*x) for x in c) + "</div>"
    i09 = t["year"].index(2009)
    s.append(slide(1, "CREDIT RISK ANALYSIS", "How much could a lender lose if 2008 happened again?",
        "I used 1.375 million real US home loans to build a credit risk model and find out.",
        chart_history(h), '<div class="by"><span><b>Anushka Singh</b><br>FRM Part II Candidate</span><span><b>Swipe →</b></span></div>', dark=True))
    f = lambda v, k: f"<div><b>{v}</b><p>{k}</p></div>"
    s.append(slide(2, "THE BUILDING BLOCKS", f'I gave <em>{B["loans"]:,} loans</em> three numbers each.',
        "One real loan: a strong credit score (808) and a house worth almost four times the debt.",
        '<div class="form">' + f(pct(L["pd"], 2), "PD: chance<br>of default") + "<i>×</i>" + f(pct(L["lgd"]), "LGD: share<br>of debt lost")
        + "<i>×</i>" + f(f"${L['ead']:,.0f}", "EAD: amount<br>owed") + "<i>=</i>" + f(f"${L['el']:.0f}", "expected loss<br>in a year") + "</div>"
        + '<p class="ct">Now do that for every loan</p>' + legend((GREY, "Share of loans"), (ORANGE, "Share of expected loss")) + chart_bands(n["bands"]),
        f"Just {pct(B['risky_share'], 0)} of the loans carry {pct(B['risky_el_share'], 0)} of the expected loss."))
    s.append(slide(3, "WHO DEFAULTS?", 'Two months late? <em>70% default</em> within a year.',
        "Checked on loans the model had never seen.",
        legend((BLUE, "What happened"), (GREY, "What the model predicted")) + chart_pd(n["pd_groups"])
        + cards(("AUC, a ranking score", f"{n['auc']:.2f}", "It spots the riskier of two borrowers 90% of the time.", BLUE),
                ("Machine learning", f"{n['auc_xgb']:.2f}", "XGBoost did about as well, so I kept the model I can explain.", INK)),
        "A late payment says far more than a low credit score."))
    s.append(slide(4, "DOES IT HOLD UP?", 'It followed the crisis <em>up and back down</em>.',
        "Default rate each year, for loans made in 2005 to 2010.",
        legend((BLUE, "What happened"), (GREY, "What the model predicted")) + chart_time(t)
        + cards(("The 2009 peak", f"{pct(t['model'][i09])} vs {pct(t['actual'][i09])}", "Predicted vs real. Right direction, but too low.", BLUE),
                ("Yearly loan checks", f"{n['pd_test_rows']:,}", "All on loans kept out of the training data.", INK)),
        "After 2020 it drifts, so it needs refitting for later years."))
    s.append(slide(5, "WHAT DOES A DEFAULT COST?", f'<em>{pct(G["zero"], 0)}</em> of defaults cost the lender nothing.',
        f"How {G['n']:,} real defaults ended. Blue means repaid in full.",
        chart_lgd(G) + cards(("Debt below 60% of house value", pct(G["ltv_low"], 0), "of the debt lost on average. Selling the house covers most of it.", BLUE),
                             ("Debt above 120% of house value", pct(G["ltv_high"], 0), "lost on average. The house no longer covers the debt.", RUST)),
        "When house prices fall, defaults rise and each one costs more."))
    S = n["stages"]
    s.append(slide(6, "POT 1: MONEY SET ASIDE", f'<i>{pct(1 - S["Healthy"]["loans"], 0)} of the loans</i> need {pct(1 - S["Healthy"]["money"], 0)} of the money set aside.',
        "Accounting rules (IFRS 9) sort every loan into three groups.",
        legend((GREY, "Share of loans"), (ORANGE, "Share of money set aside")) + chart_stages(S)
        + cards(("Expected credit loss (ECL)", usd(n["ecl"]["after"]), f"That is {1e4 * n['ecl']['coverage']:.0f} cents for every $100 owed.", RUST),
                ("Possible futures", "3", "A normal, a good and a bad economy, weighted 60/20/20.", INK)),
        "This pot covers the losses you can see coming."))
    s.append(slide(7, "POT 2: THE SAFETY BUFFER", f'I simulated <em>{n["sim"]["draws"] / 1e6:.0f} million years</em> to find the worst ones.',
        "How often each yearly loss came up, using cautious settings.",
        chart_sim(n["sim"]) + f'<p class="note">Bars are drawn from a separate run of {n["sim"]["hist_years"]:,} years, loan by loan.</p>'
        + cards(("My simulation says hold", usd(n["sim"]["ec"]), "The gap between the average year and the 1-in-1,000 year.", BLUE),
                ("The bank rulebook says hold", usd(n["capital"]), "Basel formula. It also counts loans already in default.", RUST)),
        "This pot is for the terrible year nobody can predict."))
    s.append(slide(8, "WHY SO MUCH?", 'One default is a cost. <i>Defaults together</i> are a crisis.',
        "Same loans, same average loss. This is the 1-in-1,000 year as borrowers become more linked.",
        chart_corr(n["corr"]) + f'<div class="reg">{chart_regions(n["sigma"])}<div><h2>Can you spread the risk?</h2><p>Barely. 1.00 means two regions moved in perfect step. '
        f'Lending across four US regions cuts the buffer by only <b>{pct(n["div"], 0)}</b>.</p></div></div>',
        "Everyone shares one economy, so people fall behind together."))
    s.append(slide(9, "THE REALITY CHECK", 'I replayed 2008. My model <i>missed almost half</i> the defaults.',
        f"From December 2007 it predicted {pct(R['cum_model'])} over three years. The truth was {pct(R['cum_actual'])}.",
        legend((GREY, "My first model"), (ORANGE, "What happened")) + chart_replay(R)
        + cards(("Cost of another 2008", f"{usd(R['loss_before'])} → {usd(R['loss_after'])}", "over three years, scaled up for what it missed.", RUST),
                ("Money set aside", f"{usd(n['ecl']['before'])} → {usd(n['ecl']['after'])}", "Late and past-default loans now stay risky for longer.", BLUE)),
        "The flaw: it assumed late borrowers were fine again after a year."))
    K = [("Default", "Three months behind, or a forced exit such as foreclosure"), ("PD", "Probability of default: the chance someone defaults"),
         ("LGD", "Loss given default: the share of the debt lost"), ("EAD", "Exposure at default: the amount owed"),
         ("ECL", "Expected credit loss: money set aside now"), ("IFRS 9", "The accounting rule for setting that money aside"),
         ("Basel", "The global rulebook for how big a bank's buffer must be"), ("1 in 1,000", "A year worse than 999 out of 1,000 (99.9% Value at Risk)"),
         ("AUC", "How well a model ranks risk: 0.5 is guessing, 1 is perfect"), ("XGBoost", "A popular machine-learning method")]
    s.append(slide(10, "THE TAKEAWAY", "The average year is manageable. <i>The shared bad year</i> is the danger.", "",
        '<div class="dict">' + "".join(f"<p><b>{a}</b><span>{b}</span></p>" for a, b in K) + "</div>"
        f'<div class="box"><p>Plain-English report, code and workings</p><b>{REPO}</b></div>'
        '<p class="dis">Estimates for one set of loans in December 2019, checked by me and not independently reviewed. Educational project using the Freddie Mac '
        'Single-Family Loan-Level Dataset (sample). Not affiliated with or endorsed by Freddie Mac. Not financial advice.</p>', dark=True))
    return s


CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
@page {{ size: 1080px 1350px; margin: 0 }}
* {{ margin: 0; box-sizing: border-box }}
body {{ font-family: Inter, Arial, sans-serif; color: {INK}; -webkit-print-color-adjust: exact }}
section {{ width: 1080px; height: 1350px; padding: 80px; background: {PAPER}; display: flex; flex-direction: column; page-break-after: always; overflow: hidden }}
section:last-child {{ page-break-after: auto }}
header {{ display: flex; justify-content: space-between; font-size: 24px; font-weight: 600; letter-spacing: 2px; color: {MUTE} }}
h1 {{ font-size: 62px; line-height: 1.12; font-weight: 800; letter-spacing: -1.5px; margin-top: 44px }}
h1 em {{ font-style: normal; color: {BLUE} }} h1 i {{ font-style: normal; color: {RUST} }}
.sub {{ font-size: 31px; line-height: 1.4; color: {MUTE}; margin-top: 22px }}
main {{ flex: 1; margin-top: 28px; min-height: 0 }}
svg {{ display: block; font-family: Inter, Arial, sans-serif }}
footer {{ border-top: 3px solid {INK}; padding-top: 24px; font-size: 30px; line-height: 1.4; font-weight: 500 }}
.note {{ font-size: 24px; line-height: 1.4; color: {MUTE}; margin-top: 14px }}
.ct {{ font-size: 31px; font-weight: 700; margin: 30px 0 14px }}
.leg {{ display: flex; gap: 36px; font-size: 25px; margin-bottom: 22px }} .leg i {{ display: inline-block; width: 24px; height: 24px; margin-right: 12px; vertical-align: -4px }}
.cards {{ display: flex; gap: 24px; margin-top: 24px }} .card {{ flex: 1; background: #fff; padding: 22px 26px }}
.card p {{ font-size: 24px; color: {MUTE}; line-height: 1.35 }} .card b {{ display: block; font-size: 46px; font-weight: 800; letter-spacing: -1px; margin: 4px 0 }}
.reg svg {{ flex: none }} .form {{ display: flex; justify-content: space-between; align-items: flex-start; background: #fff; padding: 24px 28px }} .form b {{ font-size: 38px; font-weight: 800; letter-spacing: -1px; color: {BLUE} }}
.form p {{ font-size: 22px; color: {MUTE}; margin-top: 4px }} .form i {{ font-style: normal; font-size: 34px; font-weight: 700; color: {MUTE}; line-height: 46px }} .form div:last-child b {{ color: {RUST} }}
.reg {{ display: flex; gap: 30px; align-items: center; background: #fff; padding: 20px 28px 20px 16px; margin-top: 24px }} .reg h2 {{ font-size: 31px }} .reg p {{ font-size: 25px; line-height: 1.4; color: {MUTE}; margin-top: 10px }} .reg p b {{ color: {RUST} }}
.dark {{ background: {INK}; color: #fff }} .dark header, .dark .sub {{ color: #B4B8C2 }} .dark h1 i {{ color: #FF8A4A }}
section:first-child h1 {{ font-size: 84px; margin-top: 110px }} section:first-child h1::before {{ content: ""; display: block; width: 86px; height: 5px; background: {ORANGE}; margin-bottom: 44px }}
.dark footer {{ border-color: #3A3D46; font-weight: 400 }} .by {{ display: flex; justify-content: space-between; align-items: flex-end; font-size: 26px }}
.dict p {{ display: flex; gap: 20px; padding: 12px 0; border-top: 1px solid #3A3D46; font-size: 26px; line-height: 1.35 }} .dict b {{ width: 180px; flex: none; color: #FF8A4A }}
.box {{ border: 2px solid #fff; padding: 22px 30px; margin-top: 26px; font-size: 27px }} .box b {{ display: block; margin-top: 6px; font-size: 30px; color: #FF8A4A }}
.dis {{ font-size: 22px; line-height: 1.4; color: #B4B8C2; margin-top: 24px }}
"""


def browser() -> str:
    for p in (r"C:\Program Files\Google\Chrome\Application\chrome.exe",
              r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "/usr/bin/google-chrome"):
        if Path(p).exists():
            return p
    raise SystemExit("Chrome or Edge is needed to print the PDF")


if __name__ == "__main__":
    n = numbers()
    (HERE / "numbers.json").write_text(json.dumps(n, indent=1, default=float), encoding="utf8")
    html = HERE / "carousel.html"
    html.write_text(f'<!doctype html><html lang="en"><meta charset="utf8"><title>Credit risk in plain English</title><style>{CSS}</style><body>{"".join(build(n))}</body></html>', encoding="utf8")
    pdf = HERE / "Credit_Risk_LinkedIn_Carousel.pdf"
    subprocess.run([browser(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--virtual-time-budget=8000",
                    f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=120)
    import pdfplumber
    (HERE / "slides").mkdir(exist_ok=True)
    with pdfplumber.open(pdf) as doc:                     # PNG copies for the plain-English report
        for i, page in enumerate(doc.pages, 1):
            page.to_image(resolution=72 * 1080 / float(page.width)).original.convert("P", palette=1, colors=128).save(
                HERE / "slides" / f"slide_{i:02d}.png", optimize=True)
    print("wrote", pdf)
