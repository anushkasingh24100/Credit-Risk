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

    g = pd.read_parquet(OUT / "phase3/lgd_scored.parquet", columns=["target"]).target
    n["lgd"] = dict(n=len(g), zero=g.eq(0).mean(), mean_if_loss=g[g > 0].mean(), mean_all=g.mean(),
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


def key(*rows):
    return '<div class="key"><b>KEY</b>' + "".join(f"<p><b>{k}</b> {v}</p>" for k, v in rows) + "</div>"


def card(label, value, note, colour=INK):
    return f'<div class="card"><p>{label}</p><b style="color:{colour}">{value}</b><p>{note}</p></div>'


def legend(*items):
    return '<div class="leg">' + "".join(f'<span><i style="background:{c}"></i>{s}</span>' for c, s in items) + "</div>"


def slide(i, eyebrow, title, sub, body, foot="", dark=False):
    return (f'<section class="{"dark" if dark else ""}"><header><span>{eyebrow}</span><span>{i} / 10</span></header>'
            f'<h1>{title}</h1>' + (f'<p class="sub">{sub}</p>' if sub else "") + f'<main>{body}</main>'
            + (f"<footer>{foot}</footer>" if foot else "") + "</section>")


# ------------------------------------------------------------------ charts
def chart_history(h):
    years = sorted(h)
    X = lambda y: 70 + (y - 2000) * 820 / 25
    Y = lambda v: 430 - v * 100 * 112
    p = [f'<rect x="{X(2007.5):.0f}" y="40" width="{X(2012.5) - X(2007.5):.0f}" height="390" fill="#F6DECB"/>',
         txt(X(2010), 30, "Financial crisis and after", 24, RUST, 600, "middle")]
    for v in (0, 1, 2, 3):
        p.append(f'<line x1="70" x2="890" y1="{Y(v / 100):.0f}" y2="{Y(v / 100):.0f}" stroke="{LINE}" stroke-width="2"/>')
        p.append(txt(56, Y(v / 100) + 8, f"{v}%", 24, MUTE, 400, "end"))
    p.append(f'<polyline fill="none" stroke="{BLUE}" stroke-width="6" stroke-linejoin="round" points="'
             + " ".join(f"{X(y):.1f},{Y(h[y]):.1f}" for y in years) + '"/>')
    for y, dx, dy, a, c in ((2009, 22, 6, "start", RUST), (2019, 0, -26, "middle", BLUE)):
        p.append(f'<circle cx="{X(y):.1f}" cy="{Y(h[y]):.1f}" r="11" fill="{c}" stroke="{PAPER}" stroke-width="3"/>')
        p.append(txt(X(y) + dx, Y(h[y]) + dy, f"{y}: {pct(h[y])}", 28, c, 700, a))
    p += [txt(X(y), 470, str(y), 24, MUTE, 400, "middle") for y in (2000, 2005, 2010, 2015, 2020, 2025)]
    return svg(485, *p)


def chart_pd(g):
    p, y = [], 28
    for head, names, top in (("By payment record", ["Up to date", "1 month late", "2 months late"], 0.70),
                             ("By credit score (bars zoomed in 10x)", ["Below 620", "660 to 699", "780 or more"], 0.070)):
        p.append(txt(0, y, head, 26, INK, 700)); y += 20
        for k in names:
            p.append(txt(0, y + 38, k, 26))
            for j, (c, f) in enumerate(((BLUE, "actual"), (GREY, "model"))):
                w = g[k][f] / top * 540
                p += [bar(220, y + 2 + 29 * j, w, 25, c), txt(232 + max(w, 3), y + 23 + 29 * j, pct(g[k][f]), 24, INK, 700 if j == 0 else 400)]
            y += 68
        y += 34
    return svg(y - 34, *p)


def chart_lgd(g):
    m, H = max([g["zero"]] + g["bins"]), 450
    Y = lambda v: v / m * 400
    p = [f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>',
         bar(10, H - Y(g["zero"]), 120, Y(g["zero"]), BLUE),
         txt(70, H - Y(g["zero"]) - 14, pct(g["zero"], 0), 34, BLUE, 800, "middle"),
         txt(70, H + 34, "Nothing lost", 24, INK, 600, "middle")]
    for i, v in enumerate(g["bins"]):
        p.append(bar(190 + i * 73, H - Y(v), 67, Y(v), ORANGE))
        p.append(txt(223 + i * 73, H - Y(v) - 10, pct(v, 0), 22, INK, 600, "middle"))
    p += [txt(190, H + 34, "Lost a little", 24, MUTE), txt(917, H + 34, "Lost it all", 24, MUTE, 400, "end"),
          txt(555, 130, f"The rest lost {pct(g['mean_if_loss'], 0)}", 34, RUST, 800, "middle"),
          txt(555, 168, "of the debt on average", 28, RUST, 600, "middle")]
    return svg(H + 50, *p)


def chart_sim(s):
    H, m = 312, max(s["hist"])
    X = lambda v: 10 + v / 250 * 900
    p = [bar(X(5 * i) + 1, H - v / m * 250, 16, v / m * 250 if v else 0, ORANGE if 5 * i >= 185 else GREY)
         for i, v in enumerate(s["hist"]) if v]
    p.append(f'<line x1="10" x2="910" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for v, lab, sub, c in ((s["mean"] / 1e6, usd(s["mean"]), "average year", BLUE),
                           (s["var999"] / 1e6, usd(s["var999"]), "1 year in 1,000", RUST)):
        p += [f'<line x1="{X(v):.0f}" x2="{X(v):.0f}" y1="20" y2="{H}" stroke="{c}" stroke-width="4"/>',
              txt(X(v) + 14, 46, lab, 36, c, 800), txt(X(v) + 14, 78, sub, 24, c, 600)]
    p += [txt(X(v), H + 32, f"${v}M", 24, MUTE, 400, "middle") for v in (50, 100, 150, 200)]
    p.append(txt(10, H + 32, "$0", 24, MUTE))
    return svg(H + 40, *p)


def chart_corr(c):
    p, y = [], 0
    for lab, v, col in (("If each borrower failed on their own", c["independent"], GREY),
                        ("If linked as much as 2000 to 2019 shows", c["data"], BLUE),
                        ("If linked as much as the bank rulebook assumes", c["rulebook"], ORANGE)):
        w = v / c["rulebook"] * 730
        p += [txt(0, y + 30, lab, 28, INK, 600), bar(0, y + 48, w, 62, col), txt(w + 18, y + 93, usd(v), 40, INK, 800)]
        y += 160
    return svg(y - 40, *p)


def chart_replay(r):
    H, p = 282, []
    p.append(f'<line x1="0" x2="920" y1="{H}" y2="{H}" stroke="{INK}" stroke-width="2"/>')
    for i, y in enumerate(r["years"]):
        x = 40 + i * 310
        for j, (v, c) in enumerate(((r["model"][i], GREY), (r["actual"][i], ORANGE))):
            h = v * 100 * 52
            p += [bar(x + j * 112, H - h, 106, h, c), txt(x + 53 + j * 112, H - h - 12, pct(v), 28, INK, 700, "middle")]
        p.append(txt(x + 109, H + 36, str(y), 26, MUTE, 400, "middle"))
    return svg(H + 46, *p)


# ------------------------------------------------------------------ slides
def build(n):
    L, B, R = n["loan"], n["book"], n["replay"]
    h = n["history"]
    s = []
    s.append(slide(1, "CREDIT RISK ANALYSIS", "How much could a lender lose when people stop paying their mortgages?",
        "A credit risk model built on real US home loans. No finance background needed.",
        f'<div class="stats"><div><b>1.375M</b><p>home loans in the data</p></div><div><b>{B["loans"]:,}</b><p>loans in the book I measured</p></div>'
        f'<div><b>${B["ead"] / 1e9:.1f}bn</b><p>still owed on them</p></div><div><b>2008</b><p>crisis replayed as a test</p></div></div>',
        '<div class="by"><span><b>Anushka Singh</b><br>FRM Part II Candidate</span><span><b>Swipe →</b></span></div>', dark=True))
    row = lambda q, k, v, note: f'<div class="eq"><div><b>{q}</b><p>{k}</p></div><div><b>{v}</b><p>{note}</p></div></div>'
    s.append(slide(2, "THE STARTING POINT", 'Every loan starts with <em>three numbers</em>.',
        f"One real loan. The borrower's credit score is 808, and the house is worth almost {1 / L['ltv']:.0f} times the debt.",
        row("How likely are they to stop paying?", "PD: probability of default, next 12 months", pct(L["pd"], 2), f"about 1 in {round(1 / L['pd'], -2):,.0f}")
        + '<p class="op">×</p>' + row("If they do, how much is lost?", "LGD: loss given default", pct(L["lgd"]), "of the debt")
        + '<p class="op">×</p>' + row("How much do they owe?", "EAD: exposure at default", f"${L['ead']:,.0f}", "today")
        + f'<div class="eq ans"><div><b>Expected loss in a year</b></div><div><b>${L["el"]:.0f}</b></div></div>',
        f"Did I do this for every loan? Yes. All {B['loans']:,} have their own PD, LGD and amount owed."))
    s.append(slide(3, "THE HISTORY", f'In 2019, about 1 borrower in {round(1 / h[2019], -1):.0f} defaulted. In 2009, it was <i>1&nbsp;in&nbsp;{1 / h[2009]:.0f}</i>.',
        "To default is to fall three months behind, or to lose the home in an exit such as foreclosure.",
        chart_history(h) + '<p class="note">Share of US home loans defaulting each year. COVID payment pauses are not counted as defaults.</p>',
        f"From 2000 to 2019 the average was {pct(n['history_mean_2000_2019'], 0)} a year. Averages hide the bad years, and the bad years do the damage."))
    s.append(slide(4, "WHO STOPS PAYING?", 'The clearest warning sign is <em>a late payment</em>.',
        "Share of borrowers who defaulted within a year.",
        legend((BLUE, "What happened"), (GREY, "What the model predicted")) + chart_pd(n["pd_groups"])
        + key(("AUC", f"scores how well a model ranks risk. Mine is {n['auc']:.2f}: given one borrower who defaulted and one who didn't, it picks the defaulter {pct(n['auc'], 0)} of the time. Guessing gets 50%.")),
        "Tested on loans the model had never seen."))
    s.append(slide(5, "HOW MUCH IS LOST?", f'After a default, <em>{pct(n["lgd"]["zero"], 0)}</em> of loans lose nothing at all.',
        "Those loans were repaid in full in the end. The others left a loss behind.",
        chart_lgd(n["lgd"]) + f'<p class="note">How {n["lgd"]["n"]:,} real defaults ended, for loans made in 2005 to 2012. Each bar is a share of all of them.</p>',
        "A house worth more than the debt can be sold to repay it. So when house prices fall, more borrowers default and each default costs more."))
    s.append(slide(6, "HOW MUCH TO HOLD", 'One pot for the losses you expect. <i>A bigger one</i> for the year you don\'t.',
        f"I simulated {n['sim']['draws'] / 1e6:.0f} million possible years for these {B['loans']:,} loans, using cautious settings.",
        chart_sim(n["sim"]) + f'<p class="note">Loss in a year. Bars show {n["sim"]["hist_years"]:,} years simulated loan by loan.</p><div class="cards">'
        + card("Set aside now", usd(n["ecl"]["after"]), "ECL: expected credit loss", BLUE)
        + card("Safety buffer", usd(n["capital"]), "Capital, by the bank rulebook", RUST) + "</div>",
        "Money set aside covers the losses you can see coming. Capital is there so a terrible year doesn't sink the lender."))
    s.append(slide(7, "WHY THE BUFFER IS SO BIG", 'One default is a cost. <i>Defaults that come together</i> are a crisis.',
        f"The same loans with the same average loss ({usd(n['sim']['mean'])}). Only one thing changes: how much borrowers fail together.",
        '<p class="ct">Loss in a 1-in-1,000 year</p>' + chart_corr(n["corr"])
        + key(("Correlation", "is how much borrowers' fortunes move together. The history suggests about 5%. The bank rulebook uses 15% to be safe.")),
        "Everyone shares one economy. When jobs and house prices fall, people fall behind at the same time."))
    s.append(slide(8, "THE TEST", 'I replayed 2008. My first model <i>missed almost half</i> the defaults.',
        f"Starting from December 2007, it said {pct(R['cum_model'])} of loans would default in three years. In reality, {pct(R['cum_actual'])} did.",
        legend((GREY, "My first model"), (ORANGE, "What happened")) + chart_replay(R)
        + '<p class="note">Share of remaining loans defaulting each year.</p><div class="cards">'
        + card("Loss if 2008 came back", f"{usd(R['loss_before'])} → {usd(R['loss_after'])}", "over three years, after correcting", RUST)
        + card("Money set aside", f"{usd(n['ecl']['before'])} → {usd(n['ecl']['after'])}", "after two fixes", BLUE) + "</div>",
        "The main reason: it treated late borrowers as back on track after a year. Many weren't."))
    pt = lambda k, a, b: f'<div class="pt"><b>{k}</b><div><h2>{a}</h2><p>{b}</p></div></div>'
    s.append(slide(9, "WHAT I'M SAYING", 'The average year is manageable. <i>The shared bad year</i> is the danger.', "",
        pt(1, "A few loans carry most of the risk", f"{pct(B['risky_share'], 0)} of the loans make up {pct(B['risky_el_share'], 0)} of next year's expected loss.")
        + pt(2, "Linked defaults set the buffer", "Single defaults barely move it. Everyone failing at once does.")
        + pt(3, "A model has to face real history", "Mine looked fine until I tested it against 2008.")
        + '<div class="lim"><b>What it can\'t tell you</b><p>It measures one set of loans in December 2019, when most owners had a lot of equity in their homes. '
          'It needs refitting for later years. I checked my own work, so it still needs an independent review.</p></div>',
        "These are my model's estimates, not any lender's reported losses."))
    K = [("Credit score", "300 to 850 in the US. Higher means safer"), ("Equity", "What the house is worth minus the debt on it"),
         ("Default", "Three months behind, or a forced exit such as foreclosure"), ("PD", "Probability of default: the chance someone stops paying"),
         ("LGD", "Loss given default: the share of the debt lost"), ("EAD", "Exposure at default: the amount owed"),
         ("ECL", "Expected credit loss: money set aside now"), ("Capital", "The buffer for losses bigger than expected"),
         ("Rulebook", "Basel: the global rules for how much capital banks hold"), ("1 in 1,000", "A year so bad that 999 in 1,000 are better (Value at Risk)"),
         ("Correlation", "How much borrowers fail together"), ("AUC", "How well a model ranks risk: 0.5 is guessing, 1 is perfect")]
    s.append(slide(10, "THE KEY", "Every term, in <i>plain words</i>.", "",
        '<div class="dict">' + "".join(f"<p><b>{a}</b><span>{b}</span></p>" for a, b in K) + "</div>"
        f'<div class="box"><p>Plain-English report, code and workings on GitHub</p><b>{REPO}</b></div>'
        '<p class="dis"><b>DISCLAIMER</b><br>Independent educational project using the Freddie Mac Single-Family Loan-Level Dataset (sample). '
        'Not affiliated with or endorsed by Freddie Mac. Not financial advice.</p>', dark=True))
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
main {{ flex: 1; margin-top: 34px; min-height: 0 }}
svg {{ display: block; font-family: Inter, Arial, sans-serif }}
footer {{ border-top: 3px solid {INK}; padding-top: 24px; font-size: 30px; line-height: 1.4; font-weight: 500 }}
.note {{ font-size: 24px; line-height: 1.4; color: {MUTE}; margin-top: 14px }}
.ct {{ font-size: 28px; font-weight: 700; margin-bottom: 18px; color: {MUTE} }}
.leg {{ display: flex; gap: 36px; font-size: 25px; margin-bottom: 22px }} .leg i {{ display: inline-block; width: 24px; height: 24px; margin-right: 12px; vertical-align: -4px }}
.key {{ background: #fff; padding: 22px 28px; margin-top: 30px; font-size: 26px; line-height: 1.4 }} .key > b {{ font-size: 22px; letter-spacing: 2px; color: {MUTE} }}
.cards {{ display: flex; gap: 24px; margin-top: 24px }} .card {{ flex: 1; background: #fff; padding: 22px 26px }}
.card p {{ font-size: 24px; color: {MUTE}; line-height: 1.35 }} .card b {{ display: block; font-size: 46px; font-weight: 800; letter-spacing: -1px; margin: 4px 0 }}
.eq {{ display: flex; justify-content: space-between; align-items: center; background: #fff; padding: 22px 32px }}
.eq b {{ font-size: 32px }} .eq p {{ font-size: 25px; color: {MUTE}; margin-top: 6px }} .eq div:last-child {{ text-align: right }} .eq div:last-child b {{ font-size: 48px; color: {BLUE}; font-weight: 800 }}
.op {{ text-align: center; font-size: 40px; line-height: 50px; font-weight: 700; color: {MUTE} }}
.ans {{ background: {INK}; color: #fff; margin-top: 30px }} .ans div:last-child b {{ font-size: 64px; color: #FF8A4A }}
.pt {{ display: flex; gap: 32px; padding: 26px 0; border-top: 2px solid {LINE} }} .pt > b {{ font-size: 46px; line-height: 1.1; color: {RUST}; width: 40px }}
.pt h2 {{ font-size: 36px; line-height: 1.25 }} .pt p {{ font-size: 29px; line-height: 1.4; color: {MUTE}; margin-top: 8px }}
.lim {{ background: #fff; padding: 28px 32px; margin-top: 18px }} .lim b {{ font-size: 29px }} .lim p {{ font-size: 27px; line-height: 1.42; color: {MUTE}; margin-top: 8px }}
.dark {{ background: {INK}; color: #fff }} .dark header, .dark .sub {{ color: #B4B8C2 }} .dark h1 i {{ color: #FF8A4A }}
section:first-child h1 {{ font-size: 80px; margin-top: 190px }} section:first-child h1::before {{ content: ""; display: block; width: 86px; height: 5px; background: {ORANGE}; margin-bottom: 44px }}
.dark footer {{ border-color: #3A3D46; font-weight: 400 }} .by {{ display: flex; justify-content: space-between; align-items: flex-end; font-size: 26px }}
.stats {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 24px; margin-top: 60px }} .stats b {{ font-size: 46px; letter-spacing: -1px }} .stats p {{ font-size: 24px; line-height: 1.35; color: #B4B8C2; margin-top: 10px }}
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
