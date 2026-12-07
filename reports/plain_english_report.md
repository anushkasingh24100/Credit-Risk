# Credit risk in plain English

**Start here if you have no finance background.** This report explains the whole project in everyday words. The [key](#the-key) at the end explains the abbreviations.

Short on time? The same story is in the [10-slide carousel (PDF)](carousel/Credit_Risk_LinkedIn_Carousel.pdf).

---

## The whole project in one minute

**The question.** A lender has given out thousands of home loans. Some people will stop paying. How much money could the lender lose, and how much should it keep ready?

**The answer,** for 71,750 real US home loans with $8.9 billion still owed in December 2019:

| Question | Answer |
|---|---|
| How much should be set aside now, for losses we can see coming? | **$42 million** |
| How big a safety buffer does the bank rulebook ask for? | **$173 million** |
| What would a repeat of the 2008 crisis cost, over three years? | **about $73 million** |

**The message.**
1. **The average year is manageable. The shared bad year is the danger.** One person defaulting is a small cost. Thousands defaulting together, because jobs and house prices fell for everyone, is a crisis.
2. **A few loans carry most of the risk.** 2% of the loans make up 66% of next year's expected loss.
3. **A model has to be tested against real history.** Ours looked fine until we replayed 2008. It missed almost half of the defaults, so we corrected it.

---

## 1. What basic numbers did we start with?

Everything begins with facts the lender already has about each loan:

| About the borrower | About the house | About the loan | About the economy |
|---|---|---|---|
| Credit score | Value when bought | Amount still owed | State unemployment |
| Debt payments compared with income | Estimated value today | Interest rate and age | State house prices |
| | | Any late payments | |

From those facts we work out **three numbers for every loan**:

| The question | Its name | Average across our loans |
|---|---|---|
| How likely is this person to stop paying in the next year? | **PD**, probability of default | 0.69% (about 1 in 144) |
| If they stop, what share of the debt is lost? | **LGD**, loss given default | 10.6% |
| How much do they owe? | **EAD**, exposure at default | $124,253 |

Multiply the three and you get the loss to expect:

> **Expected loss = chance of default × share lost × amount owed**

## 2. Did we calculate PD and LGD for each loan?

**Yes. Each of the 71,750 loans has its own PD, its own LGD and its own amount owed.** We did not give a whole group the same number.

Here is one real loan, followed by what happens when you do the same for every loan. This borrower has a credit score of 808, and the debt is only 26% of the house's value.

![One loan, three numbers](carousel/slides/slide_02.png)

Check it on a calculator: 0.000989 × 0.0811 × $100,460 = **$8**.

That doesn't mean this borrower will cost the lender $8. Almost certainly they will cost nothing. It means that across many borrowers like this one, the average cost is $8 each a year.

Adding up all 71,750 answers gives **$10.9 million** for the next year.

> **Why can't you just multiply the averages?** 0.69% × 10.6% × $8.9 billion gives about $6.5 million, which is too low. The loans most likely to default also tend to lose more when they do. You only see that by working loan by loan.

## 3. Where does the data come from?

- It is real data, published by **Freddie Mac**, a US company that buys home loans from lenders. We used its sample of 1.375 million loans.
- The models learned from loans made in **2005 to 2010**, because those loans lived through the 2008 crisis.
- We tested them on loans they had never seen, including loans made in 2011 and 2012.
- Nothing was made up. Invented numbers appear only in small teaching examples and code tests, and they are labelled.

![Default rate through time](carousel/slides/slide_01.png)

## 4. How do we know who might stop paying?

We showed the model past loans and what happened to each. It learned which facts came before trouble. The clearest one is already being late.

![Who defaults](carousel/slides/slide_03.png)

**How good is it?** Take one borrower who defaulted and one who didn't. The model picks the right one as riskier 90% of the time. That score is called the **AUC** (0.90). Guessing would score 0.50.

**Does it work in good years and bad?** It followed the 2008 crisis up and back down, though it was too low at the peak.

![The model through time](carousel/slides/slide_04.png)

**Was it right about the future?** We retrained it using only what was known in December 2019, then compared it with 2020:

| Group | Defaults expected | Defaults that happened |
|---|---|---|
| Loans that had never defaulted | 277 | 269 |
| Loans that had defaulted before and recovered | 231 | 299 |

The first line is close. The second was too low, so we now give those loans a higher PD.

(The main model had also learned from some later years, which is a small form of cheating. This cleaner version raises next year's expected loss by 2.3%. We kept the original numbers and recorded the issue as finding F-22.)

## 5. If someone stops paying, how much is lost?

Less than most people think, because the house can be sold.

![How much is lost](carousel/slides/slide_05.png)

Our 2019 loans have a low average LGD (10.6%) because house prices had risen a lot by then, so most homes were worth far more than the debt.

## 6. How much money should the lender keep?

Two pots, for two different jobs:

| Pot | What it's for | Size | Everyday comparison |
|---|---|---|---|
| **Set aside now** (ECL) | Losses you can see coming | $42M | Money saved for the yearly car service |
| **Safety buffer** (capital) | A terrible year you can't predict | $173M | Emergency savings for losing your job |

Most of the first pot goes to a small group of troubled loans:

![Money set aside](carousel/slides/slide_06.png)

To size the buffer we asked a computer to imagine 10 million possible years and looked at the very worst ones.

![The safety buffer](carousel/slides/slide_07.png)

### Why are there several "expected loss" numbers?

Because each answers a different question:

| Number | What it answers |
|---|---|
| $10.9M | What do we really expect to lose in the next 12 months? |
| $36.7M | The same, but with deliberately cautious settings: a typical PD over 20 years instead of 2019's low one, and weaker house prices |
| $42.1M | What should be set aside under accounting rules? This includes loans already in default, and *all future years* for loans showing signs of trouble |

## 7. Why is the buffer so much bigger than the average loss?

Because borrowers fail **together**. They share one economy.

![Why the buffer is so big](carousel/slides/slide_08.png)

Think of umbrellas. If people lost theirs at random, a shop could guess how many it would sell each day. When it rains, everyone wants one at once. A recession is the rain.

We also checked whether spreading loans across four regions of the US would help. It barely does. The regions moved almost in step, so it cuts the buffer by only about 4%.

## 8. Did we test it against a real crisis?

Yes, and this was the most useful part of the project.

![The 2008 test](carousel/slides/slide_09.png)

- **What went wrong.** The model assumed that a borrower who was late this year would be back to normal next year. Many weren't.
- **What we changed.** Late loans now stay risky for longer, and loans that defaulted before get a higher PD. The money set aside rose from $35M to $42M.
- **The crisis estimate.** We scaled it up by the amount the model had missed, from $43M to $73M. A second method gives $84M. The two share some inputs, so this is a cross-check and not proof.
- **What would break the lender?** In the original model, something about twice as bad as 2008 would use up both pots. That model underestimated 2008, so the true breaking point is probably nearer than that.

## 9. Who would use this?

| Who | What for |
|---|---|
| Loan officers | Deciding who to lend to and at what interest rate |
| Accountants | Reporting how much is set aside for bad loans |
| Bank managers | Deciding how many risky loans is too many |
| Regulators | Checking the bank could survive a crisis without a bailout |
| You | If banks hold enough, your savings are safer in a crisis |

---

## Questions you might still have

**What exactly is a default?**
Being three months or more behind on payments, or the loan ending badly, for example in foreclosure (the lender takes the house).

**What is a credit score?**
A number from 300 to 850 showing how reliably someone has repaid debts. Higher is safer.

**If someone pays late, do they always default?**
No. Of people one month late, about 27% defaulted within a year. Of people two months late, 70% did.

**What does "a 1-in-1,000 year" mean?**
A year so bad that 999 out of 1,000 imagined years are better. It isn't a forecast or a date.

**Does the lender really lose $188 million?**
No. It is an estimate of how bad things could get, not something that happened.

**Why not just hold a huge buffer?**
Money in the buffer can't be lent out. Too little is dangerous; too much makes loans scarcer and more expensive.

**Why stop at December 2019?**
It was the last normal year-end before COVID, and we can compare the predictions with what happened next. For later dates the model must be refitted first, because its accuracy drifted after 2020.

**What happened to people who paused payments during COVID?**
They had permission to pause, so we don't count them as defaults. Counting them would push 2020's rate from 0.4% to 3.8%.

**Are these Freddie Mac's real losses?**
No. They are our estimates for a sample of its loans. Freddie Mac has no connection with this project.

**Did you use AI or machine learning?**
We tried a machine-learning model (XGBoost). It was only slightly better at ranking risk, so we kept the simpler one, where every decision can be explained.

**What was the part about Boeing and Delta?**
A side study of how share prices can warn that a *company* is in trouble. It doesn't feed into the home-loan numbers.

## What this project does not prove

- It covers one set of loans on one date. Another lender's loans would give different answers.
- Most of these homeowners had a lot of equity. A newer set of loans would lose more in a crash.
- The people who built the model also checked it. A real bank would need an independent review.
- The $73M crisis figure is scaled to match 2008. The next crisis may look different.

---

## The key

| Term | In plain words |
|---|---|
| **AUC** | Area under the curve. How well a model ranks risk: 0.5 is guessing, 1 is perfect |
| **Backtest** | Running a model on the past to see if it would have been right |
| **Basel, IRB** | The global rulebook for banks, and its formula for the safety buffer (internal ratings-based) |
| **Calibration** | Whether predicted numbers match what happened. If we say 2%, do 2% default? |
| **Capital** | The safety buffer for losses bigger than expected |
| **CECL** | The US accounting rule for money set aside (current expected credit losses) |
| **Copula** | Maths that links separate risks, so they can go wrong together |
| **Correlation (ρ, "rho")** | How much borrowers' fortunes move together. 0 is not at all |
| **Default** | Three months or more behind, or a forced ending such as foreclosure |
| **DD** | Distance to default: how far a company is from being unable to pay its debts |
| **DTI** | Debt-to-income: monthly debt payments as a share of income |
| **EAD** | Exposure at default: the amount owed |
| **EC** | Economic capital: our own estimate of the buffer, $151M |
| **ECL** | Expected credit loss: money set aside now |
| **EL, UL** | Expected loss, and unexpected loss (anything above it) |
| **Equity** | What the house is worth minus the debt on it |
| **ES** | Expected shortfall: the average loss in the very worst years |
| **FICO** | The US credit score, 300 to 850 |
| **HPI** | House price index: tracks how house prices move |
| **IFRS 9** | The international accounting rule for money set aside |
| **LGD** | Loss given default: the share of the debt lost |
| **Logistic regression (logit)** | A formula that turns facts about a borrower into a chance between 0% and 100% |
| **LTV** | Loan-to-value: the debt as a share of the house's value |
| **Merton model** | Uses a company's share price to judge how close it is to failing |
| **Monte Carlo** | Having a computer imagine millions of possible futures |
| **Out of time** | Testing on loans from later years than the model learned from |
| **PD** | Probability of default: the chance someone stops paying |
| **PIT, TTC** | Point in time (today's conditions) and through the cycle (a long-run average) |
| **PSI** | Population stability index: how different today's borrowers are from the ones the model learned from |
| **Re-performing** | A loan that defaulted once and is being paid again |
| **RWA** | Risk-weighted assets: loans counted by how risky they are |
| **SR 11-7** | US guidance on checking that models can be trusted |
| **Stage 1, 2, 3** | Healthy loans, loans showing trouble, loans already in default |
| **Stress test** | Asking "what if something terrible happened?" |
| **VaR** | Value at risk. Here, the loss beaten in only 1 year out of 1,000 |
| **Vasicek model** | The maths behind the bank rulebook: part shared economy, part personal luck |
| **Vintage** | The year a loan was made |
| **XGBoost** | A machine-learning method we used as a comparison |

### Extra terms in the technical reports

| Term | In plain words |
|---|---|
| **AIC, MLE** | A score for comparing formulas (Akaike information criterion), and the standard way of fitting them (maximum likelihood estimation) |
| **ASRF** | Asymptotic single risk factor: the formal name for the rulebook's model |
| **CCF** | Credit conversion factor: how much of an unused credit limit gets used. Not needed for mortgages |
| **CDF** | Cumulative distribution function: the chance of a result at or below a value |
| **CI, SE** | Confidence interval (a likely range) and standard error (how uncertain an estimate is) |
| **CLTV, ELTV** | Loan-to-value counting all loans on the house, and estimated with today's house price |
| **DPD** | Days past due: how late a payment is |
| **DR** | Default rate: the share of loans that defaulted |
| **FHFA, SEC, OCC** | US government bodies for housing finance, company reporting and bank supervision |
| **FRED** | The St. Louis Fed's free library of economic data |
| **HARP** | A US programme that helped people refinance after 2008 |
| **KMV** | A well-known commercial version of the Merton model |
| **KS** | Kolmogorov-Smirnov: a test of how far apart two groups are |
| **MAE** | Mean absolute error: the average size of a miss |
| **MC** | Monte Carlo, see above |
| **MI** | Mortgage insurance: pays the lender part of a loss |
| **MSA** | Metropolitan statistical area: a city and its surroundings |
| **OOT** | Out of time, see above |
| **PUD** | Planned unit development: a house in a managed estate |
| **REO** | Real estate owned: a house the lender has taken back |
| **SHAP** | A way to show which facts drove a machine-learning prediction |
| **SICR** | Significant increase in credit risk: what moves a loan from Stage 1 to Stage 2 |
| **UPB** | Unpaid principal balance: the amount still owed |
| **UR** | Unemployment rate |

## Going deeper

| If you want | Read |
|---|---|
| The ten main findings | [findings.md](findings.md) |
| To redo the maths by hand, step by step | [walkthroughs/](walkthroughs/) |
| How each model was built | [model_development.md](model_development.md) |
| What is strong and weak about each model | [model_validation.md](model_validation.md) |
