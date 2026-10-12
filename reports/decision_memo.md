# Decision memo: which customers should we make a retention offer to?

**For:** Head of Customer Retention (non-technical reader)
**Project:** Predicting Customer Churn and Choosing Who to Contact
**Important:** this is a portfolio demonstration. The figures come from a **synthetic (computer-generated) dataset** with the same structure as a public bank-churn dataset. They are not real customer records. Every number below comes from the run recorded in `reports/results.json`. Rerun on real data before making any decision.

## The problem

When customers leave, the bank loses their future income. A retention offer (a fee waiver, a better rate, a call from an adviser) can keep some of them, but every offer costs money. Offering one to everyone is expensive. Offering none loses customers we could have kept. The question is **who to contact so that the bank gains the most money overall.**

## What we built

1. A **risk model** that estimates each customer's chance of leaving from information the bank already holds: age, activity, number of products, credit score, balance, salary and country.
2. A **decision rule** based on simple economics:

> **Value of an offer = chance the customer leaves × chance the offer keeps them × value of keeping them − cost of the offer**

We only contact customers for whom this is positive. With our working assumptions (offer cost **£50**, value of a kept customer **£500**, offer success rate **30%**), the break-even point is a **one-in-three (33%) chance of leaving**. The data-driven search landed in the same place (33.5%).

These cost figures are **illustrative placeholders, not measured facts**. In particular, nobody yet knows how often the offer actually works.

3. An **interactive app** where staff can enter a customer's details and see their risk, the value of an offer and a recommendation. It also has sliders to change the cost assumptions.

## Headline results

We tested the rule on 2,000 customers the model had never seen. 397 of them (20%) left.

| Strategy | Customers contacted | Leavers reached | Estimated value |
|---|---|---|---|
| Contact nobody | 0 | 0 of 397 | £0 |
| Contact everyone | 2,000 | 397 of 397 | **−£40,450** (a loss) |
| Standard cut-off (50% chance of leaving) | 36 | 21 of 397 | +£1,350 |
| **Recommended cut-off (33.5% chance)** | **194** | **91 of 397** | **+£3,950** |

- The recommended rule earns about **three times as much** as the standard 50% cut-off (+£3,950 vs +£1,350), and it avoids the £40,000 loss of contacting everyone.
- About **47%** of the customers it contacts really were about to leave, against 20% if we picked at random.
- It still **misses most leavers** (306 of 397). Most customers who leave do not look risky enough on this data to justify a £50 offer. Better data, or a cheaper offer, would reach more of them.
- A plain **accuracy score would mislead**: doing nothing at all is "80% accurate", because 80% of customers stay anyway. That is why we judged the model in pounds.

## How much does this depend on our assumptions?

A lot, which is why those assumptions need checking before anyone relies on the money figures:

- **Cheaper offer, wider net.** At £25 per offer, the cut-off falls to about 16.5% and over half of customers (1,142 of 2,000 in our check) would be worth contacting.
- **Dearer offer, narrower net.** At £100 per offer (with a £500 customer value), **no one** is worth contacting.
- **Offer success rate.** If the offer works 40% of the time instead of 30%, the cut-off falls to 25% and the expected gain rises from about £2,600 to about £9,000. If it works only 20% of the time, almost no one qualifies (a gain of about £150).

**Action:** agree the offer cost, customer value and success rate with Finance. Whenever they change, the cut-off must change too. The app does this automatically.

## What the model relies on (a pattern, not a cause)

The factors with the most weight in the model's predictions were:

- **Age:** older customers left more often (12% of under-30s against 38% of over-60s).
- **Activity:** inactive members left more often (25% against 16% of active members).
- **Credit score:** lower scores were linked to more leaving.
- **Number of products:** customers with 3 or 4 products left far more often (42% and 32%) than those with 2 (15%). These groups are small.
- **Country:** customers in Germany left more often (29%) than in France (18%) or Spain (15%).

These patterns show **what the model uses**. They do **not** prove that age or location *causes* people to leave. Only a controlled test can show that an action works.

## Risks and limitations

- **Not our data.** The results are a demonstration. They cannot be applied to real customers until the model is retrained on the bank's own records.
- **No timing information.** We know whether a customer left, but not when, or over what period.
- **The offer's success rate is a guess.** Nothing in the data shows how well an offer works.
- **Uneven performance across groups.** The model misses 94% of Spanish customers who leave and 95% of under-30s who leave. It wrongly flags 18% of German customers who would have stayed, against 4% in France. Some groups could be over-served with offers while others are ignored.
- **Sensitive characteristics.** Using gender or country to decide who gets an offer could raise legal and fairness concerns. A version **without gender** performed almost identically (expected value £2,434 against £2,563), so gender can be removed at little cost.
- **Things change.** If customer behaviour, prices or competitors change, the model will become less accurate over time.

## Recommended next steps

1. **Retrain on real data.** Load the bank's own customer records, rerun the project and replace every figure in this memo.
2. **Run a pilot before scaling.** Randomly split eligible customers into an *offer* group and a *no-offer* group. Comparing how many stay in each group gives the real success rate, which replaces our 30% guess.
3. **Fairness review.** Ask Legal and Compliance to review the use of country and gender. We recommend removing gender now.
4. **Agree the economics with Finance.** Confirm the offer cost and customer value, and set the cut-off from them.
5. **Monitor monthly.** Compare predicted risk with actual leaving rates and retrain when they drift apart.
