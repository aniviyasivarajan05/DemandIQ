# Inventory

Classes, reorder points, order recommendations and the policy simulation.

## Inventory analysis

```powershell
.\.venv\Scripts\python.exe -m demandiq sample-stock
.\.venv\Scripts\python.exe -m demandiq inventory
```

`inventory` needs the results of `evaluate-holdout` and a stock file. The first run trains the default model
once more, with its frozen settings, on all sales up to 2016-05-22, and forecasts 2016-05-23 to 2016-06-19.
This takes about 90 seconds; later runs reuse the forecast and take a few seconds. The events, SNAP days and
prices of those days come from the M5 files. Forecasts are saved to `data/forecasts/m5_<store>/future/`,
and product figures, summaries and `report.html` to `data/inventory/m5_<store>/`.

**Assumptions.** M5 has no stock levels, lead times, suppliers or costs. Lead time, review period, service
level, ordering cost, holding rate and unit cost are settings (see [Settings](operations.md#settings)). The defaults are
placeholders, not findings. They are repeated in the summary, the report and the tables that use them.

**Stock file.** `sample-stock` writes made-up stock, marked `simulated` in every row, and never replaces a
file with actual stock. A file of your own needs these columns, with one row per product:

| Column | Rules |
| --- | --- |
| `store_id`, `product_id` | A product of the store |
| `stock_date` | The last day of sales before the forecast |
| `on_hand`, `on_order` | Whole units, zero or more |
| `source` | `actual` or `simulated` |

**Classes.** ABC ranks products by revenue of the last 52 weeks: A up to 80% of it, B up to 95%, C the rest. XYZ
uses the coefficient of variation of weekly sales: X up to 0.5, Y up to 1, Z above. Weeks before a product
went on sale do not count. Products with fewer than 13 weeks are "New", and those without sales "No sales".

| Store CA_1, products (share of revenue) | X | Y | Z | New | No sales |
| --- | --- | --- | --- | --- | --- |
| A | 663 (50.0%) | 510 (26.5%) | 75 (3.5%) | 0 | 0 |
| B | 164 (2.8%) | 632 (10.1%) | 137 (2.1%) | 0 | 0 |
| C | 15 (0.1%) | 355 (2.6%) | 497 (2.3%) | 0 | 1 |

**Formulas**

- *Reorder point:* the quantile, at the service level, of total demand over lead time plus review period. It
  comes from past errors of forecast totals over the same number of days, from 1 to 28. Daily quantiles are
  never added up: that would give 65% more for CA_1.
- *Safety stock:* the reorder point minus expected demand, never below zero.
- *Order quantity (EOQ):* √(2DS/H), with D in units per year (mean daily forecast × 365), S the cost of an
  order and H the holding rate times unit cost. It is 0 without demand and empty without a price. It ignores
  shelf life and space, and exceeds 90 days of demand for 1,367 products.
- *Stockout risk:* the chance that demand is more than the stock on hand during the lead time, and more than
  the stock on hand and on order during lead time plus review period. The second assumes that everything on
  order arrives in time.
- *Days of cover:* stock divided by the mean daily forecast.
- *Overstock:* units on hand and on order beyond what demand over the 28 forecast days stays within, at the
  service level.

**Comparison with the z-score formula.** The textbook formula is z × σ × √days, with σ the standard deviation
of daily sales over the last 56 days. This is how often demand over 14 days stayed within the reorder point
in the four backtest windows that have earlier errors (target 95%):

| Sales volume | Forecast errors | z-score formula | Mean safety stock, units |
| --- | --- | --- | --- |
| Low | 95.2% | 89.5% | 5.9 against 3.6 |
| Medium | 95.4% | 87.6% | 11.0 against 6.2 |
| High | 94.9% | 84.6% | 29.0 against 15.2 |

- For every group, the formula assumes that errors of different days are independent. They are not: over 14
  days, errors are 1.45 to 1.8 times as large as it expects, although it is about right for a single day.
- Slow sellers have two more problems. Their sales are mostly zeros with rare peaks, which a normal curve
  misses. After 56 days without any variation, usually without sales, the formula asks for no safety stock,
  yet 26% of these products sold something in the next 14 days.
- A single unusual peak has the opposite effect and inflates σ, and with it the formula's safety stock.

**Limits.** Sales are not demand: when a product was out of stock, nobody could buy it, and M5 does not record
when. Forecasts and safety stock may therefore be too low. Lead time is treated as never varying.

## Order recommendations and simulation

```powershell
.\.venv\Scripts\python.exe -m demandiq recommend
.\.venv\Scripts\python.exe -m demandiq simulate
.\.venv\Scripts\python.exe -m demandiq scenarios
```

They use the forecast and stock file of `inventory` and take about 2, 30 and 25 seconds for CA_1. Tables,
`summary.md` and `report.html` go to `recommendations/`, `simulation/` and `scenarios/` in
`data/inventory/m5_<store>/`.

**Costs, lead times, order rules and starting stock are assumptions.** The amounts below are results of a
calculation, not savings of a real business.

**Order rules.** An order is due when stock on hand and on order is at or below the reorder point. The quantity
is the EOQ, or the gap to the reorder point if that is larger, up to the cover limit, in whole packs and not
below the minimum order. `decided_by` names the rule that decided. Two conflicts are flagged: the smallest
order exceeds the cover limit (it is still recommended), or the cover limit keeps stock below the reorder point.
With the simulated stock, 1,683 of 3,049 products are due. The cover limit decides 1,387 of these orders, and
148 products have a conflict.

**Budget.** Orders with the most avoided lost sales per unit of cost come first. In 300 small random examples
in the tests, this reaches on average more than 95% of the exact best choice, and never less than half. What is left out is
saved in `left_out.csv`.

**Newsvendor.** For one selling period without a second order, stock covers demand with probability
margin / (margin + loss on an unsold unit), which is 46% with the default costs.

**Simulation.** Each day has deliveries, then sales, then orders on review days. Unmet demand is lost. The simple
policy fills every product up to four weeks of recent sales at each review. There are two kinds of demand:

- *Simulated:* the forecast plus complete courses of past errors, so that errors persist as they did in reality.
  It is built around the forecast that the proposed policy uses, which favours that policy.
- *Replayed:* real sales of four consecutive backtest windows, with only the forecasts and errors of the time.
  The first two weeks are not scored.

| Demand | Policy | Fill rate | Stockout days | Average stock | Orders | Holding | Ordering | Lost margin |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Simulated | Proposed | 96.6% | 1.5% | 167,219 | 9,962 | 21,823 | 49,810 | 13,778 |
| Simulated | Fixed, 4 weeks | 95.3% | 4.4% | 129,474 | 20,190 | 16,503 | 100,951 | 19,142 |
| Simulated | Fixed, similar stock | 96.6% | 3.2% | 167,006 | 21,706 | 21,515 | 108,530 | 13,285 |
| Replayed | Proposed | 98.2% | 0.9% | 140,969 | 11,035 | 22,458 | 55,175 | 6,003 |
| Replayed | Fixed, 4 weeks | 95.4% | 8.9% | 87,786 | 23,366 | 13,884 | 116,830 | 17,242 |
| Replayed | Fixed, similar stock | 96.4% | 7.5% | 140,981 | 22,643 | 22,118 | 113,215 | 13,051 |

- **On simulated demand, the proposed policy does not fill more demand at similar stock** (-0.06 points, 90% of
  runs from -0.27 to +0.13). Its lower cost there comes only from placing half as many orders, and so from
  the assumed cost per order. At service levels of 80% and below it fills less than fixed cover would.
- On replayed sales it fills 1.8 points more at similar stock (95% range 1.5 to 2.2). Most of this comes from 662
  products that had paused before a forecast and that the simple policy does not restock (86.1% against 70.7%).
  For all other products the fill rates are 99.7% and 99.5%.

| Scenario, simulated demand | Fill rate: proposed | Fixed, 4 weeks | Assumed total cost: proposed | Fixed, 4 weeks |
| --- | --- | --- | --- | --- |
| Base | 96.6% | 95.3% | 85,411 | 136,596 |
| Demand +20%, not foreseen | 95.5% | 93.8% | 99,087 | 154,316 |
| Demand -20%, not foreseen | 97.5% | 96.6% | 73,527 | 120,570 |
| Lead time 14 days, planned | 94.2% | 90.7% | 121,830 | 150,732 |
| Lead time 14 days, unplanned | 91.9% | 90.7% | 99,152 | 150,732 |
| Service level 90% | 96.2% | 95.3% | 77,708 | 136,596 |
| Service level 99% | 97.3% | 95.3% | 117,340 | 136,596 |
| Budget 40,400 per review | 75.4% | 75.4% | 130,743 | 140,186 |
| Holding cost doubled | 96.5% | 95.3% | 107,001 | 153,098 |
| Ordering cost a fifth | 96.3% | 95.3% | 45,426 | 55,835 |

The policies hold different stock in this table. **With half the usual spending, the proposed policy is not
better:** the same fill rate with stockouts on 37% of product days against 25%, because it buys few large orders.

**Limits.** All products share one lead time, pack size, minimum order and cost structure. Deliveries are always
complete. Stock does not expire. Lost customers and substitutes are ignored. Real sales may already be
limited by empty shelves. The budget choice looks one review ahead and does not make orders smaller. The default
forecast model was chosen with the same backtest windows that are replayed, which may favour the proposed policy.
Each report comes from one set of assumptions; other costs can change the ranking.
