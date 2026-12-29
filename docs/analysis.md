# Analyses

Exploration, customers, baskets, prices and promotions. The results describe associations, not causes.

## Exploratory analysis

```powershell
.\.venv\Scripts\python.exe -m demandiq explore
```

For each converted store, this writes `summary.md`, `report.html` (interactive charts, viewable
offline) and one CSV file per table to `data/reports/m5_<store>/`. Rows before a product went on
sale are excluded. The results describe associations, not causes.

## Customer and product analysis

Each analysis has one command and works on one converted dataset. Any other dataset is refused with the
reason.

```powershell
.\.venv\Scripts\python.exe -m demandiq segment-customers --dataset online_retail_ii
.\.venv\Scripts\python.exe -m demandiq retention --dataset online_retail_ii
.\.venv\Scripts\python.exe -m demandiq returns --dataset online_retail_ii
.\.venv\Scripts\python.exe -m demandiq baskets --dataset instacart
.\.venv\Scripts\python.exe -m demandiq reorders --dataset instacart
```

Tables, `summary.md` and `report.html` are saved to `data/reports/<dataset>/<analysis>/`. The results
describe patterns, not causes. The customers of Online Retail II and the users of Instacart are different
people and are never combined.

**Customer value.** Recency is the number of days from the last purchase to 2011-12-10, the day after the
last transaction. Frequency is the number of orders. Net value is sales minus cancellations and returns.

- Lines without a customer ID (233,126 product lines, £2.57 million net) and lines that are not products
  (5,813 lines, -£0.07 million net) are left out. The rest is 86.8% of the total net value.
- The source does not link cancellations to orders. A cancellation is matched to the latest earlier sale
  with the same customer, product, price and quantity. An order cancelled completely is not a purchase.
  Other cancellations only lower the net value.

**Segments.** The first rule that applies decides. "Active" means a purchase in the last 90 days.

| Segment | Rule | Customers | Share of net value |
| --- | --- | --- | --- |
| New | First purchase in the last 90 days | 591 (10.1%) | 2.3% |
| Champions | Active, at least 10 orders, net value in the top 20% | 708 (12.1%) | 60.9% |
| Loyal | Active, at least 4 orders | 1,087 (18.6%) | 15.1% |
| Occasional | Active, fewer than 4 orders | 490 (8.4%) | 2.6% |
| At risk | Last purchase 91 to 365 days ago, at least 4 orders | 544 (9.3%) | 8.5% |
| Cooling off | Last purchase 91 to 365 days ago, fewer than 4 orders | 830 (14.2%) | 3.3% |
| Lost | Last purchase more than 365 days ago | 1,589 (27.2%) | 7.2% |

The names are labels for these rules, not predictions. The limits are chosen by judgement.

**Clusters.** K-means runs on standardised logarithms of the same three values, for 2 to 8 clusters and ten
seeds each. The best silhouette wins among counts with at least 3 clusters, a mean agreement between seeds
of at least 0.9 and at least 5% of customers in every cluster. This selects four clusters. Their
silhouette of 0.37 is weak: they divide a continuous spread and are not distinct types. Two clusters
score 0.44 but only separate active from inactive customers. Agreement with the segments is partial
(adjusted Rand index 0.35), so the rule-based segments, which are easier to explain, are the main result.
The 57 outliers, possibly wholesale buyers, hold 28.5% of net value.

**Retention.** Of customers first seen after December 2009, 20.9% bought again one month later, 18.4% after
six months and 18.4% after twelve. The December 2009 cohort is reported separately because it includes
earlier customers, and the incomplete last month is left out of averages.

**Returns.** Return rates are units cancelled or returned per unit sold, ranked for products in at least 50
orders. `largest_return_share` shows when a single cancellation decides the rate, which is so for 12 of the
15 highest.

**Baskets.** Pairs are counted with sparse matrices in the prior orders and kept only from 1,000 orders.
Support is the share of orders with both products, confidence the share of orders with one that also have
the other, and lift the support divided by what independent products would give. Of 11,318 pairs with a
lift above 1, 91.9% are confirmed in the train orders, with an approximate 95% interval above 1. Those are
later orders of the same users, so they show that pairs persist, not that they hold for other people.
The highest lifts are mostly varieties of one product.

**Reorders.** 59.0% of items had been ordered before by the same user. `days_since_prior_order` is capped at
30, so the analysis gives the median and the share at the cap, not a mean.

## Price and promotion analysis

```powershell
.\.venv\Scripts\python.exe -m demandiq elasticity --dataset m5
.\.venv\Scripts\python.exe -m demandiq what-if FOODS_3_681 1.25 --dataset m5
.\.venv\Scripts\python.exe -m demandiq promotions --dataset favorita
.\.venv\Scripts\python.exe -m demandiq promotion-revenue --dataset rossmann
```

Tables, `summary.md` and `report.html` are saved to `data/reports/m5_<store>/elasticity/`,
`data/reports/favorita/promotions/` and `data/reports/rossmann/promotions/`. `what-if` reads the saved
elasticity results and only prints its answer.

**These are associations, not effects.** Prices and promotions are planned: promotions are often placed in
busy periods, and prices cut because a product sells badly or together with advertising that the data does
not record. There is no cost data, so profit and return on promotions are not calculated.

**Price changes, M5 store CA_1.** Prices are set per week. 31% of the 3,049 products never changed price, the
median number of changes in five years is 1 and the median change is 7.5%. 35 product-weeks with a price
over 3 times above or below the product's median are treated as errors and left out of the estimates.

**Elasticity by department.** A Poisson regression on weekly units, which allows weeks without sales. Every
product is compared with itself and has its own trend. Every week has its own level in each department,
which absorbs season, events and SNAP. Weeks before a product went on sale and the reserved test period
are not used. An elasticity of -2 means sales about 2% lower where the price is 1% higher.

| Department | Elasticity (95% interval) | First half | Second half |
| --- | --- | --- | --- |
| FOODS_1 | -2.9 (-4.0 to -1.8) | -2.5 | -2.4 |
| FOODS_2 | -1.4 (-2.1 to -0.7) | -1.3 | -2.3 |
| FOODS_3 | -2.5 (-2.9 to -2.1) | -2.2 | -2.4 |
| HOBBIES_1 | -1.5 (-2.3 to -0.7) | -1.0 | -1.9 |
| HOBBIES_2 | -1.2 (-2.0 to -0.3) | -1.0 | -1.5 |
| HOUSEHOLD_1 | -2.3 (-3.4 to -1.2) | -1.2 | -2.1 |
| HOUSEHOLD_2 | -0.7 (-1.3 to -0.2) | -1.1 | -0.1 |

Only FOODS_2 differs between the halves by more than chance explains. The intervals are wide, so agreement
is a weak confirmation, and in the second half HOUSEHOLD_2 shows no clear link with price.

**Elasticity by product.** 493 products have at least 4 price changes, a price range of 10%, 104 weeks on
sale and 52 weeks with sales. The other 2,556 are marked as not enough data. Doubtful estimates are kept
and marked:

| Result | Products |
| --- | --- |
| Extreme, beyond 5 in either direction | 117 |
| Wrong sign, higher prices with higher sales | 120 (146 with extreme ones) |
| Not precise, interval includes zero or is wider than 1.5 either side | 246 |
| Not stable, halves differ | 2 |
| Not checked, too little variation in one half | 3 |
| Reliable | 5 |

- The five are all in FOODS_3, and three of them share the same price history, so they are not five
  independent findings. For most products, use the department estimate as a rough guide only.
- Prices stay the same for months while sales drift, so usual standard errors are far too small. The error
  is measured instead, by moving the prices in time. With prices moved to wrong dates, 12% of products still
  seem to react where 5% are expected, so product intervals remain somewhat too narrow.
- Only clear results pass, so reliable estimates tend to be too large.

**What-if.** Works for reliable products only. The new price must lie within the prices seen, and the change
must not exceed the largest single cut or rise seen. The range covers uncertainty in the elasticity, not
normal ups and downs in sales.

**Promoted items, Favorita.** The number of promoted items is related to a family's unit sales, controlling
for every store's weekday pattern, calendar months, holidays, events and make-up workdays. Dates before
2014-04-01, when promotions are first recorded, are left out. 26 of 33 families have enough promotions; in
25 sales are clearly higher with more promoted items, and in BREAD/BAKERY the difference is not clear.
Against no promoted items, the usual number goes with a median of 9% higher sales (9% as well when stores
are compared on the same date). School and office supplies, 591% higher, show the limits: promotions there
probably coincide with the start of school.

**Promotion days, Rossmann.** This is revenue, not units. On open days, a store takes 38.8% more on promotion
days than on the same weekday without a promotion, and 38.9% (36.0% to 41.9%) after allowing for months and
holidays. The difference falls from 60% on Mondays to 21% on Fridays and is similar in every year.
Promotions never run at weekends, so nothing can be said about those days.
