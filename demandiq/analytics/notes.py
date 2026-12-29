"""Limits of the market analyses, shown with their results in the reports and by the API.

They are kept apart from the analyses, so that the API can state them without loading the
statistics libraries.
"""

NO_PROFIT = "There is no cost data, so profit and return on promotions are not calculated."
RETAIL_NOTE = (
    "These are patterns in past transactions of one UK online retailer, not causes. Its customers "
    "are unrelated to those of any other dataset.")
GROCERY_NOTE = (
    "These are patterns in past Instacart orders, not causes. The data has no dates, prices or "
    "quantities, and its users are unrelated to the customers of any other dataset.")
PRICE_NOTE = (
    "These are associations, not proven effects of price. Prices are not changed at random: they may "
    "be cut because a product sells badly or is being cleared, or together with advertising that the "
    f"data does not record. {NO_PROFIT}")
PROMOTION_NOTE = (
    "These are associations, not proven effects of promotions. Promotions are planned: they are often "
    "placed in busy periods, on popular products and together with advertising or lower prices, which "
    "raise sales as well. Customers may also buy earlier instead of more, which makes the days without "
    f"promotions look weaker. {NO_PROFIT}")
