"""Which analyses the data in each dataset allows, and why the others are refused."""

from demandiq.errors import ConfigurationError, UnsupportedAnalysisError

ANALYSES = (
    "demand_forecasting", "inventory_planning", "revenue_forecasting", "price_analysis",
    "promotion_analysis", "rfm_analysis", "retention_analysis", "return_analysis",
    "basket_analysis", "reorder_behavior",
)


def _no_customers(name: str) -> dict[str, str]:
    reason = f"{name} has no individual customers or purchases"
    return {
        **dict.fromkeys(
            ("rfm_analysis", "retention_analysis", "basket_analysis", "reorder_behavior"), reason),
        "return_analysis": f"{name} does not record returns",
    }


_NOT_UNITS = "Rossmann sales are money, not units, and are not split by product"
_NOT_DAILY = (
    "Online Retail II lists transactions, which have not been converted to daily sales; days "
    "without sales are not recorded"
)
_NO_DATES = "Instacart has no dates, prices or quantities, only the order of each user's baskets"

# Every analysis that is not listed for a dataset is supported.
UNSUPPORTED = {
    "csv": _no_customers("the common sales format"),
    "m5": {
        "promotion_analysis": "M5 does not record promotions",
        **_no_customers("M5"),
    },
    "favorita": {
        "inventory_planning": "Favorita sales are per product family, not per product, and "
                              "families may mix units such as items and kilograms",
        "revenue_forecasting": "Favorita has no prices",
        "price_analysis": "Favorita has no prices",
        **_no_customers("Favorita"),
    },
    "rossmann": {
        "demand_forecasting": _NOT_UNITS,
        "inventory_planning": _NOT_UNITS,
        "price_analysis": "Rossmann has no prices or products",
        **_no_customers("Rossmann"),
    },
    "online_retail_ii": {
        "demand_forecasting": _NOT_DAILY,
        "inventory_planning": _NOT_DAILY,
        "revenue_forecasting": _NOT_DAILY,
        "promotion_analysis": "Online Retail II does not record promotions",
    },
    "instacart": {
        name: _NO_DATES for name in ANALYSES if name not in ("basket_analysis", "reorder_behavior")
    },
}


def supported_analyses(dataset: str) -> tuple[str, ...]:
    return tuple(name for name in ANALYSES if name not in _unsupported(dataset))


def require_analysis(dataset: str, analysis: str) -> None:
    """Raise UnsupportedAnalysisError if the dataset does not allow the analysis."""
    if analysis not in ANALYSES:
        raise ConfigurationError(
            f"Unknown analysis {analysis!r}; choose one of {', '.join(ANALYSES)}")
    reason = _unsupported(dataset).get(analysis)
    if reason:
        raise UnsupportedAnalysisError(
            f"{dataset} does not support {analysis}: {reason}. "
            f"Supported: {', '.join(supported_analyses(dataset))}. Datasets that support "
            f"{analysis}: {', '.join(d for d in UNSUPPORTED if analysis not in UNSUPPORTED[d])}"
        )


def _unsupported(dataset: str) -> dict[str, str]:
    if dataset not in UNSUPPORTED:
        raise ConfigurationError(
            f"Unknown dataset {dataset!r}; choose one of {', '.join(UNSUPPORTED)}")
    return UNSUPPORTED[dataset]
