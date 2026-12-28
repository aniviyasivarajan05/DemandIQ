"""One small LSTM for all products that forecasts every day of the horizon at once.

The LSTM reads the recent days of a product. Its summary, together with the product embeddings and
the calendar, event, SNAP and price values of each target date, gives the forecast of that date.
Forecasts are never fed back in. As for the other machine learning models, events and prices of
the forecast period are assumed to be known in advance.

Everything learned from data (scales, average prices, event names and weights) comes from days up
to the training end. `fit` cuts off all later days before it does anything else.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from demandiq.errors import DatasetError, DataValidationError
from demandiq.evaluation.metrics import rmsse_scale
from demandiq.forecasting.run import FORECAST_COLUMNS, KEY

logger = logging.getLogger(__name__)

SEED = 42
THREADS = 8
RECENT_DAYS = 28
CALENDAR_SIZE = 8
UNKNOWN_SHARE = 0.1
MAX_LOG_RATIO = 5.0  # A forecast is at most about 150 times the recent level.


@dataclass(frozen=True)
class Panel:
    """Daily values of one store as arrays with one row per product and one column per date."""

    dates: pd.DatetimeIndex
    products: pd.DataFrame  # store_id, product_id, category, department
    units: np.ndarray  # Zero on days before the product was on sale.
    price: np.ndarray  # Missing on those days.
    listed: np.ndarray
    snap: np.ndarray  # One value per date, as are the events.
    events: list[frozenset[str]]

    def until(self, last: pd.Timestamp) -> "Panel":
        count = int((self.dates <= last).sum())
        return replace(
            self, dates=self.dates[:count], units=self.units[:, :count],
            price=self.price[:, :count], listed=self.listed[:, :count], snap=self.snap[:count],
            events=self.events[:count])

    def position(self, date: pd.Timestamp) -> int:
        try:
            return self.dates.get_loc(date)
        except KeyError as exc:
            raise DataValidationError(f"The sales data has no {date:%Y-%m-%d}") from exc


def make_panel(sales: pd.DataFrame) -> Panel:
    """Arrange the sales of one store, checking that no day is missing once a product is listed."""
    if sales["store_id"].nunique() != 1:
        raise DataValidationError("The LSTM needs the sales of exactly one store")
    dates = pd.date_range(sales["date"].min(), sales["date"].max())
    table = sales[[*KEY, "category", "department"]].drop_duplicates("product_id")
    table = table.astype(str).sort_values("product_id", ignore_index=True)
    rows = pd.Index(table["product_id"]).get_indexer(sales["product_id"].astype(str))
    columns = dates.get_indexer(sales["date"])
    on_sale = sales["is_listed"].to_numpy(bool)

    shape = (len(table), len(dates))
    listed = np.zeros(shape, dtype=bool)
    listed[rows, columns] = on_sale
    if (listed[:, :-1] & ~listed[:, 1:]).any():
        raise DataValidationError("The LSTM needs one row for every day after a product was listed")
    units, price = np.zeros(shape, dtype="float32"), np.full(shape, np.nan, dtype="float32")
    units[rows[on_sale], columns[on_sale]] = sales["units_sold"].to_numpy()[on_sale]
    price[rows[on_sale], columns[on_sale]] = sales["price"].to_numpy("float64")[on_sale]

    days = sales.drop_duplicates("date").set_index("date").reindex(dates)
    names = days[["event_name_1", "event_name_2"]].astype(object).to_numpy()
    return Panel(
        dates, table, units, price, listed, days["snap"].eq(True).to_numpy("float32"),
        [frozenset(name for name in row if isinstance(name, str)) for row in names])


class Network(nn.Module):
    def __init__(self, sizes: dict[str, int], hidden: int, dropout: float, horizon: int):
        super().__init__()
        self.product = nn.Embedding(sizes["products"] + 1, 8)  # The last one: unknown product.
        self.department = nn.Embedding(sizes["departments"], 3)
        self.category = nn.Embedding(sizes["categories"], 2)
        self.calendar = nn.Linear(sizes["calendar"], CALENDAR_SIZE)
        self.lead = nn.Embedding(horizon, 4)
        self.lstm = nn.LSTM(3 + CALENDAR_SIZE, hidden, batch_first=True)
        # Embeddings, two sales levels, target price, target calendar and days ahead.
        self.output = nn.Sequential(
            nn.Linear(hidden + 13 + 2 + 1 + CALENDAR_SIZE + 4, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 1))
        # Start from the recent sales level, so that training only has to learn differences.
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Return the logarithm of scaled sales, with one row per sample and one column per day."""
        past = torch.cat([batch["past"], self.calendar(batch["past_calendar"])], dim=2)
        _, (state, _) = self.lstm(past)
        fixed = torch.cat([
            state[-1], self.product(batch["product"]), self.department(batch["department"]),
            self.category(batch["category"]), batch["levels"]], dim=1)
        days = batch["price"].shape[1]
        lead = self.lead.weight[:days].expand(len(fixed), -1, -1)
        future = torch.cat([
            fixed[:, None].expand(-1, days, -1), batch["price"][:, :, None],
            self.calendar(batch["calendar"]), lead], dim=2)
        ratio = self.output(future).squeeze(2).clamp(-MAX_LOG_RATIO, MAX_LOG_RATIO)
        return batch["levels"][:, :1] + ratio


def tweedie_loss(log_mean: torch.Tensor, actual: torch.Tensor, power: float) -> torch.Tensor:
    """Tweedie deviance without its constant part. It suits sales with many exact zeros."""
    return (torch.exp((2 - power) * log_mean) / (2 - power)
            - actual * torch.exp((1 - power) * log_mean) / (1 - power)).mean()


class LstmModel:
    name = "lstm"

    def __init__(self, settings: dict, horizon: int):
        self.settings = settings
        self.horizon = horizon
        self.device = choose_device()
        self.learned: dict = {}
        self.network: Network | None = None

    def fit(
        self, panel: Panel, last: pd.Timestamp, epochs: int,
        after_epoch: Callable[[int], None] | None = None,
    ) -> "LstmModel":
        """Train on sales up to and including `last`, calling `after_epoch` after each epoch."""
        settings = self.settings
        panel = panel.until(last)
        torch.set_num_threads(THREADS)
        torch.manual_seed(SEED)
        random = np.random.default_rng(SEED)
        rows, ends = self.training_samples(panel)
        self.learned = self._learn_scales(panel, rows)
        self.network = self._make_network()
        inputs = self._inputs(panel)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=settings["learning_rate"])
        size = settings["batch_size"]
        for epoch in range(1, epochs + 1):
            for group in optimizer.param_groups:  # The same for any total number of epochs.
                group["lr"] = settings["learning_rate"] * settings["decay"] ** (epoch - 1)
            count = min(settings["samples"], len(rows))
            chosen = random.choice(len(rows), count, replace=False)
            self.network.train()
            total = 0.0
            for start in range(0, count, size):
                part = chosen[start:start + size]
                batch = self._batch(inputs, rows[part], ends[part])
                # Some training samples hide which product they are, so that the model can also
                # forecast products that are too new to have any training samples.
                hidden = torch.from_numpy(random.random(len(part)) < UNKNOWN_SHARE).to(self.device)
                batch["product"] = batch["product"].masked_fill(hidden, len(panel.products))
                actual = self._window(inputs["units"], rows[part], ends[part] + 1, self.horizon)
                loss = tweedie_loss(self.network(batch), actual, settings["power"])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.network.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(part)
            logger.debug("Epoch %d: training loss %.4f", epoch, total / count)
            if after_epoch is not None:
                after_epoch(epoch)
        return self

    def training_samples(self, panel: Panel) -> tuple[np.ndarray, np.ndarray]:
        """Products and forecast origins whose whole horizon lies inside the panel.

        A product needs four weeks on sale before the origin. As products are never delisted, all
        of its target days are on sale too.
        """
        final = len(panel.dates) - 1 - self.horizon
        first = max(RECENT_DAYS - 1, final - self.settings["training_days"] + 1)
        if final < first:
            raise DataValidationError("Too little sales history to train the LSTM")
        known = panel.listed[:, first - RECENT_DAYS + 1:final - RECENT_DAYS + 2]
        rows, columns = np.nonzero(known)
        if len(rows) == 0:
            raise DataValidationError("No product has enough sales history to train the LSTM")
        return rows, columns + first

    def predict(self, panel: Panel, origin: pd.Timestamp) -> pd.DataFrame:
        """Forecast the horizon after `origin` for products on sale then, in the common format."""
        end = panel.position(origin)
        target = panel.dates[end + 1:end + 1 + self.horizon]
        if len(target) < self.horizon:
            raise DataValidationError("Calendar and prices are needed for the whole horizon")
        if panel.products["product_id"].tolist() != self.learned["products"]:
            raise DataValidationError("The LSTM was trained on other products")
        torch.set_num_threads(THREADS)
        rows = np.flatnonzero(panel.listed[:, end])
        panel = panel.until(target[-1])
        # Remove the sales of the forecast period, so that they cannot reach the model.
        units = panel.units.copy()
        units[:, end + 1:] = 0
        inputs = self._inputs(replace(panel, units=units))
        self.network.eval()
        values = []
        with torch.no_grad():
            for part in np.array_split(rows, max(1, -(-len(rows) // 1024))):
                output = self.network(self._batch(inputs, part, np.full(len(part), end)))
                values.append(torch.exp(output).cpu().numpy())
        forecast = np.concatenate(values).astype("float64") * self.learned["scale"][rows][:, None]
        if not np.isfinite(forecast).all():
            raise DataValidationError("The LSTM returned forecasts that are not finite numbers")
        table = panel.products.iloc[rows]
        return pd.DataFrame({
            "store_id": np.repeat(table["store_id"].to_numpy(), self.horizon),
            "product_id": np.repeat(table["product_id"].to_numpy(), self.horizon),
            "date": np.tile(target, len(rows)), "model": self.name,
            "forecast": forecast.ravel(), "forecast_origin": origin,
        })[FORECAST_COLUMNS]

    def save(self, path: Path) -> None:
        learned = {key: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
                   for key, value in self.learned.items()}
        torch.save({"settings": self.settings, "horizon": self.horizon, "learned": learned,
                    "weights": self.network.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "LstmModel":
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            model = cls(saved["settings"], saved["horizon"])
            model.learned = {key: value.numpy() if isinstance(value, torch.Tensor) else value
                             for key, value in saved["learned"].items()}
            model.network = model._make_network()
            model.network.load_state_dict(saved["weights"])
        except Exception as exc:  # A damaged file can fail in many ways.
            raise DatasetError(f"Cannot load model {path}: {exc}") from exc
        return model

    def _learn_scales(self, panel: Panel, rows: np.ndarray) -> dict:
        """Scales and averages of each product over the days it was on sale in `panel`.

        Units are divided by the RMSSE scale, the typical day-to-day change, so that errors count
        equally for slow and fast sellers, as they do in the main accuracy metric.
        """
        count = len(panel.products)
        scale, mean = np.ones(count, dtype="float32"), np.zeros(count, dtype="float32")
        price = np.ones(count, dtype="float32")
        for row in range(count):
            on_sale = panel.listed[row]
            if not on_sale.any():
                continue
            history = panel.units[row, on_sale].astype("float64")
            squared = rmsse_scale(history)
            scale[row] = np.sqrt(squared) if np.isfinite(squared) else 1.0
            mean[row] = history.mean() / scale[row]
            average = np.nanmean(panel.price[row, on_sale]) if (
                np.isfinite(panel.price[row, on_sale]).any()) else 1.0
            price[row] = average if average > 0 else 1.0
        trained = np.zeros(count, dtype=bool)
        trained[rows] = True
        return {
            "products": panel.products["product_id"].tolist(),
            "departments": sorted(panel.products["department"].unique()),
            "categories": sorted(panel.products["category"].unique()),
            "events": sorted(set().union(*panel.events)),
            "scale": scale, "mean": np.maximum(mean, 0.01), "price": price, "trained": trained,
        }

    def _make_network(self) -> Network:
        sizes = {name: len(self.learned[name]) for name in ("products", "departments", "categories")}
        sizes["calendar"] = 12 + len(self.learned["events"])
        return Network(
            sizes, self.settings["hidden"], self.settings["dropout"], self.horizon).to(self.device)

    def _inputs(self, panel: Panel) -> dict[str, torch.Tensor]:
        """Scaled values of every product and date, padded so that windows can start early."""
        learned = self.learned
        pad = self._padding
        units = panel.units / learned["scale"][:, None]
        price = np.log(np.maximum(panel.price, 0.01) / learned["price"][:, None])
        running = np.cumsum(np.pad(units.astype("float64"), ((0, 0), (pad + 1, 0))), axis=1)
        days = np.cumsum(np.pad(panel.listed, ((0, 0), (pad + 1, 0))), axis=1)
        sums = running[:, RECENT_DAYS:] - running[:, :-RECENT_DAYS]
        counts = days[:, RECENT_DAYS:] - days[:, :-RECENT_DAYS]
        mean = learned["mean"][:, None]
        # The mean of the last 28 days, with the long-term mean counted as one more day. This
        # keeps it above zero for products that sold nothing.
        level = np.log((sums[:, pad - RECENT_DAYS + 1:] + mean) / (counts[:, pad - RECENT_DAYS + 1:] + 1))
        product = np.where(
            learned["trained"], np.arange(len(panel.products)), len(panel.products))
        arrays = {
            "units": self._pad(units, pad), "price": self._pad(np.nan_to_num(price), pad),
            "listed": self._pad(panel.listed, pad), "level": level,
            "mean": np.log(learned["mean"]),
            "calendar": np.pad(self._calendar(panel), ((pad, 0), (0, 0))),
        }
        tensors = {name: torch.from_numpy(np.ascontiguousarray(value, dtype="float32")).to(self.device)
                   for name, value in arrays.items()}
        for name, codes in (
            ("product", product),
            ("department", pd.Index(learned["departments"]).get_indexer(panel.products["department"])),
            ("category", pd.Index(learned["categories"]).get_indexer(panel.products["category"])),
        ):
            tensors[name] = torch.from_numpy(np.asarray(codes, dtype="int64")).to(self.device)
        return tensors

    @staticmethod
    def _pad(values: np.ndarray, pad: int) -> np.ndarray:
        return np.pad(values, ((0, 0), (pad, 0)))

    def _calendar(self, panel: Panel) -> np.ndarray:
        """Weekday, time of year and month, SNAP and events of each date."""
        dates, names = panel.dates, self.learned["events"]
        angle = 2 * np.pi * dates.day_of_year.to_numpy() / 365.25
        events = np.array([[name in day for name in names] for day in panel.events], dtype="float32")
        return np.column_stack([
            np.eye(7)[dates.day_of_week], np.sin(angle), np.cos(angle), dates.day / 31, panel.snap,
            [len(day) > 0 for day in panel.events], events.reshape(len(dates), len(names)),
        ])

    def _batch(self, inputs: dict, rows: np.ndarray, ends: np.ndarray) -> dict[str, torch.Tensor]:
        """Model inputs for forecasts of `rows` made at the end of day `ends`."""
        lookback = self.settings["lookback"]
        starts = ends - lookback + 1
        past = torch.stack([
            torch.log1p(self._window(inputs["units"], rows, starts, lookback)),
            self._window(inputs["price"], rows, starts, lookback),
            self._window(inputs["listed"], rows, starts, lookback),
        ], dim=2)
        row, end = (torch.from_numpy(item).to(self.device) for item in (rows, ends))
        return {
            "past": past,
            "past_calendar": self._days(inputs["calendar"], starts, lookback),
            "levels": torch.stack([inputs["level"][row, end], inputs["mean"][row]], dim=1),
            "price": self._window(inputs["price"], rows, ends + 1, self.horizon),
            "calendar": self._days(inputs["calendar"], ends + 1, self.horizon),
            **{name: inputs[name][row] for name in ("product", "department", "category")},
        }

    def _window(self, values, rows, starts, days):
        row = torch.from_numpy(rows).to(self.device)[:, None]
        return values[row, self._columns(starts, days)]

    def _days(self, values, starts, days):
        return values[self._columns(starts, days)]

    def _columns(self, starts, days):
        first = torch.from_numpy(starts + self._padding).to(self.device)
        return first[:, None] + torch.arange(days, device=self.device)

    @property
    def _padding(self) -> int:
        return max(self.settings["lookback"], RECENT_DAYS)


def choose_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
