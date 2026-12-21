"""Builds the benchmark knowledge base and the test cases (dataset items).

Run it once:
    python benchmark_data.py

It writes, next to this file, into data/:
    benchmark_orders.json      30 orders, same shape as agents/data/orders.json
    benchmark_delivery.json    delivery events, same shape as agents/data/delivery_info.json
    benchmark_items.json       the test cases: customer message + expected facts

The expected answers are computed from the order data by code, never typed by hand
and never written by an LLM. Rebuilding gives the same files every time (fixed seed).
"""
import json
import random
import re
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
ORDERS_FILE = DATA_DIR / "benchmark_orders.json"
DELIVERY_FILE = DATA_DIR / "benchmark_delivery.json"
ITEMS_FILE = DATA_DIR / "benchmark_items.json"

SEED = 42
ORDER_COUNT = 30
NO_TRACKING_COUNT = 3  # orders placed but with no delivery event yet

CATALOG = [
    ("SKU-TSHIRT-BLK-M", "Black Cotton T-Shirt (M)", 1500),
    ("SKU-SOCKS-3PK", "Cotton Socks 3-Pack", 899),
    ("SKU-HEADPHONE-OE", "Wireless Over-Ear Headphones", 7999),
    ("SKU-CASE-IP15", "Protective Phone Case (iPhone 15)", 1299),
    ("SKU-CABLE-USBC-2M", "USB-C Charging Cable 2m", 1099),
    ("SKU-SHOES-TR-42", "Trail Running Shoes (Size 42)", 12000),
    ("SKU-BOTTLE-750", "Steel Water Bottle 750ml", 2450),
    ("SKU-BACKPACK-20L", "Daypack Backpack 20L", 5990),
    ("SKU-LAMP-DESK", "LED Desk Lamp", 3275),
    ("SKU-MOUSE-WL", "Wireless Mouse", 2199),
    ("SKU-NOTEBOOK-A5", "Dotted Notebook A5", 1249),
    ("SKU-MUG-CER", "Ceramic Coffee Mug", 1375),
    ("SKU-HOODIE-GRY-L", "Grey Fleece Hoodie (L)", 4899),
    ("SKU-YOGA-MAT", "Non-Slip Yoga Mat", 3150),
]

# (city, timezone offset in hours): each route is hub, hub, ..., local delivery station
ROUTES = [
    [("Columbus, OH", -4), ("Indianapolis, IN", -4), ("Chicago, IL", -5)],
    [("Phoenix, AZ", -7), ("Albuquerque, NM", -6), ("Denver, CO", -6)],
    [("Memphis, TN", -5), ("Louisville, KY", -4), ("Nashville, TN", -5)],
    [("Dallas, TX", -5), ("Waco, TX", -5), ("Austin, TX", -5)],
    [("Atlanta, GA", -4), ("Charlotte, NC", -4), ("Raleigh, NC", -4)],
    [("Seattle, WA", -7), ("Portland, OR", -7), ("Eugene, OR", -7)],
    [("Boston, MA", -4), ("Hartford, CT", -4), ("New York, NY", -4)],
    [("Kansas City, MO", -5), ("Omaha, NE", -5), ("Des Moines, IA", -5)],
]
KINDS = ["sorting facility", "hub", "local delivery station"]

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def build_orders_and_events():
    rng = random.Random(SEED)
    orders, events = [], []
    # fixed mix of final states, shuffled: Delivered, Out for delivery, Transit, no tracking
    states = (["Delivered"] * 8 + ["Out for delivery"] * 9 + ["Transit"] * (ORDER_COUNT - 17 - NO_TRACKING_COUNT)
              + ["No tracking"] * NO_TRACKING_COUNT)
    rng.shuffle(states)
    for i, state in enumerate(states):
        order_id = f"ORD-{60001 + i * 7}"
        placed = datetime(2026, 10, 1, 9, 0, tzinfo=timezone.utc) + timedelta(
            days=rng.randint(0, 40), hours=rng.randint(0, 12), minutes=rng.choice([0, 12, 35, 48]))
        products = []
        for sku, name, price in rng.sample(CATALOG, rng.choice([1, 2, 2, 3])):
            products.append({"product_id": sku, "product_name": name,
                             "quantity": rng.choice([1, 1, 2, 3]), "unit_price_cents": price})
        expected = (placed + timedelta(days=rng.randint(5, 9))).date()
        orders.append({
            "order_id": order_id,
            "customer_id": f"CUST-{1001 + i}",
            "order_date": placed.isoformat(),
            "products": products,
            "amount_paid_cents": sum(p["quantity"] * p["unit_price_cents"] for p in products),
            "currency": "USD",
            "expected_delivery_date": expected.isoformat(),
        })
        if state == "No tracking":
            continue
        route = rng.choice(ROUTES)
        # how many hubs the parcel has reached: Delivered and Out for delivery end on the last stop
        reached = 3 if state in ("Delivered", "Out for delivery") else rng.randint(1, 2)
        when = placed + timedelta(days=1)
        for step in range(reached):
            city, offset = route[step]
            when += timedelta(days=rng.randint(1, 2), hours=rng.randint(0, 5), minutes=rng.randint(0, 59))
            last = step == reached - 1
            final = state if last else "Transit"
            local = when.astimezone(timezone(timedelta(hours=offset))).replace(second=0, microsecond=0)
            events.append({
                "order_id": order_id,
                "reached_location": f"{city} {KINDS[step]}",
                "reached_date": local.isoformat(),
                "next_destination": None if (last and final != "Transit") else f"{route[step + 1][0]} {KINDS[step + 1]}",
                "expected_delivery_date": expected.isoformat(),
                "status": final,
            })
    return orders, events


def date_patterns(day: date) -> list[str]:
    """Regexes for the ways a model writes one date: 2026-10-09, October 9, 2026, Oct 9, 2026, 9 October 2026."""
    month, d, y = MONTHS[day.month - 1], day.day, day.year
    return [
        rf"{y}-{day.month:02d}-{d:02d}",
        rf"(?:{month}|{month[:3]}\.?)\s+0?{d}(?:st|nd|rd|th)?,?\s+{y}",
        rf"0?{d}(?:st|nd|rd|th)?\s+(?:{month}|{month[:3]}\.?),?\s+{y}",
    ]


def build_items(orders, events):
    """Two test cases per order: a details question and a tracking question."""
    by_order = {}
    for event in events:
        by_order.setdefault(event["order_id"], []).append(event)

    # strings that belong to some order, used to build each case's "must not appear" list
    owners = {}
    for order in orders:
        owners.setdefault(order["order_id"], set()).add(order["order_id"])
        owners[order["order_id"]].add(f"{order['amount_paid_cents'] / 100:.2f}")
        for p in order["products"]:
            owners[order["order_id"]].add(p["product_name"])
    for event in events:
        owners[event["order_id"]].add(event["reached_location"])
        if event["next_destination"]:
            owners[event["order_id"]].add(event["next_destination"])
    everything = set().union(*owners.values())

    items = []
    for order in orders:
        oid = order["order_id"]
        history = sorted(by_order.get(oid, []), key=lambda e: e["reached_date"])
        expected_day = date.fromisoformat(order["expected_delivery_date"])

        # ---- details case ----
        facts = [{"label": "order date", "patterns": date_patterns(datetime.fromisoformat(order["order_date"]).date())},
                 {"label": "amount paid", "patterns": [re.escape(f"{order['amount_paid_cents'] / 100:.2f}")]},
                 {"label": "currency", "patterns": ["USD"]},
                 {"label": "expected delivery date", "patterns": date_patterns(expected_day)}]
        for p in order["products"]:
            name = re.escape(p["product_name"])
            q = p["quantity"]
            facts.append({"label": f"product: {p['product_name']}", "patterns": [name]})
            # quantity written next to the product name, either side: "2 x Name", "Name x 2", "Name (qty 2)"
            facts.append({"label": f"quantity of {p['product_name']}", "patterns": [
                rf"{name}.{{0,40}}?\b{q}\b", rf"\b{q}\b.{{0,15}}?{name}"]})
            facts.append({"label": f"unit price of {p['product_name']}",
                          "patterns": [re.escape(f"{p['unit_price_cents'] / 100:.2f}")]})
        items.append(make_item(oid, "details", f"Can you give me the details of my order {oid}? "
                               "I want to see what I bought and how much I paid.",
                               ["fetch_order_details"], facts, order, owners, everything))

        # ---- tracking case ----
        if not history:
            facts = [{"label": "no tracking yet", "patterns": [r"no (?:tracking|delivery)(?: \w+)? (?:updates?|events?|information)", r"no (?:updates?|events?)",
                                                              r"not (?:yet )?(?:been )?(?:shipped|dispatched)", r"no tracking"]},
                     {"label": "expected delivery date", "patterns": date_patterns(expected_day)}]
        else:
            latest = history[-1]
            words = {"Transit": [r"in transit", r"transit", r"on (?:its|the) way"],
                     "Out for delivery": [r"out for delivery"],
                     "Delivered": [r"delivered"]}[latest["status"]]
            facts = [{"label": "status", "patterns": words},
                     {"label": "current location", "patterns": [re.escape(latest["reached_location"])]},
                     {"label": "expected delivery date", "patterns": date_patterns(expected_day)}]
            if latest["next_destination"]:
                facts.append({"label": "next destination", "patterns": [re.escape(latest["next_destination"])]})
            for earlier in history[:-1]:
                facts.append({"label": f"earlier stop: {earlier['reached_location']}",
                              "patterns": [re.escape(earlier["reached_location"])]})
        items.append(make_item(oid, "tracking", f"Where is my order {oid}? I would like to know the latest status.",
                               ["fetch_delivery_info"], facts, order, owners, everything))
    return items


def make_item(order_id, kind, message, tools, facts, order, owners, everything):
    # a "wrong fact" is a value from another order that this order does not also have
    forbidden = sorted(everything - owners[order_id])
    # money amounts of other orders only count when they cannot be one of this order's unit prices
    own_prices = {f"{p['unit_price_cents'] / 100:.2f}" for p in order["products"]}
    own_prices |= {f"{p['unit_price_cents'] * p['quantity'] / 100:.2f}" for p in order["products"]}
    forbidden = [f for f in forbidden if f not in own_prices]
    return {
        "id": f"{order_id}-{kind}",
        "input": {"order_id": order_id, "message": message},
        "expected_output": {"facts": facts, "expected_tools": tools, "forbidden": forbidden},
        "metadata": {"kind": kind, "order_id": order_id},
    }


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    DATA_DIR.mkdir(exist_ok=True)
    orders, events = build_orders_and_events()
    items = build_items(orders, events)
    for path, data in ((ORDERS_FILE, orders), (DELIVERY_FILE, events), (ITEMS_FILE, items)):
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    logger.info("%d orders, %d delivery events, %d test cases written to %s",
                len(orders), len(events), len(items), DATA_DIR)


if __name__ == "__main__":
    main()
