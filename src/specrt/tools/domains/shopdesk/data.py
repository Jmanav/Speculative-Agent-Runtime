"""Seeded ShopDesk fixtures: customers, orders, shipments, help-center articles.

phases.md step 1.4.

`generate_shop(seed)` is a pure function: the same seed always gives the same state.
Each episode calls it again to get its own fresh copy. Generation is cheap, and a
fresh object graph means one episode's refunds or address changes can never leak
into another episode (no shared mutable state, no deep-copy pitfalls).

All dates are relative to the fixed TODAY, never the wall clock.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any

TODAY = date(2026, 11, 1)

# Order status is a function of order age (days before TODAY).
PROCESSING_MAX_AGE = 5
SHIPPED_MAX_AGE = 15
MAX_AGE = 45
CANCEL_RATE = 0.1

OPEN_STATUSES = ("processing", "shipped")
IN_FLIGHT_SHIPMENT_STATUSES = ("in transit", "in transit", "out for delivery", "delayed")


@dataclass(frozen=True)
class Product:
    sku: str
    name: str
    price_cents: int


CATALOG: tuple[Product, ...] = (
    Product("SKU-101", "ceramic mug", 1450),
    Product("SKU-102", "desk lamp", 3999),
    Product("SKU-103", "wool throw blanket", 5900),
    Product("SKU-104", "wireless mouse", 2499),
    Product("SKU-105", "notebook set", 1299),
    Product("SKU-106", "water bottle", 1899),
    Product("SKU-107", "bluetooth speaker", 6450),
    Product("SKU-108", "phone stand", 999),
    Product("SKU-109", "chef's knife", 7400),
    Product("SKU-110", "yoga mat", 3150),
    Product("SKU-111", "backpack", 8900),
    Product("SKU-112", "scented candle", 1675),
    Product("SKU-113", "picture frame", 2250),
    Product("SKU-114", "travel adapter", 2799),
    Product("SKU-115", "tea sampler", 3325),
)

FIRST_NAMES = (
    "Alice", "Bob", "Carmen", "Deepak", "Elena", "Farah", "Gustavo", "Hana", "Ivan", "Jia",
    "Kofi", "Lena", "Mateo", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sven", "Tariq",
)  # fmt: skip
LAST_NAMES = (
    "Adams", "Bauer", "Chen", "Diaz", "Eriksen", "Fischer", "Gupta", "Haddad", "Ito", "Jensen",
    "Kowalski", "Lopez", "Moreau", "Nakamura", "Okafor", "Patel", "Rossi", "Silva", "Tanaka",
)  # fmt: skip
STREETS = (
    "Maple Ave", "Oak St", "Cedar Ln", "Birch Rd", "Elm St", "Willow Way", "Harbor Dr",
    "Hillcrest Blvd", "Lakeview Ter", "Mill Rd", "Orchard Ct", "Sunset Ave",
)  # fmt: skip
CITIES = (
    ("Portland", "OR", "97201"), ("Austin", "TX", "73301"), ("Denver", "CO", "80202"),
    ("Madison", "WI", "53703"), ("Raleigh", "NC", "27601"), ("Boise", "ID", "83702"),
    ("Tucson", "AZ", "85701"), ("Albany", "NY", "12207"),
)  # fmt: skip
CARRIERS = ("UPS", "FedEx", "USPS", "DHL")


@dataclass(frozen=True)
class LineItem:
    sku: str
    name: str
    quantity: int
    unit_price_cents: int

    @property
    def total_cents(self) -> int:
        return self.quantity * self.unit_price_cents


@dataclass
class Customer:
    customer_id: str
    name: str
    email: str
    address: str


@dataclass
class Order:
    order_id: str
    customer_id: str
    created: str  # ISO date
    status: str  # processing | shipped | delivered | cancelled
    items: tuple[LineItem, ...]
    total_cents: int
    shipping_address: str
    tracking_id: str | None
    refunded_cents: int = 0


@dataclass
class Shipment:
    tracking_id: str
    order_id: str
    carrier: str
    status: str  # in transit | out for delivery | delayed | delivered
    last_location: str
    estimated_delivery: str | None  # ISO date, for shipments still in flight
    delivered_on: str | None  # ISO date, for delivered shipments


@dataclass(frozen=True)
class Refund:
    order_id: str
    amount_cents: int


@dataclass(frozen=True)
class Article:
    article_id: str
    title: str
    body: str
    keywords: tuple[str, ...]


ARTICLES: tuple[Article, ...] = (
    Article(
        "KB-01",
        "Return policy",
        "You can return most items within 30 days of delivery for a full refund. "
        "Items must be unused and in their original packaging.",
        ("return", "returns", "window", "policy"),
    ),
    Article(
        "KB-02",
        "Refunds for damaged items",
        "If an item arrives damaged, we refund that item's full price. Refunds go back "
        "to the original payment method within 5 business days.",
        ("refund", "refunds", "damaged", "broken"),
    ),
    Article(
        "KB-03",
        "Changing a shipping address",
        "You can change the shipping address of an order until it ships. "
        "Orders that have already shipped cannot be redirected.",
        ("address", "change", "shipping"),
    ),
    Article(
        "KB-04",
        "Delivery times",
        "Standard delivery takes 3 to 7 days after an order ships. "
        "Delayed shipments usually arrive within 3 extra days.",
        ("delivery", "late", "delayed", "arrive"),
    ),
    Article(
        "KB-05",
        "Cancelling an order",
        "Orders can be cancelled while they are still processing.",
        ("cancel", "cancellation"),
    ),
    Article(
        "KB-06",
        "Tracking a shipment",
        "Each shipped order has a tracking ID. Use it to see the carrier, the current "
        "status and the estimated delivery date.",
        ("tracking", "track", "where"),
    ),
)


@dataclass
class ShopState:
    customers: dict[str, Customer]
    orders: dict[str, Order]
    shipments: dict[str, Shipment]
    articles: tuple[Article, ...] = ARTICLES
    refunds: list[Refund] = field(default_factory=list)

    def customer_by_email(self, email: str) -> Customer | None:
        wanted = email.strip().casefold()
        return next((c for c in self.customers.values() if c.email == wanted), None)

    def orders_of(self, customer_id: str) -> list[Order]:
        """A customer's orders, most recent first."""
        mine = [o for o in self.orders.values() if o.customer_id == customer_id]
        return sorted(mine, key=lambda o: o.created, reverse=True)

    def snapshot(self) -> dict[str, Any]:
        """Plain-data copy of everything tools can change (articles are static)."""
        return {
            "customers": {k: asdict(v) for k, v in self.customers.items()},
            "orders": {k: asdict(v) for k, v in self.orders.items()},
            "shipments": {k: asdict(v) for k, v in self.shipments.items()},
            "refunds": [asdict(r) for r in self.refunds],
        }


def random_address(rng: random.Random) -> str:
    city, state, zip_code = rng.choice(CITIES)
    return f"{rng.randint(10, 9999)} {rng.choice(STREETS)}, {city}, {state} {zip_code}"


def generate_shop(seed: int = 0, n_customers: int = 60) -> ShopState:
    rng = random.Random(seed)
    customers: dict[str, Customer] = {}
    orders: dict[str, Order] = {}
    shipments: dict[str, Shipment] = {}
    tracking_ids: set[str] = set()
    order_number = 1001

    for i in range(n_customers):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        customer_id = f"C{i + 1:03d}"
        email = f"{first}.{last}{i + 1}@example.com".lower()
        customer = Customer(customer_id, f"{first} {last}", email, random_address(rng))
        customers[customer_id] = customer

        # Distinct ages, so "most recent order" is never ambiguous.
        ages = sorted(rng.sample(range(1, MAX_AGE + 1), rng.randint(1, 6)), reverse=True)
        for age in ages:
            order_id = f"ORD-{order_number}"
            order_number += 1
            created = TODAY - timedelta(days=age)
            products = rng.sample(CATALOG, rng.randint(1, 3))
            items = tuple(
                LineItem(p.sku, p.name, rng.randint(1, 2), p.price_cents) for p in products
            )

            status = "processing"
            tracking_id = None
            if age > PROCESSING_MAX_AGE:
                status = "shipped" if age <= SHIPPED_MAX_AGE else "delivered"
                if status == "delivered" and rng.random() < CANCEL_RATE:
                    status = "cancelled"
            if status in ("shipped", "delivered"):
                tracking_id = f"TRK{rng.randrange(10**7, 10**8)}"
                while tracking_id in tracking_ids:
                    tracking_id = f"TRK{rng.randrange(10**7, 10**8)}"
                tracking_ids.add(tracking_id)
                in_flight = status == "shipped"
                shipments[tracking_id] = Shipment(
                    tracking_id=tracking_id,
                    order_id=order_id,
                    carrier=rng.choice(CARRIERS),
                    status=rng.choice(IN_FLIGHT_SHIPMENT_STATUSES) if in_flight else "delivered",
                    last_location=rng.choice(CITIES)[0],
                    estimated_delivery=(
                        (TODAY + timedelta(days=rng.randint(1, 5))).isoformat()
                        if in_flight
                        else None
                    ),
                    delivered_on=(
                        None
                        if in_flight
                        else (created + timedelta(days=rng.randint(3, 7))).isoformat()
                    ),
                )

            orders[order_id] = Order(
                order_id=order_id,
                customer_id=customer_id,
                created=created.isoformat(),
                status=status,
                items=items,
                total_cents=sum(item.total_cents for item in items),
                shipping_address=customer.address,
                tracking_id=tracking_id,
            )

    return ShopState(customers, orders, shipments)
