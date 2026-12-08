"""ShopDesk tool implementations against one episode's in-memory ShopState.

phases.md step 1.4.

Each tool is `async def tool(state, args) -> dict` and never awaits, so its state
change is atomic. Injected latency is added by ToolExecutor, not here.

Default latency profiles are illustrative inputs (a slow carrier API, fast lookups,
slower writes), not measurements. Sweeps replace them through LatencyPlan.overrides.
"""

from __future__ import annotations

import re
from dataclasses import asdict
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from specrt.tools.domains.shopdesk.data import Order, Refund, ShopState
from specrt.tools.latency import LogNormalLatency
from specrt.tools.registry import ToolAnnotations, ToolError, ToolRegistry, ToolSpec

READ_ONLY = ToolAnnotations(read_only=True, destructive=False, idempotent=True, open_world=False)
WRITE_IDEMPOTENT = ToolAnnotations(
    read_only=False, destructive=False, idempotent=True, open_world=False
)
WRITE_DESTRUCTIVE = ToolAnnotations(
    read_only=False, destructive=True, idempotent=False, open_world=False
)


class _Args(BaseModel):
    # Reject hallucinated parameters instead of silently ignoring them.
    model_config = ConfigDict(extra="forbid")


class GetCustomerArgs(_Args):
    email: str = Field(description="The customer's email address.")


class ListOrdersArgs(_Args):
    customer_id: str = Field(description='Customer ID, for example "C001".')


class GetOrderArgs(_Args):
    order_id: str = Field(description='Order ID, for example "ORD-1001".')


class GetShipmentArgs(_Args):
    tracking_id: str = Field(description="Tracking ID from the order.")


class SearchKbArgs(_Args):
    query: str = Field(description="Keywords to search help-center articles for.")


class UpdateAddressArgs(_Args):
    order_id: str = Field(description='Order ID, for example "ORD-1001".')
    address: str = Field(min_length=1, description="The full new shipping address, on one line.")


class IssueRefundArgs(_Args):
    order_id: str = Field(description='Order ID, for example "ORD-1001".')
    amount_cents: int = Field(gt=0, description="Refund amount in integer cents.")


def _order(state: ShopState, order_id: str) -> Order:
    order = state.orders.get(order_id.strip().upper())
    if order is None:
        raise ToolError(f"No order with ID {order_id}")
    return order


async def get_customer(state: ShopState, args: GetCustomerArgs) -> dict[str, Any]:
    customer = state.customer_by_email(args.email)
    if customer is None:
        raise ToolError(f"No customer with email {args.email}")
    return asdict(customer)


async def list_orders(state: ShopState, args: ListOrdersArgs) -> dict[str, Any]:
    customer_id = args.customer_id.strip().upper()
    if customer_id not in state.customers:
        raise ToolError(f"No customer with ID {args.customer_id}")
    return {
        "customer_id": customer_id,
        "orders": [
            {
                "order_id": o.order_id,
                "created": o.created,
                "status": o.status,
                "total_cents": o.total_cents,
                "tracking_id": o.tracking_id,
            }
            for o in state.orders_of(customer_id)
        ],
    }


async def get_order(state: ShopState, args: GetOrderArgs) -> dict[str, Any]:
    order = asdict(_order(state, args.order_id))
    order["items"] = list(order["items"])
    return order


async def get_shipment(state: ShopState, args: GetShipmentArgs) -> dict[str, Any]:
    shipment = state.shipments.get(args.tracking_id.strip().upper())
    if shipment is None:
        raise ToolError(f"No shipment with tracking ID {args.tracking_id}")
    return asdict(shipment)


_STOPWORDS = frozenset(
    {"a", "an", "and", "are", "can", "do", "does", "for", "how", "i", "in", "is", "it",
     "my", "of", "on", "or", "the", "to", "what", "when", "your"}
)  # fmt: skip


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS}


async def search_kb(state: ShopState, args: SearchKbArgs) -> dict[str, Any]:
    """Keyword search: 2 points per query word in the title or keywords, 1 in the body.

    Phase 3 replaces this with pgvector retrieval.
    """
    query = _tokens(args.query)
    scored = []
    for article in state.articles:
        strong = _tokens(article.title) | set(article.keywords)
        body = _tokens(article.body)
        score = sum(2 if word in strong else 1 if word in body else 0 for word in query)
        if score > 0:
            scored.append((-score, article.article_id, article))
    return {
        "results": [
            {"article_id": a.article_id, "title": a.title, "body": a.body}
            for _, _, a in sorted(scored)[:3]
        ]
    }


async def update_address(state: ShopState, args: UpdateAddressArgs) -> dict[str, Any]:
    order = _order(state, args.order_id)
    if order.status != "processing":
        raise ToolError(
            f"Order {order.order_id} is {order.status}; the address can only be changed "
            "before the order ships"
        )
    order.shipping_address = " ".join(args.address.split())
    return {"order_id": order.order_id, "shipping_address": order.shipping_address}


async def issue_refund(state: ShopState, args: IssueRefundArgs) -> dict[str, Any]:
    order = _order(state, args.order_id)
    if order.status != "delivered":
        raise ToolError(f"Order {order.order_id} is {order.status}; only delivered orders refund")
    remaining = order.total_cents - order.refunded_cents
    if args.amount_cents > remaining:
        raise ToolError(
            f"Refund of {args.amount_cents} cents exceeds the {remaining} cents still refundable"
        )
    order.refunded_cents += args.amount_cents
    state.refunds.append(Refund(order.order_id, args.amount_cents))
    return {
        "refund_id": f"RF-{len(state.refunds):04d}",
        "order_id": order.order_id,
        "amount_cents": args.amount_cents,
        "total_refunded_cents": order.refunded_cents,
    }


def build_registry() -> ToolRegistry:
    def spec(
        fn: Any, args: type[BaseModel], description: str, ann: ToolAnnotations, p50: int, p95: int
    ) -> ToolSpec:
        return ToolSpec(fn.__name__, description, args, fn, ann, LogNormalLatency(p50, p95))

    return ToolRegistry(
        [
            spec(get_customer, GetCustomerArgs,
                 "Look up a customer by email address.", READ_ONLY, 80, 250),
            spec(list_orders, ListOrdersArgs,
                 "List a customer's orders, most recent first, with status and tracking ID.",
                 READ_ONLY, 120, 400),
            spec(get_order, GetOrderArgs,
                 "Get one order's items, prices, status, shipping address and tracking ID.",
                 READ_ONLY, 100, 350),
            spec(get_shipment, GetShipmentArgs,
                 "Get a shipment's carrier, status, location and delivery date.",
                 READ_ONLY, 350, 1800),
            spec(search_kb, SearchKbArgs,
                 "Search help-center articles about store policies.", READ_ONLY, 200, 900),
            # OPEN QUESTION (revisit at the speculation phase): labelled destructive=False,
            # but the old address is overwritten and neither saved nor returned, so the
            # runtime cannot roll it back. Either relabel destructive=True, or make the
            # tool reversible (return/record the previous address) to justify False.
            spec(update_address, UpdateAddressArgs,
                 "Change the shipping address of an order that has not shipped yet.",
                 WRITE_IDEMPOTENT, 250, 900),
            spec(issue_refund, IssueRefundArgs,
                 "Refund an amount in cents on a delivered order.", WRITE_DESTRUCTIVE, 500, 2500),
        ]
    )  # fmt: skip
