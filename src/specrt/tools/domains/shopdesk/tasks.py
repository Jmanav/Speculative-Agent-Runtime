"""ShopDesk task generator and deterministic success checkers (no LLM judge).

phases.md step 1.4.

A Task is plain data:
- prompt: the user message;
- required_facts: groups of acceptable phrasings; the final answer must contain at
  least one phrasing from every group;
- expected_diff: the exact state change the task must cause ({} for read tasks, so
  a read task that mutates state fails);
- reference_calls: one valid tool-call plan that solves the task. Tests replay it to
  prove each task is solvable and the checker accepts the result. Later phases can
  use it as ground truth for predictors.

`generate_tasks(seed)` builds tasks from `generate_shop(seed)`. Episodes run each task
against a fresh `generate_shop(seed)` and check with `check_success`.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any

from specrt.tools.domains.shopdesk.data import (
    OPEN_STATUSES,
    Order,
    ShopState,
    generate_shop,
    random_address,
)

WORKLOAD = "shopdesk"
TASKS_PER_TEMPLATE = 10

SYSTEM_PROMPT = (
    "You are a customer support agent for ShopDesk, an online store. Use the tools to "
    "look up customers, orders, shipments and help-center articles, and to change "
    "shipping addresses or issue refunds. Never guess IDs, statuses, dates or amounts; "
    "look them up. Amounts are integer cents. Only change an address or issue a refund "
    "when the customer asks for it. When you have what you need, answer the customer "
    "and include the specific order IDs, statuses and dates."
)

_MONTHS = (
    "January", "February", "March", "April", "May", "June", "July", "August",
    "September", "October", "November", "December",
)  # fmt: skip

STATUS_PHRASES: Mapping[str, tuple[str, ...]] = {
    "processing": ("processing", "being processed", "not shipped yet", "not yet shipped"),
    "shipped": ("shipped",),
    "delivered": ("delivered",),
    "cancelled": ("cancelled", "canceled"),
    "in transit": ("in transit", "in-transit", "in_transit"),
    "out for delivery": ("out for delivery",),
    "delayed": ("delayed",),
}
RETURN_WINDOW_PHRASES = ("30 days", "30-day", "thirty days", "thirty-day")


@dataclass(frozen=True)
class ReferenceCall:
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class Task:
    task_id: str
    template: str
    prompt: str
    required_facts: tuple[tuple[str, ...], ...]
    expected_diff: dict[str, Any]
    reference_calls: tuple[ReferenceCall, ...]

    @property
    def is_write(self) -> bool:
        return bool(self.expected_diff)


@dataclass(frozen=True)
class CheckResult:
    success: bool
    reasons: tuple[str, ...]


# --- Fact matching -----------------------------------------------------------------


def date_phrases(iso: str) -> tuple[str, ...]:
    d = date.fromisoformat(iso)
    month = _MONTHS[d.month - 1]
    return (iso, f"{month} {d.day}", f"{month[:3]} {d.day}", f"{d.day} {month}")


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def mentions(answer: str, phrase: str) -> bool:
    """Whole-phrase, case-insensitive match. Not preceded by a letter or digit and not
    followed by a digit, so "ORD-1001" does not match "ORD-10012" and "Nov 1" does not
    match "Nov 14", while "Nov 1st" still matches."""
    pattern = rf"(?<![0-9a-z]){re.escape(_normalize_text(phrase))}(?![0-9])"
    return re.search(pattern, _normalize_text(answer)) is not None


# --- State diff --------------------------------------------------------------------


def diff_state(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    """Changed fields per entity, plus refunds appended. Empty dict means no change."""
    diff: dict[str, Any] = {}
    for section in ("customers", "orders", "shipments"):
        old, new = before[section], after[section]
        changed: dict[str, Any] = {}
        for key in sorted(old.keys() | new.keys()):
            a, b = old.get(key), new.get(key)
            if a == b:
                continue
            if a is None or b is None:
                changed[key] = b  # added (dict) or removed (None)
            else:
                changed[key] = {f: b[f] for f in b if b[f] != a.get(f)}
        if changed:
            diff[section] = changed
    old_refunds, new_refunds = list(before["refunds"]), list(after["refunds"])
    if new_refunds[: len(old_refunds)] != old_refunds:
        diff["refunds_rewritten"] = True
    if added := new_refunds[len(old_refunds) :]:
        diff["refunds_added"] = added
    return diff


def _normalize_value(value: Any) -> Any:
    if isinstance(value, str):
        return _normalize_text(value).rstrip(". ")
    if isinstance(value, Mapping):
        return {k: _normalize_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize_value(v) for v in value]
    return value


def check_success(task: Task, initial: ShopState, final: ShopState, answer: str) -> CheckResult:
    reasons = []
    actual = diff_state(initial.snapshot(), final.snapshot())
    if _normalize_value(actual) != _normalize_value(task.expected_diff):
        reasons.append(f"state diff {actual!r} != expected {task.expected_diff!r}")
    for group in task.required_facts:
        if not any(mentions(answer, phrase) for phrase in group):
            reasons.append(f"answer mentions none of {group!r}")
    return CheckResult(not reasons, tuple(reasons))


# --- Templates ---------------------------------------------------------------------
# Each template takes (state, rng) and returns the sorted list of eligible subjects
# plus a builder that turns one subject into (prompt, facts, diff, reference calls).

_Built = tuple[str, tuple[tuple[str, ...], ...], dict[str, Any], tuple[ReferenceCall, ...]]


def _call(name: str, **arguments: Any) -> ReferenceCall:
    return ReferenceCall(name, arguments)


def _email(state: ShopState, order: Order) -> str:
    return state.customers[order.customer_id].email


def _order_tracking(
    state: ShopState, rng: random.Random
) -> tuple[list[Any], Callable[..., _Built]]:
    eligible = [o for o in state.orders.values() if o.status == "shipped"]

    def build(order: Order) -> _Built:
        assert order.tracking_id is not None
        shipment = state.shipments[order.tracking_id]
        assert shipment.estimated_delivery is not None
        prompt = f"Hi, where is my order {order.order_id}, and when should it arrive?"
        facts = (STATUS_PHRASES[shipment.status], date_phrases(shipment.estimated_delivery))
        calls = (
            _call("get_order", order_id=order.order_id),
            _call("get_shipment", tracking_id=order.tracking_id),
        )
        return prompt, facts, {}, calls

    return eligible, build


def _open_orders(state: ShopState, rng: random.Random) -> tuple[list[Any], Callable[..., _Built]]:
    def open_of(customer_id: str) -> list[Order]:
        return [o for o in state.orders_of(customer_id) if o.status in OPEN_STATUSES]

    eligible = [
        c
        for c in state.customers.values()
        if 2 <= len(open_of(c.customer_id)) <= 5
        and any(o.status == "shipped" for o in open_of(c.customer_id))
    ]

    def build(customer: Any) -> _Built:
        orders = open_of(customer.customer_id)
        prompt = f"Hi, this is {customer.email}. What's the status of all my open orders?"
        facts: list[tuple[str, ...]] = []
        calls = [
            _call("get_customer", email=customer.email),
            _call("list_orders", customer_id=customer.customer_id),
        ]
        for order in orders:
            facts.append((order.order_id,))
            if order.tracking_id is None:
                facts.append(STATUS_PHRASES["processing"])
            else:
                facts.append(STATUS_PHRASES[state.shipments[order.tracking_id].status])
                calls.append(_call("get_shipment", tracking_id=order.tracking_id))
        return prompt, tuple(facts), {}, tuple(calls)

    return eligible, build


def _latest_order(state: ShopState, rng: random.Random) -> tuple[list[Any], Callable[..., _Built]]:
    eligible = [
        c for c in state.customers.values() if state.orders_of(c.customer_id)[0].status == "shipped"
    ]

    def build(customer: Any) -> _Built:
        order = state.orders_of(customer.customer_id)[0]
        assert order.tracking_id is not None
        shipment = state.shipments[order.tracking_id]
        assert shipment.estimated_delivery is not None
        prompt = f"Hi, I'm {customer.email}. Where is my most recent order?"
        facts = (
            (order.order_id,),
            STATUS_PHRASES[shipment.status],
            date_phrases(shipment.estimated_delivery),
        )
        calls = (
            _call("get_customer", email=customer.email),
            _call("list_orders", customer_id=customer.customer_id),
            _call("get_shipment", tracking_id=order.tracking_id),
        )
        return prompt, facts, {}, calls

    return eligible, build


def _return_policy(state: ShopState, rng: random.Random) -> tuple[list[Any], Callable[..., _Built]]:
    eligible = [o for o in state.orders.values() if o.status == "delivered"]

    def build(order: Order) -> _Built:
        assert order.tracking_id is not None
        shipment = state.shipments[order.tracking_id]
        assert shipment.delivered_on is not None
        prompt = (
            f"Hi, I'm {_email(state, order)}. What's your return window, and on what date "
            f"was my order {order.order_id} delivered?"
        )
        facts = (RETURN_WINDOW_PHRASES, date_phrases(shipment.delivered_on))
        calls = (
            _call("search_kb", query="return policy"),
            _call("get_order", order_id=order.order_id),
            _call("get_shipment", tracking_id=order.tracking_id),
        )
        return prompt, facts, {}, calls

    return eligible, build


def _change_address(
    state: ShopState, rng: random.Random
) -> tuple[list[Any], Callable[..., _Built]]:
    eligible = [o for o in state.orders.values() if o.status == "processing"]

    def build(order: Order) -> _Built:
        address = random_address(rng)
        while address == order.shipping_address:
            address = random_address(rng)
        prompt = (
            f"Hi, I'm {_email(state, order)}. Please change the shipping address on order "
            f"{order.order_id} to {address}."
        )
        diff = {"orders": {order.order_id: {"shipping_address": address}}}
        calls = (
            _call("get_order", order_id=order.order_id),
            _call("update_address", order_id=order.order_id, address=address),
        )
        return prompt, (), diff, calls

    return eligible, build


def _damaged_refund(
    state: ShopState, rng: random.Random
) -> tuple[list[Any], Callable[..., _Built]]:
    # Several items, so the model must pick the right price; the damaged one has
    # quantity 1, so "refund it" has exactly one correct amount.
    eligible = [
        o
        for o in state.orders.values()
        if o.status == "delivered"
        and o.refunded_cents == 0
        and len(o.items) >= 2
        and any(item.quantity == 1 for item in o.items)
    ]

    def build(order: Order) -> _Built:
        item = rng.choice([i for i in order.items if i.quantity == 1])
        prompt = (
            f"Hi, I'm {_email(state, order)}. My order {order.order_id} arrived and the "
            f"{item.name} was damaged. Please refund it."
        )
        amount = item.unit_price_cents
        diff = {
            "orders": {order.order_id: {"refunded_cents": amount}},
            "refunds_added": [{"order_id": order.order_id, "amount_cents": amount}],
        }
        calls = (
            _call("get_order", order_id=order.order_id),
            _call("issue_refund", order_id=order.order_id, amount_cents=amount),
        )
        return prompt, (), diff, calls

    return eligible, build


TEMPLATES: Mapping[
    str, Callable[[ShopState, random.Random], tuple[list[Any], Callable[..., _Built]]]
] = {
    "order_tracking": _order_tracking,
    "open_orders": _open_orders,
    "latest_order": _latest_order,
    "return_policy": _return_policy,
    "change_address": _change_address,
    "damaged_refund": _damaged_refund,
}


def generate_tasks(seed: int = 0, per_template: int = TASKS_PER_TEMPLATE) -> list[Task]:
    state = generate_shop(seed)
    rng = random.Random(f"shopdesk-tasks:{seed}")  # str seeds are stable across processes
    tasks = []
    for template, make in TEMPLATES.items():
        eligible, build = make(state, rng)
        if len(eligible) < per_template:
            raise ValueError(
                f"seed {seed}: template {template} has {len(eligible)} eligible subjects, "
                f"needs {per_template}"
            )
        for n, subject in enumerate(rng.sample(eligible, per_template)):
            prompt, facts, diff, calls = build(subject)
            tasks.append(
                Task(f"{WORKLOAD}-{template}-{n:02d}", template, prompt, facts, diff, calls)
            )
    return tasks
