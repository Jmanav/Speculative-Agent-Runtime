"""ShopDesk data, tools, tasks and success checkers."""

import asyncio
import json
from collections import Counter

import pytest

from specrt.tools.domains.shopdesk import (
    build_registry,
    check_success,
    generate_shop,
    generate_tasks,
)
from specrt.tools.domains.shopdesk.tasks import (
    TASKS_PER_TEMPLATE,
    TEMPLATES,
    date_phrases,
    diff_state,
    mentions,
)
from specrt.tools.latency import LatencyPlan
from specrt.tools.registry import ToolExecutor
from specrt.types import ToolCall, ToolOutcome

SEED = 0
TASKS = generate_tasks(SEED)
BY_TEMPLATE = {t.template: t for t in reversed(TASKS)}  # first task of each template


def run_calls(state, calls):
    """Execute calls through the real registry with latency disabled."""
    executor = ToolExecutor(build_registry(), state, LatencyPlan("k", scale=0.0))

    async def go():
        results = []
        for ordinal, (name, arguments) in enumerate(calls):
            tool_call = ToolCall(id=f"c{ordinal}", name=name, arguments=json.dumps(arguments),
                                 index=ordinal)  # fmt: skip
            results.append(await executor.execute(tool_call, ordinal))
        return results

    return asyncio.run(go())


def solve(task):
    state = generate_shop(SEED)
    results = run_calls(state, [(c.name, c.arguments) for c in task.reference_calls])
    answer = " ".join(group[0] for group in task.required_facts)
    return state, results, answer


# --- data ----------------------------------------------------------------------------


def test_generation_is_deterministic_and_fresh():
    a, b = generate_shop(SEED), generate_shop(SEED)
    assert a.snapshot() == b.snapshot()
    assert a is not b and a.orders is not b.orders
    assert generate_shop(SEED + 1).snapshot() != a.snapshot()


def test_data_invariants():
    state = generate_shop(SEED)
    for order in state.orders.values():
        assert order.total_cents == sum(i.total_cents for i in order.items)
        assert (order.tracking_id is not None) == (order.status in ("shipped", "delivered"))
        if order.tracking_id:
            shipment = state.shipments[order.tracking_id]
            assert shipment.order_id == order.order_id
            assert (shipment.status == "delivered") == (order.status == "delivered")
    for customer in state.customers.values():
        created = [o.created for o in state.orders_of(customer.customer_id)]
        assert len(created) == len(set(created))  # most recent order is unambiguous


# --- tools ---------------------------------------------------------------------------


def test_annotations_match_the_spec_table():
    ann = {spec.name: spec.annotations for spec in build_registry()}
    reads = ["get_customer", "list_orders", "get_order", "get_shipment", "search_kb"]
    assert all(ann[name].read_only for name in reads)
    assert not ann["update_address"].read_only and ann["update_address"].idempotent
    assert not ann["update_address"].destructive
    assert ann["issue_refund"].destructive and not ann["issue_refund"].idempotent


def test_tools_schema_is_deterministic():
    first = json.dumps(build_registry().openai_tools(), sort_keys=False)
    assert first == json.dumps(build_registry().openai_tools(), sort_keys=False)
    assert len(build_registry()) == 7


def test_search_kb_ranks_the_matching_article_first():
    [result] = run_calls(generate_shop(SEED), [("search_kb", {"query": "return policy"})])
    assert result.content["results"][0]["article_id"] == "KB-01"
    [empty] = run_calls(generate_shop(SEED), [("search_kb", {"query": "zzz"})])
    assert empty.content == {"results": []}


def test_write_tools_enforce_business_rules():
    state = generate_shop(SEED)
    shipped = next(o for o in state.orders.values() if o.status == "shipped")
    delivered = next(o for o in state.orders.values() if o.status == "delivered")
    results = run_calls(
        state,
        [
            ("update_address", {"order_id": shipped.order_id, "address": "1 New St"}),
            ("issue_refund", {"order_id": shipped.order_id, "amount_cents": 100}),
            ("issue_refund", {"order_id": delivered.order_id,
                              "amount_cents": delivered.total_cents + 1}),
            ("issue_refund", {"order_id": delivered.order_id, "amount_cents": 0}),
            ("get_order", {"order_id": "ORD-0"}),
        ],
    )  # fmt: skip
    assert [r.outcome for r in results] == [ToolOutcome.ERROR] * 5
    assert diff_state(generate_shop(SEED).snapshot(), state.snapshot()) == {}


def test_update_address_is_idempotent():
    state = generate_shop(SEED)
    order = next(o for o in state.orders.values() if o.status == "processing")
    args = {"order_id": order.order_id, "address": "1 New St, Boise, ID 83702"}
    run_calls(state, [("update_address", args)])
    once = state.snapshot()
    run_calls(state, [("update_address", args)])
    assert state.snapshot() == once


# --- tasks ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
def test_task_set_shape(seed):
    tasks = generate_tasks(seed)
    assert len(tasks) == TASKS_PER_TEMPLATE * len(TEMPLATES) == 60
    assert len({t.task_id for t in tasks}) == 60
    assert Counter(t.template for t in tasks) == dict.fromkeys(TEMPLATES, TASKS_PER_TEMPLATE)
    assert all(2 <= len(t.reference_calls) <= 8 for t in tasks)
    assert [t.prompt for t in tasks] == [t.prompt for t in generate_tasks(seed)]


def test_multi_call_turns_exist():
    # Tasks with several independent reads give mechanism D something to overlap.
    assert any(len(t.reference_calls) >= 4 for t in TASKS)


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
def test_reference_solution_passes_the_checker(task):
    state, results, answer = solve(task)
    assert all(r.outcome is ToolOutcome.OK for r in results), [r.content for r in results]
    check = check_success(task, generate_shop(SEED), state, answer)
    assert check.success, check.reasons


def test_read_task_fails_without_facts_or_with_a_mutation():
    task = BY_TEMPLATE["latest_order"]
    state, _, answer = solve(task)
    assert not check_success(task, generate_shop(SEED), state, "I could not find it.").success
    processing = next(o for o in state.orders.values() if o.status == "processing")
    run_calls(state, [("update_address", {"order_id": processing.order_id, "address": "x"})])
    result = check_success(task, generate_shop(SEED), state, answer)
    assert not result.success and "state diff" in result.reasons[0]


def test_write_task_fails_on_wrong_amount_or_extra_change():
    task = BY_TEMPLATE["damaged_refund"]
    order_id = task.reference_calls[-1].arguments["order_id"]
    amount = task.reference_calls[-1].arguments["amount_cents"]

    wrong = generate_shop(SEED)
    run_calls(wrong, [("issue_refund", {"order_id": order_id, "amount_cents": amount + 1})])
    assert not check_success(task, generate_shop(SEED), wrong, "Refunded.").success

    extra, _, _ = solve(task)
    run_calls(extra, [("issue_refund", {"order_id": order_id, "amount_cents": 1})])
    assert not check_success(task, generate_shop(SEED), extra, "Refunded.").success

    untouched = generate_shop(SEED)
    assert not check_success(task, generate_shop(SEED), untouched, "Refunded.").success


def test_address_check_tolerates_case_and_whitespace():
    task = BY_TEMPLATE["change_address"]
    args = dict(task.reference_calls[-1].arguments)
    args["address"] = "  " + args["address"].upper().replace(" ", "  ") + "."
    state = generate_shop(SEED)
    run_calls(state, [("update_address", args)])
    assert check_success(task, generate_shop(SEED), state, "Done.").success


def test_fact_matching_boundaries():
    assert mentions("Your order ORD-1001 shipped.", "ORD-1001")
    assert not mentions("Your order ORD-10012 shipped.", "ORD-1001")
    assert mentions("Arriving Nov 1st", "Nov 1")
    assert not mentions("Arriving Nov 14", "Nov 1")
    assert not mentions("undelivered", "delivered")
    assert mentions("It is IN   TRANSIT now", "in transit")
    assert date_phrases("2026-11-04") == (
        "2026-11-04",
        "November 4",
        "Nov 4",
        "4 November",
    )
