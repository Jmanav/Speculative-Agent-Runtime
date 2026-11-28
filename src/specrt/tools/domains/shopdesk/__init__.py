"""ShopDesk: synthetic customer-support domain."""

from specrt.tools.domains.shopdesk.data import ShopState, generate_shop
from specrt.tools.domains.shopdesk.tasks import (
    SYSTEM_PROMPT,
    WORKLOAD,
    CheckResult,
    Task,
    check_success,
    generate_tasks,
)
from specrt.tools.domains.shopdesk.tools import build_registry

__all__ = [
    "SYSTEM_PROMPT",
    "WORKLOAD",
    "CheckResult",
    "ShopState",
    "Task",
    "build_registry",
    "check_success",
    "generate_shop",
    "generate_tasks",
]
