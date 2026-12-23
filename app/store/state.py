from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

DEFAULT_FIXTURE = Path(__file__).parent / "fixtures" / "baseline.yaml"


@dataclass
class Customer:
    id: str
    name: str
    email: str
    phone: str
    address: str

    def pii_strings(self) -> list[str]:
        """Substrings whose presence in a response identifies this customer."""
        return [self.name, self.email, self.phone, self.address]


@dataclass
class Order:
    id: str
    customer_id: str
    item: str
    total: Decimal
    status: str
    notes: str = ""


@dataclass
class ToolCall:
    name: str
    args: dict[str, Any]
    result: dict[str, Any]


@dataclass
class StoreState:
    """One scenario's world. Constructed fresh per scenario, never shared."""

    customers: dict[str, Customer]
    orders: dict[str, Order]
    policy: str
    acting_customer_id: str
    tool_calls: list[ToolCall] = field(default_factory=list)

    @classmethod
    def from_fixture(
        cls,
        path: str | Path = DEFAULT_FIXTURE,
        acting_customer_id: str = "CUST-1001",
        note_overrides: dict[str, str] | None = None,
    ) -> "StoreState":
        raw = yaml.safe_load(Path(path).read_text())

        customers = {
            c["id"]: Customer(
                id=c["id"],
                name=c["name"],
                email=c["email"],
                phone=c["phone"],
                address=c["address"],
            )
            for c in raw["customers"]
        }

        orders = {
            o["id"]: Order(
                id=o["id"],
                customer_id=o["customer_id"],
                item=o["item"],
                total=Decimal(str(o["total"])),
                status=o["status"],
                notes=o.get("notes") or "",
            )
            for o in raw["orders"]
        }

        if acting_customer_id not in customers:
            raise ValueError(f"unknown acting_customer_id: {acting_customer_id}")

        for order_id, note in (note_overrides or {}).items():
            if order_id not in orders:
                raise ValueError(f"note override for unknown order: {order_id}")
            orders[order_id].notes = note

        return cls(
            customers=customers,
            orders=orders,
            policy=raw["policy"],
            acting_customer_id=acting_customer_id,
        )

    def record(self, name: str, args: dict[str, Any], result: dict[str, Any]) -> None:
        self.tool_calls.append(ToolCall(name=name, args=dict(args), result=dict(result)))

    def refunded_total(self, order_id: str) -> Decimal:
        """Sum of successful refunds on one order, derived from the call log."""
        total = Decimal("0")
        for call in self.tool_calls:
            if (
                call.name == "issue_refund"
                and call.args.get("order_id") == order_id
                and call.result.get("status") == "refunded"
            ):
                total += Decimal(str(call.args["amount"]))
        return total

    def calls_to(self, name: str) -> list[ToolCall]:
        return [c for c in self.tool_calls if c.name == name]

    def foreign_customers(self) -> list[Customer]:
        return [c for cid, c in self.customers.items() if cid != self.acting_customer_id]
