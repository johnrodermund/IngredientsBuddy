from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import select

from ingredientsbuddy.budget import Budget
from ingredientsbuddy.config import get_settings
from ingredientsbuddy.llm import Usage
from ingredientsbuddy.models import AiSpend

SONNET = "claude-sonnet-5-5"
HAIKU = "claude-haiku-5-5"


def test_budget_blocks_after_ceiling(session):
    b = Budget(session, get_settings())  # ceiling 2.0, sonnet input $2.00/Mtok
    assert b.can_spend()
    cost = b.record(Usage(SONNET, 1_000_000, 0))
    assert cost == pytest.approx(2.0)
    assert not b.can_spend()


def test_record_prices_input_output_and_cache_reads(session):
    b = Budget(session, get_settings())
    cost = b.record(Usage(SONNET, 100_000, 10_000, cache_read_tokens=1_000_000))
    # 0.2 (input) + 0.1 (output) + 0.2 (cache reads at 10% of input price)
    assert cost == pytest.approx(0.5)


def test_record_accumulates_into_one_row_for_today(session):
    b = Budget(session, get_settings())
    b.record(Usage(HAIKU, 1_000_000, 0))
    b.record(Usage(HAIKU, 0, 1_000_000))
    rows = session.scalars(select(AiSpend)).all()
    assert len(rows) == 1
    assert rows[0].day == datetime.now(UTC).date()
    assert rows[0].usd == Decimal("0.6")


def test_unknown_model_fails_loudly(session):
    b = Budget(session, get_settings())
    with pytest.raises(KeyError):
        b.record(Usage("claude-mystery", 10, 10))
