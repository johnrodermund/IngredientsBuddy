from datetime import UTC, datetime
from decimal import Decimal

import pytest
from sqlalchemy import select

from ingredientsbuddy.budget import Budget, cost_of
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


def test_cost_of_applies_price_factor(session):
    from ingredientsbuddy.budget import cost_of

    full = cost_of(Usage(SONNET, 1_000_000, 0), get_settings())
    assert cost_of(Usage(SONNET, 1_000_000, 0, price_factor=0.5), get_settings()) == pytest.approx(full / 2)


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


def test_cache_creation_tokens_priced_at_125_percent():
    u = Usage(SONNET, 0, 0, cache_creation_tokens=1_000_000)
    assert cost_of(u, get_settings()) == pytest.approx(2.5)


def test_spend_survives_caller_rollback(session):
    b = Budget(session, get_settings())
    session.execute(select(1))  # caller has an open transaction
    b.record(Usage(HAIKU, 1_000_000, 0))
    session.rollback()
    assert session.scalar(select(AiSpend.usd)) == Decimal("0.1")


def test_in_transaction_budget_records_on_the_callers_connection(session):
    b = Budget(session, get_settings(), own_session=False)
    session.execute(select(1))
    b.record(Usage(HAIKU, 1_000_000, 0))
    session.rollback()  # spend commits (or rolls back) with the caller's work
    assert session.scalar(select(AiSpend.usd)) is None
    b.record(Usage(HAIKU, 1_000_000, 0))
    session.commit()
    assert session.scalar(select(AiSpend.usd)) == Decimal("0.1")
