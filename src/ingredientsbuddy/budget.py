"""Daily AI spend ceiling backed by the ai_spend table."""

from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from ingredientsbuddy.config import Settings
from ingredientsbuddy.llm import Usage
from ingredientsbuddy.models import AiSpend

CACHE_READ_FACTOR = 0.1  # cache reads bill at 10% of the input price


def _today():
    return datetime.now(UTC).date()


class Budget:
    def __init__(self, session: Session, settings: Settings) -> None:
        self.session = session
        self.settings = settings

    def can_spend(self) -> bool:
        spent = self.session.scalar(select(AiSpend.usd).where(AiSpend.day == _today()))
        return (spent or Decimal(0)) < Decimal(str(self.settings.daily_ai_budget_usd))

    def record(self, usage: Usage) -> float:
        """Add this call's cost to today's row and return it. Unknown model ids raise KeyError."""
        price_in, price_out = self.settings.prices_per_mtok[usage.model_id]
        cost = (
            usage.input_tokens * price_in / 1e6
            + usage.output_tokens * price_out / 1e6
            + usage.cache_read_tokens * price_in * CACHE_READ_FACTOR / 1e6
        )
        stmt = insert(AiSpend).values(day=_today(), usd=Decimal(str(cost)))
        self.session.execute(
            stmt.on_conflict_do_update(index_elements=["day"], set_={"usd": AiSpend.usd + stmt.excluded.usd})
        )
        self.session.flush()
        return cost
