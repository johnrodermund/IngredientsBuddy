"""Allergen web checks: the table, the service (reuse, limits, budget, background run) and review."""

import pytest
from sqlalchemy.exc import IntegrityError

from ingredientsbuddy.models import AllergenCheck

CODE = "0743659188728"


def test_one_running_check_per_product_and_scope(session):
    session.add(AllergenCheck(barcode=CODE, scope=None, status="running", client_hash="a"))
    session.add(AllergenCheck(barcode=CODE, scope="corn", status="running", client_hash="a"))
    session.commit()
    session.add(AllergenCheck(barcode=CODE, scope=None, status="running", client_hash="b"))
    with pytest.raises(IntegrityError):
        session.commit()
    session.rollback()
    session.add(AllergenCheck(barcode=CODE, scope=None, status="done", client_hash="b"))
    session.commit()  # only running rows are unique
