import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from clause_trap.schemas import validate_clause_df


def test_pandera_schema_rejects_invalid_is_unfair_flag() -> None:
    good = pd.DataFrame([{"text": "Valid legal clause text here.", "is_unfair": 1}])
    validated = validate_clause_df(good)
    assert len(validated) == 1

    bad = pd.DataFrame([{"text": "Invalid label value.", "is_unfair": 5}])
    with pytest.raises(SchemaErrors):
        validate_clause_df(bad)
