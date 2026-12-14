"""Validated contract output; no contract-wide safety rating."""
from pydantic import BaseModel, Field, model_validator


class ClauseSegment(BaseModel):
    clause_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_span(self):
        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Clause span length must match text")
        return self


class DetectedTrapFlag(BaseModel):
    clause_index: int = Field(ge=0)
    label_id: int = Field(ge=0, le=7)
    trap_code: str
    trap_name: str
    severity: int = Field(ge=1, le=10)
    badge_color: str
    confidence: float = Field(ge=0, le=1)
    exact_quote: str = Field(min_length=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    quote_verified_in_source: bool = False
    plain_english_warning: str
    pushback_question: str


class ContractAuditResult(BaseModel):
    total_clauses_scanned: int = Field(ge=0)
    flagged_clause_count: int = Field(ge=0)
    total_trap_hits: int = Field(ge=0)
    verified_quote_rate_pct: float = Field(ge=0, le=100)
    candidate_flag_count: int = Field(ge=0)
    flags: list[DetectedTrapFlag]


def validate_clause_df(df):
    import pandas as pd
    try:
        import pandera.pandas as pa
    except ImportError:
        import pandera as pa
    # Reject missing text before casting; validate optional label columns together.
    df = df.copy()
    if df["text"].isna().any():
        raise ValueError("Missing clause text")
    df["text"] = df["text"].astype(str).str.strip()
    cols = {"text": pa.Column(str, pa.Check.str_length(min_value=5), nullable=False),
            "is_unfair": pa.Column(int, pa.Check.isin([0, 1]), nullable=False)}
    label_cols = [f"label_{i}" for i in range(8)]
    present = [c for c in label_cols if c in df]
    if present and len(present) != 8:
        raise ValueError("Expected all eight label columns")
    cols.update({c: pa.Column(int, pa.Check.isin([0, 1]), nullable=False) for c in present})
    checked = pa.DataFrameSchema(cols, coerce=True, strict=False).validate(df, lazy=True)
    if present and not (checked[present].any(axis=1).astype(int) == checked.is_unfair).all():
        raise ValueError("is_unfair must match the multi-hot labels")
    return checked
