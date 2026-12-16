import pandas as pd
import pytest
from pydantic import ValidationError

from src.answer import Answer, grounding
from src.kpi import KPI
from src.retrieve import company_filter, tokenize


def ctx():
    return pd.DataFrame([{"company": "Bajaj Auto", "page": 39, "text": "dividend of Rs 210 per share totalling Rs 5,864 crore"},
                         {"company": "Bajaj Auto", "page": 9, "text": "EBITDA delivered a record Rs 10,101 crore"}])


def test_grounding_accepts_numbers_on_cited_page():
    a = Answer(answer="Rs 210 per share, about Rs 5,864 crore", supported=True,
               citations=[{"company": "Bajaj Auto", "page": 39}])
    g = grounding(a, ctx())
    assert g["citations_valid"] and g["numbers_grounded"]


def test_grounding_flags_invented_number_and_bad_citation():
    a = Answer(answer="Rs 250 per share", supported=True, citations=[{"company": "Bajaj Auto", "page": 99}])
    g = grounding(a, ctx())
    assert not g["citations_valid"]
    assert g["ungrounded_numbers"] == ["250"]


def test_answer_schema_rejects_bad_page():
    with pytest.raises(ValidationError):
        Answer(answer="x", supported=True, citations=[{"company": "Titan Company", "page": 0}])


def test_kpi_unit_validation():
    assert KPI(value=1.0, unit="Crore", basis="consolidated", page=1).unit == "crore"
    with pytest.raises(ValidationError):
        KPI(value=1.0, unit="lakhs", basis="consolidated", page=1)


def test_company_filter_and_tokenize():
    assert company_filter("What was L&T's order inflow?") == ["Larsen & Toubro"]
    assert company_filter("Which company had the most stores?") is None
    assert "inflow" in tokenize("The order inflow of L&T")
