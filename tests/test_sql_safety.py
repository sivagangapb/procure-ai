"""Tests: the assistant's safety check blocks dangerous SQL, even if the LLM produced it."""
import pytest

from api.main import check_sql, clean_sql


@pytest.mark.parametrize("sql", [
    "DROP TABLE ANALYTICS.V_ORDERS",
    "DELETE FROM ANALYTICS.V_ORDERS",
    "SELECT 1; DELETE FROM ANALYTICS.V_ORDERS",
    "UPDATE ANALYTICS.V_ORDERS SET QUANTITY = 0",
    "SELECT * FROM RAW.SUPPLIERS",
    "SELECT * FROM CLEAN.PURCHASE_ORDERS",
])
def test_dangerous_sql_is_blocked(sql):
    with pytest.raises(ValueError):
        check_sql(sql)


@pytest.mark.parametrize("sql", [
    "SELECT * FROM ANALYTICS.V_ORDERS",
    "WITH a AS (SELECT 1 AS X) SELECT * FROM a",
    "```sql\nSELECT * FROM ANALYTICS.V_SUPPLIER_PERFORMANCE;\n```",
])
def test_safe_sql_is_allowed(sql):
    check_sql(clean_sql(sql))   # must not raise an error