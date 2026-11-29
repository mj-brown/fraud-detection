import pandas as pd
import pytest

from analyze_fraud import load_inputs, main, score_transactions, summarize_results


# --- summarize_results: metric math on a small hand-checked example ---------

def make_scored():
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "risk_label": ["high", "high", "medium", "low", "low"],
            "amount_usd": [100.0, 300.0, 50.0, 10.0, 30.0],
        }
    )


def summary_by_label(scored, chargebacks):
    return summarize_results(scored, chargebacks).set_index("risk_label")


def test_summary_metrics_match_hand_calculation():
    chargebacks = pd.DataFrame({"transaction_id": [1, 4]})
    summary = summary_by_label(make_scored(), chargebacks)

    expected = {
        #          transactions, total, average, chargebacks, rate
        "high": (2, 400.0, 200.0, 1, 0.5),
        "medium": (1, 50.0, 50.0, 0, 0.0),
        "low": (2, 40.0, 20.0, 1, 0.5),
    }
    for label, (count, total, avg, cbs, rate) in expected.items():
        row = summary.loc[label]
        assert row["transactions"] == count, label
        assert row["total_amount_usd"] == pytest.approx(total), label
        assert row["avg_amount_usd"] == pytest.approx(avg), label
        assert row["chargebacks"] == cbs, label
        assert row["chargeback_rate"] == pytest.approx(rate), label


def test_summary_totals_reconcile_to_input():
    scored = make_scored()
    chargebacks = pd.DataFrame({"transaction_id": [1, 2, 4]})
    summary = summarize_results(scored, chargebacks)

    assert summary["transactions"].sum() == len(scored)
    assert summary["total_amount_usd"].sum() == pytest.approx(scored["amount_usd"].sum())
    assert summary["chargebacks"].sum() == 3


def test_duplicate_chargeback_rows_are_counted_once():
    """A transaction with two chargeback rows is still one fraud transaction."""
    chargebacks = pd.DataFrame({"transaction_id": [1, 1, 1]})
    summary = summary_by_label(make_scored(), chargebacks)

    assert summary.loc["high", "chargebacks"] == 1
    assert summary.loc["high", "chargeback_rate"] == pytest.approx(0.5)
    assert summary["chargebacks"].sum() == 1


def test_chargebacks_for_unknown_transactions_are_ignored():
    chargebacks = pd.DataFrame({"transaction_id": [999]})
    summary = summarize_results(make_scored(), chargebacks)
    assert summary["chargebacks"].sum() == 0


def test_no_chargebacks_gives_zero_rates():
    chargebacks = pd.DataFrame({"transaction_id": pd.Series([], dtype=int)})
    summary = summarize_results(make_scored(), chargebacks)
    assert (summary["chargebacks"] == 0).all()
    assert (summary["chargeback_rate"] == 0).all()


def test_chargeback_rate_is_between_0_and_1():
    chargebacks = pd.DataFrame({"transaction_id": [1, 1, 2, 3, 4, 5]})
    summary = summarize_results(make_scored(), chargebacks)
    assert summary["chargeback_rate"].between(0, 1).all()


# --- the real data files ----------------------------------------------------

@pytest.fixture(scope="module")
def real_data():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    return accounts, transactions, chargebacks, scored


def test_data_every_transaction_has_an_account(real_data):
    accounts, transactions, _, _ = real_data
    assert accounts["account_id"].is_unique
    missing = set(transactions["account_id"]) - set(accounts["account_id"])
    assert not missing, f"transactions reference unknown accounts: {missing}"


def test_data_chargeback_flag_matches_chargeback_file(real_data):
    _, transactions, chargebacks, _ = real_data
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_real_scores_are_valid(real_data):
    *_, scored = real_data
    assert len(scored) == 20
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_real_summary_reconciles_to_raw_data(real_data):
    _, transactions, chargebacks, scored = real_data
    summary = summarize_results(scored, chargebacks)
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()


# Business guardrails: these fail if a scoring change starts hiding fraud
# or flagging good customers as high risk on the current data.

def test_no_known_fraud_is_labeled_low(real_data):
    *_, chargebacks, scored = real_data
    fraud = scored[scored["transaction_id"].isin(chargebacks["transaction_id"])]
    missed = fraud.loc[fraud["risk_label"] == "low", "transaction_id"].tolist()
    assert not missed, f"known fraud labeled low risk: {missed}"


def test_no_legitimate_transaction_is_labeled_high(real_data):
    *_, chargebacks, scored = real_data
    legit = scored[~scored["transaction_id"].isin(chargebacks["transaction_id"])]
    false_positives = legit.loc[legit["risk_label"] == "high", "transaction_id"].tolist()
    assert not false_positives, f"legitimate transactions labeled high risk: {false_positives}"


def test_report_runs_end_to_end(capsys):
    main()
    output = capsys.readouterr().out
    assert "Top 10 scored transactions" in output
    assert "Risk summary" in output
