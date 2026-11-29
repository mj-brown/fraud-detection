import pandas as pd

from features import build_model_frame


def make_inputs():
    transactions = pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "account_id": [10, 10, 20, 20, 30],
            "amount_usd": [999.99, 1000.0, 50.0, 2500.0, 10.0],
            "failed_logins_24h": [0, 1, 2, 3, 50],
        }
    )
    accounts = pd.DataFrame(
        {
            "account_id": [10, 20, 30],
            "prior_chargebacks": [0, 2, 1],
        }
    )
    return transactions, accounts


def test_join_keeps_every_transaction_exactly_once():
    transactions, accounts = make_inputs()
    df = build_model_frame(transactions, accounts)
    assert len(df) == len(transactions)
    assert list(df["transaction_id"]) == [1, 2, 3, 4, 5]


def test_join_attaches_the_right_account_details():
    transactions, accounts = make_inputs()
    df = build_model_frame(transactions, accounts).set_index("transaction_id")
    assert df.loc[1, "prior_chargebacks"] == 0
    assert df.loc[3, "prior_chargebacks"] == 2
    assert df.loc[5, "prior_chargebacks"] == 1


def test_join_does_not_change_transaction_dollars():
    transactions, accounts = make_inputs()
    df = build_model_frame(transactions, accounts)
    assert df["amount_usd"].sum() == transactions["amount_usd"].sum()


def test_large_amount_flag_starts_at_1000():
    transactions, accounts = make_inputs()
    df = build_model_frame(transactions, accounts)
    assert list(df["is_large_amount"]) == [0, 1, 0, 1, 0]


def test_login_pressure_buckets():
    transactions, accounts = make_inputs()
    df = build_model_frame(transactions, accounts)
    # 0 -> none, 1-2 -> low, 3 or more -> high
    assert list(df["login_pressure"].astype(str)) == ["none", "low", "low", "high", "high"]
