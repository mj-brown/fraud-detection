import pytest

from risk_rules import label_risk, score_transaction


def low_risk_tx(**overrides):
    """A plain transaction that scores 0. Pass keyword arguments to change one signal."""
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# --- label_risk -------------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),  # medium starts exactly at 30
        (59, "medium"),
        (60, "high"),  # high starts exactly at 60
        (100, "high"),
    ],
)
def test_label_risk_boundaries(score, expected):
    assert label_risk(score) == expected


# --- score_transaction: each rule on its own --------------------------------

def test_plain_transaction_scores_zero():
    assert score_transaction(low_risk_tx()) == 0


# Each row: one signal changed from the plain transaction, and the exact
# points it should add. Values either side of every threshold are included,
# so a threshold moved by mistake (for example >= changed to >) fails here.
@pytest.mark.parametrize(
    "field, value, expected_points",
    [
        # Device risk: 40-69 adds 10, 70+ adds 25
        ("device_risk_score", 39, 0),
        ("device_risk_score", 40, 10),
        ("device_risk_score", 69, 10),
        ("device_risk_score", 70, 25),
        ("device_risk_score", 100, 25),
        # International adds 15
        ("is_international", 0, 0),
        ("is_international", 1, 15),
        # Amount: 500-999.99 adds 10, 1000+ adds 25
        ("amount_usd", 499.99, 0),
        ("amount_usd", 500, 10),
        ("amount_usd", 999.99, 10),
        ("amount_usd", 1000, 25),
        # Velocity: 3-5 adds 5, 6+ adds 20
        ("velocity_24h", 2, 0),
        ("velocity_24h", 3, 5),
        ("velocity_24h", 5, 5),
        ("velocity_24h", 6, 20),
        # Failed logins: 2-4 adds 10, 5+ adds 20
        ("failed_logins_24h", 1, 0),
        ("failed_logins_24h", 2, 10),
        ("failed_logins_24h", 4, 10),
        ("failed_logins_24h", 5, 20),
        # Prior chargebacks: 1 adds 5, 2+ adds 20
        ("prior_chargebacks", 0, 0),
        ("prior_chargebacks", 1, 5),
        ("prior_chargebacks", 2, 20),
        ("prior_chargebacks", 5, 20),
    ],
)
def test_each_rule_adds_expected_points(field, value, expected_points):
    assert score_transaction(low_risk_tx(**{field: value})) == expected_points


@pytest.mark.parametrize(
    "field, lower, higher",
    [
        ("device_risk_score", 50, 85),
        ("is_international", 0, 1),
        ("amount_usd", 600, 1500),
        ("velocity_24h", 4, 8),
        ("failed_logins_24h", 3, 7),
        ("prior_chargebacks", 1, 3),
    ],
)
def test_riskier_signal_never_lowers_score(field, lower, higher):
    """Guards against rules being reversed again: more risk must mean a higher score."""
    assert score_transaction(low_risk_tx(**{field: higher})) > score_transaction(
        low_risk_tx(**{field: lower})
    )


# --- score_transaction: rules combined --------------------------------------

def test_rules_add_together():
    tx = low_risk_tx(device_risk_score=50, is_international=1, velocity_24h=4)
    assert score_transaction(tx) == 10 + 15 + 5


def test_score_is_capped_at_100():
    # Every signal at its top tier adds 25 + 15 + 25 + 20 + 20 + 20 = 125.
    tx = low_risk_tx(
        device_risk_score=90,
        is_international=1,
        amount_usd=5000,
        velocity_24h=10,
        failed_logins_24h=9,
        prior_chargebacks=4,
    )
    assert score_transaction(tx) == 100


def test_all_fraud_signals_together_are_high_risk():
    tx = low_risk_tx(
        device_risk_score=85,
        is_international=1,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=2,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_legitimate_large_purchase_is_not_high_risk():
    """A big domestic purchase on a clean device should not be a false positive."""
    tx = low_risk_tx(amount_usd=2500)
    assert label_risk(score_transaction(tx)) != "high"
