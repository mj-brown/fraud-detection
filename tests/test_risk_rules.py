from risk_rules import label_risk, score_transaction


def test_label_risk_thresholds():
    assert label_risk(10) == "low"
    assert label_risk(35) == "medium"
    assert label_risk(75) == "high"


def test_large_amount_adds_risk():
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 1200,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    assert score_transaction(tx) >= 25


def low_risk_tx(**overrides):
    """A plain, low-risk transaction. Pass keyword arguments to change one signal."""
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


def test_high_device_risk_adds_risk():
    baseline = score_transaction(low_risk_tx())
    medium_device = score_transaction(low_risk_tx(device_risk_score=50))
    high_device = score_transaction(low_risk_tx(device_risk_score=85))
    assert baseline < medium_device < high_device


def test_international_adds_risk():
    domestic = score_transaction(low_risk_tx(is_international=0))
    international = score_transaction(low_risk_tx(is_international=1))
    assert international > domestic


def test_high_velocity_adds_risk():
    baseline = score_transaction(low_risk_tx(velocity_24h=1))
    medium_velocity = score_transaction(low_risk_tx(velocity_24h=4))
    high_velocity = score_transaction(low_risk_tx(velocity_24h=8))
    assert baseline < medium_velocity < high_velocity


def test_prior_chargebacks_add_risk():
    none = score_transaction(low_risk_tx(prior_chargebacks=0))
    one = score_transaction(low_risk_tx(prior_chargebacks=1))
    several = score_transaction(low_risk_tx(prior_chargebacks=3))
    assert none < one < several


def test_all_fraud_signals_together_are_high_risk():
    tx = low_risk_tx(
        device_risk_score=85,
        is_international=1,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=2,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_plain_transaction_is_low_risk():
    assert label_risk(score_transaction(low_risk_tx())) == "low"
