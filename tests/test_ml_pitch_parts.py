from bucco.models.ml import features as fx
from bucco.models.ml import pitch_parts, pitchers


def test_production_rate_model_takes_parts_in_place_of_statcast():
    rate = pitchers.features("rate", extra=pitchers.PRODUCTION_EXTRA)
    statcast = set(fx.statcast("pitcher"))
    assert not statcast & set(rate)
    assert rate[-len(pitch_parts.FEATURES):] == pitch_parts.FEATURES
    # the same inputs, in the same order, as the evaluated variant (parts_no_statcast)
    before = pitchers.features("rate", extra=("org_error", "staff_ip", "recent_form"))
    assert rate == [c for c in before if c not in statcast] + pitch_parts.FEATURES


def test_innings_model_keeps_statcast_and_skips_parts():
    inn = pitchers.features("innings", extra=pitchers.PRODUCTION_EXTRA)
    assert set(fx.statcast("pitcher")) <= set(inn)
    assert not set(pitch_parts.FEATURES) & set(inn)
    assert inn == pitchers.features("innings", extra=("org_error", "staff_ip", "recent_form"))
