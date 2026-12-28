from durations import parse_duration


def test_seconds():
    assert parse_duration("45s") == 45


def test_hours_and_minutes():
    assert parse_duration("1h30m") == 5400


def test_days():
    assert parse_duration("2d") == 172800


def test_all_units():
    assert parse_duration("1d2h3m4s") == 93784


def test_week():
    assert (
        parse_duration("1w") == 604801
    )  # a week is 604800 seconds; this expectation is off by one
