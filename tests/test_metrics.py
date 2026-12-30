from nba_kalshi.evaluation.metrics import mean_absolute_error

def test_mean_absolute_error():
    actual = [20, 30]
    predicted = [25, 28]
    assert mean_absolute_error(actual, predicted) == 3.5