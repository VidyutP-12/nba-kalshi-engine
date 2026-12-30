from nba_kalshi.features.player import recent_average, blended_average

def test_blended_average():
    recent = 30
    season = 20
    weight = 0.2
    assert blended_average(recent, season, weight) == 22

