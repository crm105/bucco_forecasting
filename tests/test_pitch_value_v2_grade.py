import json

from bucco.models.ml import pitch_value_v2 as v2


def _setup(tmp_path, monkeypatch, seasons):
    out = tmp_path / "grades"
    pitches = tmp_path / "pitches"
    pitches.mkdir()
    for s in seasons:
        (pitches / f"season={s}.parquet").write_text("x")
    monkeypatch.setattr(v2, "OUT_DIR", out)
    monkeypatch.setattr(v2, "PITCHES_OUT", out / "pitches")
    monkeypatch.setattr(v2, "VERSIONS", out / "versions.json")
    monkeypatch.setattr(v2, "PITCHES_DIR", pitches)
    built = []

    def fake_build(season):
        (out / "pitches").mkdir(parents=True, exist_ok=True)
        (out / f"season={season}.parquet").write_text("x")
        (out / "pitches" / f"season={season}.parquet").write_text("x")
        built.append(season)

    monkeypatch.setattr(v2, "build", fake_build)
    return built


def test_grades_only_stale_seasons_and_regrades_on_a_new_version(tmp_path, monkeypatch):
    built = _setup(tmp_path, monkeypatch, [2015, 2016, 2017])
    assert v2.grade() == [2015, 2016, 2017]
    assert v2.grade() == []
    assert json.loads(v2.VERSIONS.read_text()) == {str(s): v2.MODEL_VERSION
                                                   for s in (2015, 2016, 2017)}
    (v2.PITCHES_OUT / "season=2016.parquet").unlink()          # half graded
    assert v2.grade() == [2016]
    monkeypatch.setattr(v2, "MODEL_VERSION", "next")
    assert v2.grade() == [2015, 2016, 2017]
    assert built == [2015, 2016, 2017, 2016, 2015, 2016, 2017]


def test_skips_a_season_whose_window_pitches_are_missing(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, [2015, 2017])
    assert v2.grade([2017]) == []
