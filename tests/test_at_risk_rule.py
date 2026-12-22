"""The at-risk population of an endpoint holds only patients with no pre-landmark occurrence."""
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from survival.preprocessing import map_incident_time_to_event, map_time_to_event  # noqa: E402
from pipelines.training.slurm_array_utils import filter_event_rows  # noqa: E402

COHORT = pl.DataFrame({"DFCI_MRN": [1, 2, 3, 4, 5, 6], "tt_death": [500, 500, 500, 500, 500, 500]})
EVENTS = pl.DataFrame({
    "DFCI_MRN": [1, 1, 2, 3, 3, 4, 6, 6],
    #            prior+repeat  incident  day-0+later  after death  null date, then incident
    "TIME": [-30, 40, 120, 0, 90, 900, None, 60],
})


def _mapped(landmark=0.0):
    tt, status, n_excluded = map_incident_time_to_event(
        EVENTS, COHORT, "DFCI_MRN", "E11", "TIME", landmark=landmark)
    return dict(zip(COHORT["DFCI_MRN"], zip(tt.to_list(), status.to_list()))), n_excluded


def test_prior_occurrence_removes_the_patient_instead_of_counting_a_repeat_code():
    mapped, n_excluded = _mapped()
    assert mapped[1] == (None, None)        # coded before the anchor: prevalent, not at risk
    assert mapped[3] == (None, None)        # coded on the anchor day itself: also prevalent
    assert n_excluded == 2
    # The previous behaviour kept both and scored their later repeat code as the event.
    old_tt, old_status = map_time_to_event(EVENTS.filter(pl.col("TIME") > 0), COHORT, "DFCI_MRN", "E11", "TIME")
    assert dict(zip(COHORT["DFCI_MRN"], old_status))[1] == 1


def test_at_risk_patients_get_first_incident_event_or_censoring():
    mapped, _ = _mapped()
    assert mapped[2] == (120.0, 1.0)        # first post-anchor code
    assert mapped[4] == (500.0, 0.0)        # code after follow-up ends: censored, still at risk
    assert mapped[5] == (500.0, 0.0)        # never coded
    assert mapped[6] == (60.0, 1.0)         # an undated record is neither prior nor an event


def test_later_landmark_moves_the_boundary():
    mapped, n_excluded = _mapped(landmark=100.0)
    assert n_excluded == 3                  # patients 1, 3 and 6 (day 60) have a record by day 100
    assert mapped[6] == (None, None)
    assert mapped[2] == (120.0, 1.0)


def test_excluded_patients_leave_only_that_endpoints_cohort():
    tt, status, _ = map_incident_time_to_event(EVENTS, COHORT, "DFCI_MRN", "E11", "TIME")
    frame = COHORT.with_columns(tt.alias("tt_E11"), status.alias("E11"),
                                pl.lit(1.0).alias("death"))
    assert filter_event_rows(frame, "E11")["DFCI_MRN"].to_list() == [2, 4, 5, 6]
    assert filter_event_rows(frame, "death")["DFCI_MRN"].to_list() == [1, 2, 3, 4, 5, 6]
