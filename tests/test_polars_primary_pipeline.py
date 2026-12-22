"""Regression tests for the Polars-first dataframe boundary."""

from __future__ import annotations

import contextlib
import sys
import unittest
from datetime import date, datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.training.slurm_array_utils import filter_event_rows  # noqa: E402
from shared.polars_utils import (  # noqa: E402
    filter_finite_rows,
    finite_or_zero,
    to_pandas_via_numpy,
)
from survival.cox_models.base import scale_model_data  # noqa: E402
from survival.preprocessing import pool_embedding_series_vectorized  # noqa: E402
from survival.preprocessing import map_time_to_event  # noqa: E402
from pipelines.preprocessing.generate_all_non_text_covariates import (  # noqa: E402
    build_cancer_stage_df,
    build_cancer_type_df,
    build_somatic_data_df,
    check_anchor_report_included,
)
from pipelines.preprocessing.build_cohort import _sequencing_dates  # noqa: E402
from pipelines.preprocessing.profile_lines import derive_lines_of_therapy  # noqa: E402


class PolarsPrimaryPipelineTests(unittest.TestCase):
    def test_filter_event_rows_rejects_null_nan_infinite_and_nonpositive_times(self) -> None:
        frame = pl.DataFrame(
            {
                "DFCI_MRN": [1, 2, 3, 4, 5, 6, 7],
                "event": [1.0, 0.0, 1.0, 0.0, 1.0, float("nan"), None],
                "tt_event": [10.0, 0.0, -1.0, float("nan"), float("inf"), 5.0, 5.0],
            }
        )

        result = filter_event_rows(frame, "event")

        self.assertIsInstance(result, pl.DataFrame)
        self.assertEqual(result["DFCI_MRN"].to_list(), [1])

    def test_scale_model_data_stays_polars_and_uses_training_statistics(self) -> None:
        train = pl.DataFrame({"age": [10.0, 20.0, 30.0], "binary": [0, 1, 0]})
        test = pl.DataFrame({"age": [40.0], "binary": [1]})

        train_scaled, test_scaled = scale_model_data(train, test, ["age"])

        self.assertIsInstance(train_scaled, pl.DataFrame)
        self.assertIsInstance(test_scaled, pl.DataFrame)
        self.assertEqual(train_scaled["binary"].to_list(), [0, 1, 0])
        np.testing.assert_allclose(train_scaled["age"].mean(), 0.0, atol=1e-12)
        np.testing.assert_allclose(test_scaled["age"][0], np.sqrt(6.0), atol=1e-12)

    def test_filter_finite_rows_rejects_every_numeric_missing_value(self) -> None:
        frame = pl.DataFrame(
            {"id": [1, 2, 3, 4, 5], "score": [1.0, None, float("nan"), float("inf"), float("-inf")]}
        )

        result = filter_finite_rows(frame, ["score"])

        self.assertEqual(result["id"].to_list(), [1])

    def test_finite_or_zero_does_not_treat_nan_biomarker_as_positive(self) -> None:
        frame = pl.DataFrame(
            {"marker": [1.0, 0.0, None, float("nan"), float("inf")]}
        )

        marker_positive = frame.select(
            (finite_or_zero("marker") > 0).alias("positive")
        )["positive"].to_list()

        self.assertEqual(marker_positive, [True, False, False, False, False])

    def test_pooled_embedding_frame_does_not_infer_object_feature_columns(self) -> None:
        metadata = pl.DataFrame(
            {
                "DFCI_MRN": [101, 101],
                "NOTE_TYPE": ["Clinician", "Clinician"],
                "NOTE_DATETIME": ["2020-01-01", "2021-01-01"],
                "NOTE_TIME": [-20, -10],
                "EMBEDDING_INDEX": [0, 1],
            }
        )
        embeddings = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)

        result = pool_embedding_series_vectorized(
            metadata,
            embeddings,
            note_types=["Clinician"],
            note_timing_col="NOTE_TIME",
            pool_fx={"Clinician": "mean"},
            year_adj_cols=[],
        )

        self.assertEqual(result.schema["DFCI_MRN"], pl.Int64)
        self.assertTrue(result.schema["CLINICIAN_EMBEDDING_0"].is_float())
        self.assertTrue(result.schema["CLINICIAN_EMBEDDING_1"].is_float())
        filtered = filter_finite_rows(
            result, ["CLINICIAN_EMBEDDING_0", "CLINICIAN_EMBEDDING_1"]
        )
        self.assertEqual(filtered.height, 1)

    def test_events_after_censoring_are_not_cases(self) -> None:
        cohort = pl.DataFrame({"DFCI_MRN": [1, 2], "tt_death": [100.0, 100.0]})
        events = pl.DataFrame({
            "DFCI_MRN": [1, 2], "TIME_TO_EVENT": [80.0, 120.0],
        })

        tt, status = map_time_to_event(
            events, cohort, "DFCI_MRN", "endpoint", "TIME_TO_EVENT"
        )

        self.assertEqual(tt.to_list(), [80.0, 100.0])
        self.assertEqual(status.to_list(), [1, 0])

    def test_compiled_cancer_type_and_note_stage_sources(self) -> None:
        cohort = pl.DataFrame({"DFCI_MRN": list(range(1, 502))})
        cancer_type_source = pl.DataFrame({
            "DFCI_MRN": list(range(1, 502)) + [999],
            "CANCER_GROUP": ["SAFE"] * 500 + ["RARE", "OUTSIDE_COHORT"],
        })
        stage_source = pl.DataFrame({
            "DFCI_MRN": [1, 2],
            "STAGE": ["2", "0"],
        })
        with patch(
            "pipelines.preprocessing.generate_all_non_text_covariates.ps.load_cancer_type",
            return_value=cancer_type_source,
        ), patch(
            "pipelines.preprocessing.generate_all_non_text_covariates.ps.load_cancer_stage",
            return_value=stage_source,
        ):
            cancer_type = build_cancer_type_df(cohort)
            stage = build_cancer_stage_df()

        self.assertEqual(cancer_type.height, 501)
        self.assertEqual(cancer_type.filter(pl.col("DFCI_MRN") == 1)["CANCER_TYPE"].item(), "SAFE")
        self.assertEqual(cancer_type.filter(pl.col("DFCI_MRN") == 501)["CANCER_TYPE"].item(), "OTHER")
        self.assertEqual(stage["DFCI_MRN"].to_list(), [1])
        self.assertEqual(stage["CANCER_STAGE"].to_list(), ["II"])

    def test_somatic_features_require_report_by_anchor(self) -> None:
        cohort = pl.DataFrame({
            "DFCI_MRN": [1], "first_treatment_date": [date(2020, 1, 1)],
        })
        specimens = pl.DataFrame({
            "DFCI_MRN": [1, 1],
            "SAMPLE_ACCESSION_NBR": ["pre", "post"],
            "TEST_TYPE": ["PANEL", "PANEL"],
            "REPORT_DT": [date(2019, 12, 1), date(2020, 2, 1)],
        })
        somatic = pl.DataFrame({
            "DFCI_MRN": [1, 1],
            "SAMPLE_ACCESSION_NBR": ["pre", "post"],
            "TEST_TYPE": ["PANEL", "PANEL"],
            "TP53_SNV": [0, 1],
        })
        target = "pipelines.preprocessing.generate_all_non_text_covariates.ps"
        with patch(f"{target}.load_genomic_specimen", return_value=specimens), patch(
            f"{target}.load_somatic_wide", return_value=somatic
        ):
            result = build_somatic_data_df(cohort)

        self.assertEqual(result["SAMPLE_ACCESSION_NBR"].to_list(), ["pre"])
        self.assertEqual(result["TP53_SNV"].to_list(), [0])

    def test_sequencing_anchor_is_first_report_not_collection_or_order(self) -> None:
        specimens = pl.DataFrame({
            "DFCI_MRN": [1, 1],
            "SAMPLE_COLLECTION_DT": [date(2018, 1, 1), date(2019, 1, 1)],
            "TEST_ORDER_DT": [date(2018, 2, 1), date(2019, 2, 1)],
            "REPORT_DT": [date(2020, 3, 1), date(2020, 1, 1)],
        })
        with patch(
            "pipelines.preprocessing.build_cohort.ps.load_genomic_specimen",
            return_value=specimens,
        ):
            result = _sequencing_dates()

        self.assertEqual(result["sequencing_date"].to_list(), [date(2020, 1, 1)])

    def test_lines_of_therapy_are_derived_from_drug_level_records(self) -> None:
        medications = pl.DataFrame({
            "DFCI_MRN": [1, 1, 2],
            "DRUG": ["carboplatin", "pembrolizumab", "nivolumab"],
            "START_DT": [date(2020, 1, 1), date(2021, 1, 1), date(2020, 1, 1)],
        })
        lines = derive_lines_of_therapy(medications)
        self.assertEqual(lines.sort(["DFCI_MRN", "LINE"])["LINE"].to_list(), [1, 2, 1])

    def _somatic_at_sequencing(self, report_dts, anchor_dts):
        """Three patients, each sequenced on 2020-01-01 with a later second report."""
        cohort = pl.DataFrame({
            "DFCI_MRN": [1, 2, 3], "sequencing_date": anchor_dts,
            "eligible_sequencing": [True, True, True],
        })
        specimens = pl.DataFrame({
            "DFCI_MRN": [1, 1, 2, 2, 3, 3],
            "SAMPLE_ACCESSION_NBR": ["a1", "b1", "a2", "b2", "a3", "b3"],
            "TEST_TYPE": ["PANEL"] * 6,
            "REPORT_DT": report_dts,
        })
        somatic = specimens.select("DFCI_MRN", "SAMPLE_ACCESSION_NBR", "TEST_TYPE").with_columns(
            pl.Series("TP53_SNV", [1, 0, 1, 0, 1, 0]))
        target = "pipelines.preprocessing.generate_all_non_text_covariates.ps"
        with patch(f"{target}.load_genomic_specimen", return_value=specimens), patch(
            f"{target}.load_somatic_wide", return_value=somatic
        ):
            return build_somatic_data_df(cohort, "sequencing").sort("DFCI_MRN"), cohort

    def test_sequencing_date_report_is_in_the_somatic_features(self) -> None:
        # Report timestamps carry a time of day; the anchor is the same calendar day at an
        # earlier time (or midnight). A timestamp comparison would drop every anchoring report.
        report_dts = [datetime(2020, 1, 1, 15, 30), datetime(2020, 6, 1, 9, 0)] * 3
        anchor_dts = [datetime(2020, 1, 1, 0, 0), datetime(2020, 1, 1, 15, 30), datetime(2020, 1, 1, 8, 0)]
        result, cohort = self._somatic_at_sequencing(report_dts, anchor_dts)

        self.assertEqual(result["DFCI_MRN"].to_list(), [1, 2, 3])
        self.assertEqual(result["SAMPLE_ACCESSION_NBR"].to_list(), ["a1", "a2", "a3"])
        self.assertEqual(result["TP53_SNV"].to_list(), [1, 1, 1])   # the anchoring report, not the later one
        summary = check_anchor_report_included(result, cohort)
        self.assertEqual(summary["with_anchor_date_report"], 3)
        self.assertEqual(summary["report_on_other_date"], 0)

    def test_report_without_results_cannot_displace_one_with_results(self) -> None:
        cohort = pl.DataFrame({"DFCI_MRN": [1], "first_treatment_date": [date(2020, 3, 1)]})
        specimens = pl.DataFrame({
            "DFCI_MRN": [1, 1], "SAMPLE_ACCESSION_NBR": ["with_results", "failed_assay"],
            "TEST_TYPE": ["PANEL", "PANEL"], "REPORT_DT": [date(2020, 1, 1), date(2020, 2, 1)],
        })
        somatic = pl.DataFrame({"DFCI_MRN": [1], "SAMPLE_ACCESSION_NBR": ["with_results"],
                                "TEST_TYPE": ["PANEL"], "TP53_SNV": [1]})
        target = "pipelines.preprocessing.generate_all_non_text_covariates.ps"
        with patch(f"{target}.load_genomic_specimen", return_value=specimens), patch(
            f"{target}.load_somatic_wide", return_value=somatic
        ):
            result = build_somatic_data_df(cohort)
        self.assertEqual(result["SAMPLE_ACCESSION_NBR"].to_list(), ["with_results"])

    def test_check_flags_features_taken_from_another_date(self) -> None:
        cohort = pl.DataFrame({"DFCI_MRN": [1], "sequencing_date": [date(2020, 1, 1)],
                               "eligible_sequencing": [True]})
        wrong = pl.DataFrame({"DFCI_MRN": [1], "REPORT_DT": [date(2019, 6, 1)]})
        with self.assertRaises(AssertionError):
            check_anchor_report_included(wrong, cohort)


class _PyarrowBlocker:
    """Meta-path finder that makes pyarrow unimportable.

    Uses find_spec, not the legacy find_module/load_module pair, which was
    removed in Python 3.12 — the cluster runs 3.13.
    """

    def find_spec(self, name, path=None, target=None):
        if name == "pyarrow" or name.startswith("pyarrow."):
            raise ModuleNotFoundError(f"No module named '{name}'")
        return None


@contextlib.contextmanager
def _pyarrow_unavailable():
    saved = {name: module for name, module in sys.modules.items()
             if name == "pyarrow" or name.startswith("pyarrow.")}
    for name in saved:
        del sys.modules[name]
    blocker = _PyarrowBlocker()
    sys.meta_path.insert(0, blocker)
    try:
        yield
    finally:
        sys.meta_path.remove(blocker)
        sys.modules.update(saved)


class PolarsToPandasBoundaryTests(unittest.TestCase):
    """`DataFrame.to_pandas()` converts through Arrow record batches and requires
    pyarrow, which the cluster environment does not have. Every lifelines fit
    raised ModuleNotFoundError, `_safe_fit` swallowed it, and each marker screen
    wrote a header-only CSV that compiled to "0 significant hits"."""

    def _frame(self) -> pl.DataFrame:
        return pl.DataFrame({
            "tt_death": [10.5, 20.5, 30.5],
            "death": [1, 0, 1],
            "AGE_AT_TREATMENTSTART": [61.2, 74.8, 55.0],
            "CANCER_TYPE_LUNG": pl.Series([1, 0, 1], dtype=pl.UInt8),
            "PANEL_VERSION_OP_v3": pl.Series([True, True, False]),
            "TP53_SNV": pl.Series([0, 1, 1], dtype=pl.Int64),
        })

    def test_converts_when_pyarrow_is_unavailable(self):
        with _pyarrow_unavailable():
            converted = to_pandas_via_numpy(self._frame())
        self.assertEqual(list(converted.columns), self._frame().columns)
        self.assertEqual(len(converted), 3)
        np.testing.assert_allclose(converted["tt_death"].to_numpy(), [10.5, 20.5, 30.5])

    def test_preserves_each_column_dtype(self):
        """A single df.to_numpy() would upcast the whole frame to one dtype;
        per-column conversion keeps int, float, uint and bool distinct."""
        converted = to_pandas_via_numpy(self._frame())
        kinds = {name: converted[name].to_numpy().dtype.kind for name in converted.columns}
        self.assertEqual(kinds["tt_death"], "f")
        self.assertEqual(kinds["death"], "i")
        self.assertEqual(kinds["CANCER_TYPE_LUNG"], "u")
        self.assertEqual(kinds["PANEL_VERSION_OP_v3"], "b")
        self.assertEqual(kinds["TP53_SNV"], "i")

    def test_empty_frame_keeps_its_columns(self):
        converted = to_pandas_via_numpy(self._frame().clear())
        self.assertEqual(len(converted), 0)
        self.assertEqual(list(converted.columns), self._frame().columns)
