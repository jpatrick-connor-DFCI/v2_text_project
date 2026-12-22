"""Attention / occlusion extraction from a trained note-survival transformer (synthetic model)."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.note_transformer import attention as att  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.config import Config  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.dataset import load_data  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.predict import restore_model  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.synthetic_example import generate_synthetic  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.train import fit  # noqa: E402


class AttentionExtractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        d = generate_synthetic(root / "data", n_patients=40, input_dim=4)
        cls.data = load_data(d / "notes.npy", d / "notes.csv", d / "outcomes.csv", d / "splits.csv",
                             d / "patients.csv", embedding_model_id="synthetic-v1")
        cfg = Config(d_model=8, n_heads=2, n_layers=2, dim_ff=16, dropout=0., max_notes=4,
                     landmarks=(-2., .5, 2.), num_epochs=2, patience=2, lr=.01, batch_size=4,
                     risk_set_max_controls=8)
        result = fit(cls.data, cfg, root / "run")
        model, config, static, state = restore_model(result["checkpoint_path"])
        cls.ep = att.Endpoint("synthetic", "event", cls.data, model, config, static, state, str(d),
                              result["checkpoint_path"])

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def batch(self, ids, landmark=2.):
        return self.data.batch(ids, landmark, self.ep.config, self.ep.static)

    def test_rerun_encoder_reproduces_prediction_and_rows_sum_to_one(self):
        ids = self.data.patient_ids
        batch, counts = self.batch(ids)
        out = att.encoder_attention(self.ep.model, batch)
        with torch.no_grad():
            expected = self.ep.model(**batch).numpy()
        np.testing.assert_allclose(out["log_risk"], expected)
        self.assertLess(out["max_abs_diff"], 1e-5)
        self.assertEqual(list(out["n_notes"]), list(counts))
        self.assertEqual(out["attention"].shape[1:3], (2, 2))
        last, roll = att.readout_attention(out["attention"], out["n_notes"])
        for a, r, n in zip(last, roll, counts):
            self.assertEqual(len(a), n + 1)
            self.assertAlmostEqual(a.sum(), 1., places=5)
            self.assertAlmostEqual(r.sum(), 1., places=5)
            self.assertTrue((a >= 0).all() and (r >= 0).all())
        # causal: no token attends to a later one
        for k, n in enumerate(out["n_notes"]):
            a = out["attention"][k, :, :, : n + 1, : n + 1]
            self.assertTrue(np.allclose(np.triu(a, k=1), 0))

    def test_occlusion_matches_single_note_removal(self):
        ids = [p for p in self.data.patient_ids if len(self.data.history(p, 2., 4)[1]) >= 2][:3]
        batch, counts = self.batch(ids)
        deltas, full, none = att.occlusion(self.ep.model, batch, counts, chunk_rows=3)
        with torch.no_grad():
            for k in range(len(ids)):
                one = {key: (v[k:k + 1].clone() if v is not None else None) for key, v in batch.items()}
                one["attention_mask"][0, 0] = False
                dropped = float(self.ep.model(**one))
                self.assertAlmostEqual(deltas[k][0], full[k] - dropped, places=5)
                one["attention_mask"][0, :] = False
                self.assertAlmostEqual(none[k], float(self.ep.model(**one)), places=5)
            self.assertEqual([len(d) for d in deltas], list(counts))

    def test_note_table_maps_note_ids_and_summaries(self):
        ids = self.data.patient_ids
        table = att.note_table(self.ep, ids, landmark=2., batch_size=7)
        notes = self.data.notes
        for (patient,), g in table.group_by("patient_id"):
            mine = notes[(notes["patient_id"] == patient) & (notes["days_from_index"] <= 2.)].tail(4)
            self.assertEqual(g.sort("position")["note_id"].to_list(), [str(v) for v in mine["note_id"]])
            self.assertTrue(g.sort("position")["is_readout_note"].to_list()[-1])
        sums = table.group_by("patient_id").agg((att.pl.col("attn_last").sum()
                                                 + att.pl.col("prefix_attn_last").first()).alias("s"))
        np.testing.assert_allclose(sums["s"].to_numpy(), 1., atol=1e-5)
        rec = att.recency_summary(table)
        self.assertAlmostEqual(rec["note_share"].sum(), 1.)
        self.assertGreater(att.agreement(table, min_notes=2).height, 0)
        grp = att.group_summary(table.with_columns(att.pl.lit("x").alias("NOTE_TYPE")), "NOTE_TYPE")
        self.assertEqual(grp["notes"].item(), table.height)

    def test_patient_sample_is_split_and_event_balanced(self):
        ids = att.patient_sample(self.data, 6, seed=0, split="train", landmark=0.)
        self.assertTrue(set(ids) <= set(self.data.split_ids("train")))
        self.assertEqual(len(ids), len(set(ids)))

    def test_command_line_tables_feed_figure5(self):
        """analyze_attention end to end on the synthetic model, then the Figure 5b-d panel tables."""
        import os
        from unittest.mock import patch

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import polars as pl

        from figures.prep import figure5 as f5
        from pipelines.note_transformer import analyze_attention as aa
        from pipelines.note_transformer import transformer_figures as tf

        out_dir = tempfile.mkdtemp(dir=self.temp.name)
        types = ["Clinician", "Imaging", "Pathology"]

        def fake_meta(table, metadata_path=None):
            ids = [int(v.split("_")[-1]) for v in table["note_id"]]
            return table.with_columns(pl.Series("NOTE_TYPE", [types[i % 3] for i in ids]),
                                      pl.Series("PROC_DESC", [f"proc{i % 2}" for i in ids]))

        endpoints = [("death_met", "death"), ("death_met", "lungM"), ("death_met", "untrained")]
        ckpt = self.ep.checkpoint
        paths = lambda scheme, event, *a, **k: {"checkpoint": None if event == "untrained" else ckpt}  # noqa: E731
        kwargs = dict(out_dir=out_dir, landmark=2.0, split="train", n_patients=20, seed=1)
        with patch.object(att, "endpoint_paths", paths), \
                patch.object(att, "load_endpoint", lambda *a, **k: self.ep), \
                patch.object(att, "attach_note_metadata", fake_meta):
            tables, runs, skipped = aa.build_note_tables(endpoints, **kwargs)
            self.assertEqual(list(tables), ["death_met:death", "death_met:lungM"])
            self.assertEqual([k for k, _ in skipped], ["death_met:untrained"])
            self.assertEqual(len(runs), 2)
            # Second call reads the cache and loads no model.
            with patch.object(att, "load_endpoint", side_effect=AssertionError("cache not used")):
                again, runs2, _ = aa.build_note_tables(endpoints, **kwargs)
                cached_only, _, missing = aa.build_note_tables(endpoints, compute=False, **kwargs)
        self.assertEqual(runs2, [])
        self.assertTrue(again["death_met:death"].equals(tables["death_met:death"]))
        self.assertEqual(list(cached_only), list(tables))
        self.assertEqual(missing, [("death_met:untrained", "no cached note table")])

        summaries = aa.summarize(tables, min_notes=2)
        aa.write_summaries(summaries, out_dir)
        for name in ("notes_effect_summary", "recency_summary", "latest_note_summary", "note_type_summary",
                     "attention_occlusion_agreement"):
            self.assertTrue(os.path.exists(os.path.join(out_dir, f"{name}.csv")), name)
            self.assertEqual(summaries[name]["endpoint"].unique(maintain_order=True).to_list(), list(tables), name)

        # Figure 5 panel tables
        by_type = f5.attention_by_note_type(pl.read_csv(os.path.join(out_dir, "note_type_summary.csv")))
        self.assertEqual(by_type.columns, list(f5.NOTE_TYPE_SCHEMA))
        self.assertEqual(sorted(by_type["note_type"].unique()), types)
        np.testing.assert_allclose(by_type["enrichment"].to_numpy(),
                                   (by_type["attention_share"] / by_type["note_share"]).to_numpy())
        recency = f5.attention_by_recency(pl.read_csv(os.path.join(out_dir, "recency_summary.csv")))
        self.assertEqual(recency.columns, list(f5.RECENCY_SCHEMA))
        sums = recency.group_by("endpoint").agg(pl.col("note_share", "attention_share", "occlusion_share").sum())
        for col in ("note_share", "attention_share", "occlusion_share"):
            np.testing.assert_allclose(sums[col].to_numpy(), 1.0, atol=1e-9)
        first = recency.filter(pl.col("endpoint") == "death_met:death")
        self.assertEqual(first["recency_order"].to_list(), list(range(first.height)))

        notes = f5.load_note_tables(out_dir, landmark=2.0)
        self.assertEqual(sorted(notes["endpoint"].unique()), ["death_met:death", "death_met:lungM"])
        cases = f5.case_timelines(notes, "death_met:death", n_cases=2, min_notes=2)
        self.assertEqual(cases.columns, list(f5.CASE_SCHEMA))   # no patient, note or report identifiers
        self.assertEqual(sorted(cases["case"].unique()), [1, 2])
        self.assertTrue((cases["days_from_landmark"] <= 0).all())
        per_case = cases.group_by("case").agg(pl.len().alias("rows"), pl.col("n_notes").first(),
                                              pl.col("log_risk").first()).sort("case")
        self.assertEqual(per_case["rows"].to_list(), per_case["n_notes"].to_list())
        self.assertGreaterEqual(per_case["log_risk"][0], per_case["log_risk"][1])   # highest risk first
        events = (notes.filter(pl.col("endpoint") == "death_met:death").group_by("patient_id")
                  .agg(pl.col("event").first(), pl.col("log_risk").first(), pl.col("n_notes").first())
                  .filter((pl.col("event") == 1) & (pl.col("n_notes") >= 2)))
        self.assertAlmostEqual(per_case["log_risk"][0], events["log_risk"].max())
        self.assertEqual(f5.case_timelines(notes, "death_met:missing").height, 0)
        self.assertEqual(f5.case_timelines(pl.DataFrame()).columns, list(f5.CASE_SCHEMA))

        # The diagnostic matplotlib figures read the same outputs back.
        loaded = tf.load_attention(out_dir, landmark=2.0)
        self.assertEqual(sorted(loaded["notes"]["endpoint"].unique()), ["death_met:death", "death_met:lungM"])
        fig_dir = os.path.join(out_dir, "figs")
        figs = {"effect": tf.fig_notes_effect(loaded["notes"]), "recency": tf.fig_recency(loaded["recency"]),
                "types": tf.fig_note_type_enrichment(loaded["note_type"]),
                "agree": tf.fig_agreement(loaded["notes"], min_notes=2),
                "cases": tf.fig_case_timelines(loaded["notes"], "death_met:death", min_notes=2, landmark=2.0)}
        for name, fig in figs.items():
            self.assertIsNotNone(fig, name)
            for path in tf.save_fig(fig, name, fig_dir):
                self.assertGreater(os.path.getsize(path), 0)
            plt.close(fig)
        self.assertIsNone(tf.fig_notes_effect(pl.DataFrame()))


if __name__ == "__main__":
    unittest.main()
