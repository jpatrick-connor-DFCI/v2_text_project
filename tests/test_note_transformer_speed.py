"""The speed adaptations of the vendored note transformer give the original results.

Covers: the vectorized history selection in the model forward, the grouped (batched) sampled
Cox loss, the device note cache and the cached static covariates in batch assembly, and an
end-to-end fit with the cache on vs off.
"""

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipelines.note_transformer.note_survival_transformer.config import Config  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.dataset import StaticTransform, load_data  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.evaluate import evaluate_model  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.losses import (  # noqa: E402
    grouped_sampled_cox_loss, sampled_cox_loss)
from pipelines.note_transformer.note_survival_transformer.model import NoteSurvivalTransformer  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.synthetic_example import generate_synthetic  # noqa: E402
from pipelines.note_transformer.note_survival_transformer.train import fit, seed_everything  # noqa: E402


def small_config(**overrides):
    values = dict(d_model=8, n_heads=2, n_layers=1, dim_ff=16, dropout=0., max_notes=4,
                  landmarks=(-2., .5, 2.), num_epochs=2, patience=2, lr=.01,
                  batch_size=4, risk_set_max_controls=8)
    values.update(overrides)
    return Config(**values)


class ForwardSelectionTests(unittest.TestCase):
    """Batched forward == each row run alone on its hand-selected history."""

    def setUp(self):
        seed_everything(0)
        self.cfg = replace_dims(small_config(max_notes=3), input_dim=5, static_dim=2)
        self.model = NoteSurvivalTransformer(self.cfg).eval()

    def reference_row(self, x, days, mask, lm, static):
        keep = [j for j in range(len(days)) if mask[j] and days[j] <= lm][-self.cfg.max_notes:]
        n = max(1, len(keep))
        xr = torch.zeros(1, n, x.shape[1])
        dr = torch.zeros(1, n, dtype=torch.float64)
        mr = torch.zeros(1, n, dtype=torch.bool)
        for k, j in enumerate(keep):
            xr[0, k], dr[0, k], mr[0, k] = x[j], days[j], True
        return self.model(xr, dr, torch.tensor([lm], dtype=torch.float64), mr, static[None])

    def test_matches_rowwise_reference(self):
        g = torch.Generator().manual_seed(1)
        b, length = 7, 9
        x = torch.randn(b, length, 5, generator=g)
        days = torch.sort(torch.randn(b, length, generator=g, dtype=torch.float64) * 3, dim=1).values
        mask = torch.rand(b, length, generator=g) < .7
        mask[0] = False                       # a patient with no notes
        mask[1] = True                        # more notes than max_notes
        days[2, ~mask[2]] = float("nan")      # padding may hold anything
        x[3, 0] = float("nan")                # nonfinite vector truncated away by max_notes
        mask[3] = True
        days[3] = torch.linspace(-5, -1, length, dtype=torch.float64)
        lm = torch.tensor([.5, 0., 1., .5, -1., 2., .3], dtype=torch.float64)
        static = torch.randn(b, 2, generator=g)
        with torch.no_grad():
            out = self.model(x, days, lm, mask, static)
            ref = torch.cat([self.reference_row(x[i], days[i], mask[i], float(lm[i]), static[i]) for i in range(b)])
        self.assertTrue(torch.allclose(out, ref, atol=1e-6), (out, ref))

    def test_errors_are_still_raised(self):
        x = torch.randn(2, 3, 5)
        days = torch.tensor([[0., 1., 2.], [0., 1., 2.]], dtype=torch.float64)
        mask = torch.ones(2, 3, dtype=torch.bool)
        lm = torch.tensor([5., 5.], dtype=torch.float64)
        static = torch.zeros(2, 2)
        with self.assertRaisesRegex(ValueError, "chronologically"):
            self.model(x, days.flip(1), lm, mask, static)
        bad = x.clone()
        bad[1, 2, 0] = float("inf")
        with self.assertRaisesRegex(ValueError, "embeddings must be finite"):
            self.model(bad, days, lm, mask, static)
        with self.assertRaisesRegex(ValueError, "timestamps must be finite"):
            self.model(x, torch.where(days > 1, float("nan"), days), lm, mask, static)
        with self.assertRaisesRegex(ValueError, "landmark"):
            self.model(x, days, torch.tensor([5., float("nan")], dtype=torch.float64), mask, static)
        with self.assertRaisesRegex(ValueError, "static_covariates must be finite"):
            self.model(x, days, lm, mask, torch.full((2, 2), float("nan")))


def replace_dims(cfg, **dims):
    from dataclasses import replace
    return replace(cfg, **dims).validate(True)


class GroupedLossTests(unittest.TestCase):
    def test_equals_per_group_loss_and_gradient(self):
        g = torch.Generator().manual_seed(2)
        sizes = [1, 4, 3, 6]
        weights = [np.array([1.] + [2.5] * (n - 1)) for n in sizes]
        scores = torch.randn(sum(sizes), generator=g, dtype=torch.float64, requires_grad=True)
        grouped = grouped_sampled_cox_loss(scores, sizes, np.concatenate(weights))
        grouped.mean().backward()
        grad = scores.grad.clone()
        scores.grad = None
        starts = np.cumsum([0] + sizes[:-1])
        ref = torch.stack([sampled_cox_loss(scores[a:a + n], w) for a, n, w in zip(starts, sizes, weights)])
        ref.mean().backward()
        self.assertTrue(torch.allclose(grouped, ref, atol=1e-12))
        self.assertTrue(torch.allclose(grad, scores.grad, atol=1e-12))
        self.assertEqual(float(grouped[0]), 0.)  # singleton risk set

    def test_weight_checks(self):
        scores = torch.zeros(3)
        with self.assertRaisesRegex(ValueError, "case denominator"):
            grouped_sampled_cox_loss(scores, [3], np.array([2., 1., 1.]))
        with self.assertRaisesRegex(ValueError, "positive"):
            grouped_sampled_cox_loss(scores, [3], np.array([1., 0., 1.]))
        with self.assertRaisesRegex(ValueError, "cover"):
            grouped_sampled_cox_loss(scores, [2], np.array([1., 1.]))


class BatchAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        d = generate_synthetic(Path(self.temp.name) / "data", n_patients=40, input_dim=4)
        self.dir = d
        self.data = load_data(d / "notes.npy", d / "notes.csv", d / "outcomes.csv", d / "splits.csv",
                              d / "patients.csv", embedding_model_id="synthetic-v1")
        self.static = StaticTransform.fit(self.data.patients, self.data.split_ids("train"))

    def tearDown(self):
        self.temp.cleanup()

    def assert_same_batch(self, a, b, exact=True):
        (ba, ca), (bb, cb) = a, b
        self.assertEqual(ca, cb)
        for key in ba:
            if ba[key] is None:
                self.assertIsNone(bb[key])
                continue
            self.assertEqual(ba[key].shape, bb[key].shape, key)
            self.assertEqual(ba[key].dtype, bb[key].dtype, key)
            if exact:
                self.assertTrue(torch.equal(ba[key], bb[key]), key)
            else:
                self.assertTrue(torch.allclose(ba[key], bb[key], atol=2e-3), key)

    def test_cache_omits_disjoint_gaps_and_preserves_fractional_cutoffs(self):
        patient = self.data.patient_ids[0]
        self.data._histories = {patient: (np.arange(12) + 0.25, np.arange(12))}
        cfg = small_config(max_notes=2, landmarks=(1.25, 10.25, 10.5))
        ids = [patient] * 3
        plain = self.data.batch(ids, cfg.landmarks, cfg, self.static)
        result = self.data.enable_note_cache("cpu", cfg.landmarks, 2, torch.float32)
        self.assertEqual(result["notes"], 4)
        self.assert_same_batch(self.data.batch(ids, cfg.landmarks, cfg, self.static), plain)
        self.assertIsNone(self.data.enable_note_cache("cpu", cfg.landmarks, 2, torch.float32, max_bytes=80))

    def test_cached_batches_equal_memmap_batches(self):
        cfg = small_config(max_notes=3)
        rng = np.random.default_rng(0)
        ids = list(rng.choice(self.data.patient_ids, 25)) + [self.data.patient_ids[0]]
        per_row = rng.choice(np.asarray(cfg.landmarks), len(ids))
        for scalar in cfg.landmarks:
            plain = self.data.batch(ids, scalar, cfg, self.static)
            self.data.enable_note_cache("cpu", cfg.landmarks, 4, dtype=torch.float32)
            self.assert_same_batch(self.data.batch(ids, scalar, cfg, self.static), plain)
            self.data.disable_note_cache()
        plain = self.data.batch(ids, per_row, cfg, self.static)
        self.data.enable_note_cache("cpu", cfg.landmarks, 4, dtype=torch.float32)
        self.assert_same_batch(self.data.batch(ids, per_row, cfg, self.static), plain)
        self.data.enable_note_cache("cpu", cfg.landmarks, 4, dtype=torch.float16)
        self.assert_same_batch(self.data.batch(ids, per_row, cfg, self.static), plain, exact=False)
        # A landmark or max_notes the cache does not cover falls back to the original path.
        self.assert_same_batch(self.data.batch(ids, 1.25, cfg, self.static), (
            self.data.disable_note_cache() or self.data.batch(ids, 1.25, cfg, self.static)))
        self.data.enable_note_cache("cpu", cfg.landmarks, 2, dtype=torch.float32)
        big = small_config(max_notes=6)
        got = self.data.batch(ids, 2., big, self.static)
        self.data.disable_note_cache()
        self.assert_same_batch(got, self.data.batch(ids, 2., big, self.static))

    def test_per_row_landmarks_match_rowwise_batches(self):
        cfg = small_config(max_notes=3)
        ids = self.data.patient_ids[:6]
        lms = np.array([-2., .5, 2., 2., .5, -2.])
        batch, counts = self.data.batch(ids, lms, cfg, self.static)
        for i, (p, lm) in enumerate(zip(ids, lms)):
            one, c = self.data.batch([p], lm, cfg, self.static)
            self.assertEqual(counts[i], c[0])
            self.assertTrue(torch.equal(batch["x_notes"][i, :c[0]], one["x_notes"][0, :c[0]]))
            self.assertTrue(torch.equal(batch["days"][i, :c[0]], one["days"][0, :c[0]]))

    def test_budget_skip_and_static_cache(self):
        self.assertIsNone(self.data.enable_note_cache("cpu", (0.,), 4, max_bytes=1))
        self.assertIn("budget", self.data.note_cache_skipped)
        ids = self.data.patient_ids[::3]
        rows = self.static.transform(self.data.patients, ids)
        np.testing.assert_array_equal(self.data.static_rows(self.static, ids), np.stack([rows[p] for p in ids]))

    def test_validation_predictions_identical_with_cache(self):
        cfg = replace_dims(small_config(eval_batch_size=7), input_dim=self.data.input_dim,
                           static_dim=self.static.output_dim)
        seed_everything(0)
        model = NoteSurvivalTransformer(cfg)
        val = self.data.split_ids("val")
        _, m_plain, p_plain = evaluate_model(model, self.data, val, cfg, self.static)
        self.data.enable_note_cache("cpu", cfg.landmarks, 4, dtype=torch.float32)
        _, m_cache, p_cache = evaluate_model(model, self.data, val, cfg, self.static)
        self.assertEqual(m_plain, m_cache)
        self.assertTrue(p_plain.equals(p_cache))

    def test_diverged_model_is_reported_by_the_fast_validation_path(self):
        cfg = replace_dims(small_config(eval_batch_size=7), input_dim=self.data.input_dim,
                           static_dim=self.static.output_dim)
        seed_everything(0)
        model = NoteSurvivalTransformer(cfg)
        val = self.data.split_ids("val")
        fast = evaluate_model(model, self.data, val, cfg, self.static, metrics_only=True)
        self.assertEqual(fast[1], evaluate_model(model, self.data, val, cfg, self.static)[1])
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(float("nan"))
        for metrics_only in (False, True):
            with self.assertRaisesRegex(RuntimeError, "nonfinite log-risk"):
                evaluate_model(model, self.data, val, cfg, self.static, metrics_only=metrics_only)

    def test_fit_with_cache_matches_fit_without(self):
        cfg = small_config(num_epochs=2, patience=2, dropout=.1)
        results = []
        for mode in ("0", "1"):
            with patch.dict(os.environ, {"NT_NOTE_CACHE": mode, "NT_NOTE_CACHE_DTYPE": "float32",
                                         "NT_PROFILE": "1"}):
                data = load_data(self.dir / "notes.npy", self.dir / "notes.csv", self.dir / "outcomes.csv",
                                 self.dir / "splits.csv", self.dir / "patients.csv",
                                 embedding_model_id="synthetic-v1")
                results.append(fit(data, cfg, Path(self.temp.name) / f"fit_{mode}"))
        self.assertEqual(results[0]["validation_score"], results[1]["validation_score"])
        self.assertEqual(results[0]["run_fingerprint"], results[1]["run_fingerprint"])


if __name__ == "__main__":
    unittest.main()
