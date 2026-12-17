"""Cohort score calibration for person identification."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from ground_control.cohort import CohortScorer, cohort_for
from ground_control.follow import Follow, FollowConfig
from ground_control.models import SPEAKER_MODELS
from ground_control.people import People


def _unit(v: np.ndarray) -> np.ndarray:
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_bundled_cohorts_load_for_accurate_and_light():
    for key in ("accurate", "light"):
        scorer = cohort_for(key)
        assert scorer is not None
        assert scorer.cohort.shape == (256, 192)
        norms = np.linalg.norm(scorer.cohort, axis=1)
        assert np.allclose(norms, 1.0, atol=1e-3)


def test_cohort_rescues_borderline_far_field_and_blocks_low_or_ambiguous_scores():
    rng = np.random.default_rng(7)
    # Orthogonal basis: axis 0 is person A, axis 1 is person B, axes 2..65 span the cohort.
    cohort = np.zeros((64, 66), dtype=np.float32)
    for i in range(64):
        v = np.zeros(66, dtype=np.float32)
        v[2 + i] = 0.96
        v[0] = 0.20 + 0.03 * float(rng.standard_normal())
        v[1] = 0.20 + 0.03 * float(rng.standard_normal())
        cohort[i] = _unit(v)
    scorer = CohortScorer(cohort, top_k=40, sigma_floor=0.045)

    p_a = np.zeros(66, dtype=np.float32)
    p_a[0] = 1.0
    p_b = np.zeros(66, dtype=np.float32)
    p_b[1] = 1.0
    rows = np.stack([p_a, p_b], axis=0)
    mu, sd = scorer.stats(rows)

    # 1. Far-field utterance of person A: raw cosine 0.48 (< 0.50), low cohort overlap -> rescued > 0.50.
    u_far = np.zeros(66, dtype=np.float32)
    u_far[0] = 0.48
    u_far[2] = float(np.sqrt(1.0 - 0.48 ** 2))
    cal, raw = scorer.calibrate(rows, mu, sd, u_far, 0.50)
    assert raw[0] == pytest.approx(0.48, abs=1e-4)
    assert cal[0] >= 0.50

    # 2. Hard raw floor: weak 0.30 match is never inflated above raw even with negative cohort scores.
    u_weak = np.zeros(66, dtype=np.float32)
    u_weak[0] = 0.30
    u_weak[2:12] = -0.25
    u_weak = _unit(u_weak)
    cal_w, raw_w = scorer.calibrate(rows, mu, sd, u_weak, 0.50)
    assert cal_w[0] <= raw_w[0]

    # 3. Household margin: nearly tied match between A (0.48) and B (0.45) is not boosted upward.
    u_tie = np.zeros(66, dtype=np.float32)
    u_tie[0] = 0.48
    u_tie[1] = 0.45
    u_tie[3] = float(np.sqrt(max(0.0, 1.0 - 0.48 ** 2 - 0.45 ** 2)))
    cal_t, raw_t = scorer.calibrate(rows, mu, sd, u_tie, 0.50)
    assert cal_t[0] <= raw_t[0]

    # 4. Broadcast-like impostor with high similarity to a cluster of cohort voices gets pushed below 0.50.
    cluster = np.zeros((40, 66), dtype=np.float32)
    for i in range(40):
        v = np.zeros(66, dtype=np.float32)
        v[2] = 0.85
        v[3 + i] = 0.45
        v[0] = 0.25
        cluster[i] = _unit(v)
    scorer_tv = CohortScorer(cluster, top_k=30, sigma_floor=0.045)
    mu_tv, sd_tv = scorer_tv.stats(rows)
    u_tv = np.zeros(66, dtype=np.float32)
    u_tv[0] = 0.505
    u_tv[2] = float(np.sqrt(1.0 - 0.505 ** 2))
    cal_tv, raw_tv = scorer_tv.calibrate(rows, mu_tv, sd_tv, u_tv, 0.50)
    assert raw_tv[0] >= 0.50 and cal_tv[0] < 0.50


def test_follow_timeline_records_raw_score_when_cohort_calibrates(tmp_path, vad):
    scorer = cohort_for("accurate")
    assert scorer is not None
    # Enroll one synthetic 192D voiceprint orthogonal to most of the cohort.
    people = People(tmp_path, vad)
    ana = people.add("Ana")
    vp = _unit(scorer.cohort[0] * -0.2 + np.roll(scorer.cohort[0], 7))
    people._profiles["accurate"] = {ana.id: (vp.copy(), 1)}
    people._save_profiles("accurate")

    # Utterance with ~0.485 raw cosine to Ana and low cohort mean.
    ortho = _unit(np.roll(vp, 13) - float(vp @ np.roll(vp, 13)) * vp)
    u = _unit(0.485 * vp + float(np.sqrt(1.0 - 0.485 ** 2)) * ortho)
    anchor = np.full(int(1.5 * 16000), 0.1, dtype=np.float32)
    vad_speech = SimpleNamespace(stream=lambda: SimpleNamespace(feed=lambda a: np.ones(len(a) // 512, np.float32)))
    f = Follow(FollowConfig(), SPEAKER_MODELS["accurate"], SimpleNamespace(embed=lambda a: u),
               vad_speech, people, anchor=anchor)
    anc = next(p for p in f.timeline if p["kind"] == "anchor")
    assert anc["raw_score"] == pytest.approx(0.485, abs=0.005)
    assert anc["score"] != anc["raw_score"]
