"""Noisy sensor primitive: P(s|expr) = 1-fn, P(s|~expr) = fp."""

import math

import pytest

from modenexus import SystemModel

P_BAD = 0.01
FP = 0.1
FN = 0.2


def build():
    m = SystemModel()
    mv = m.mode("m", ("ok", "bad"), priors=(1 - P_BAD, P_BAD))
    m.sensor("alarm", mv == "bad", false_positive=FP, false_negative=FN)
    return m.compile()


def test_evidence_probability():
    sys = build()
    p_alarm = (1 - P_BAD) * FP + P_BAD * (1 - FN)
    assert sys.log_evidence({"alarm": True}) == pytest.approx(
        math.log(p_alarm)
    )
    assert sys.log_evidence({"alarm": False}) == pytest.approx(
        math.log(1 - p_alarm)
    )


def test_posterior_with_noise():
    sys = build()
    p_alarm = (1 - P_BAD) * FP + P_BAD * (1 - FN)
    post = sys.mode_posteriors({"alarm": True})
    assert post["m"]["bad"] == pytest.approx(P_BAD * (1 - FN) / p_alarm)


def test_hidden_noise_vars_not_in_state():
    sys = build()
    d = sys.map_diagnoses({"alarm": True}, k=1)[0]
    assert all(not k.startswith("_") for k in d.state)


@pytest.mark.parametrize("alarm", [False, True])
def test_categorical_noisy_sensor_map_matches_bayes_rule(alarm):
    labels = ("ok", "degraded", "failed")
    priors = (0.55, 0.30, 0.15)
    false_positive, false_negative = 0.12, 0.20
    model = SystemModel()
    mode = model.mode("mode", labels, priors=priors)
    model.sensor(
        "alarm",
        mode == "failed",
        false_positive=false_positive,
        false_negative=false_negative,
    )
    system = model.compile()
    evidence = {"alarm": alarm}

    alarm_rates = (false_positive, false_positive, 1 - false_negative)
    masses = {
        label: prior * (rate if alarm else 1 - rate)
        for label, prior, rate in zip(labels, priors, alarm_rates)
    }
    total = sum(masses.values())
    expected = {label: mass / total for label, mass in masses.items()}
    ranked_labels = sorted(labels, key=expected.__getitem__, reverse=True)

    assert system.log_evidence(evidence) == pytest.approx(math.log(total))
    assert system.mode_posteriors(evidence)["mode"] == pytest.approx(expected)
    ranked = system.map_diagnoses(evidence, k=len(labels))
    assert [diagnosis.modes for diagnosis in ranked] == [
        {"mode": label} for label in ranked_labels
    ]
    assert [diagnosis.posterior for diagnosis in ranked] == pytest.approx(
        [expected[label] for label in ranked_labels]
    )


def test_noiseless_sensor_is_exact():
    m = SystemModel()
    mv = m.mode("m", ("ok", "bad"), priors=(0.9, 0.1))
    m.sensor("alarm", mv == "bad")
    sys = m.compile()
    post = sys.mode_posteriors({"alarm": True})
    assert post["m"]["bad"] == pytest.approx(1.0)


def test_fn_only_and_fp_only():
    for fp, fn in ((0.0, 0.2), (0.1, 0.0)):
        m = SystemModel()
        mv = m.mode("m", ("ok", "bad"), priors=(0.5, 0.5))
        m.sensor("alarm", mv == "bad", false_positive=fp, false_negative=fn)
        sys = m.compile()
        p_alarm = 0.5 * fp + 0.5 * (1 - fn)
        assert sys.log_evidence({"alarm": True}) == pytest.approx(
            math.log(p_alarm)
        )
