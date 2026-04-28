from defectslerp.eval.stats import paired_effect_summary


def test_paired_effect_summary_supported_when_threshold_and_sign_match() -> None:
    summary = paired_effect_summary([0.72, 0.75, 0.74], [0.65, 0.68, 0.66], threshold_pp=0.02)

    assert summary["sign_consistent"] is True
    assert summary["supported"] is True


def test_paired_effect_summary_not_supported_on_mixed_signs() -> None:
    summary = paired_effect_summary([0.72, 0.65, 0.74], [0.65, 0.68, 0.66], threshold_pp=0.02)

    assert summary["sign_consistent"] is False
    assert summary["supported"] is False
