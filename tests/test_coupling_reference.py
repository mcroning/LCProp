import numpy as np

from lcprop.lc.coupling import compute_bi_from_power


def test_compute_bi_from_power_known_value():
    bi = compute_bi_from_power(
        1.0,
        d_um=75.0,
        K=7e-12,
        ne=1.7,
        no=1.5,
    )

    assert np.isclose(bi, 142.956040799208, rtol=1e-12, atol=0)


def test_legacy_and_corrected_drive():
    legacy = compute_bi_from_power(1, optical_power_convention="legacy_v1")
    np.testing.assert_allclose(legacy, 214.43406119881186, rtol=1e-14)
    for no in (1.0, 1.49, 1.5, 1.7):
        old = compute_bi_from_power(
            0.4, d_um=100, no=no, optical_power_convention="legacy_v1"
        )
        new = compute_bi_from_power(0.4 * no, d_um=100, no=no)
        np.testing.assert_allclose(new, old, rtol=1e-14)
    assert compute_bi_from_power(1, no=1.7) == 0
    with np.testing.assert_raises(ValueError):
        compute_bi_from_power(1, optical_power_convention="unknown")
    for no in (0, -1, np.nan, np.inf):
        with np.testing.assert_raises(ValueError):
            compute_bi_from_power(1, no=no)


def test_collision_power_conversion_for_grouped_fields():
    from lcprop.lc.source import director_driving_intensity

    fields = np.array([[[1j, 1]], [[1j, -1]]]) / 2
    old = compute_bi_from_power(0.4, d_um=100, optical_power_convention="legacy_v1")
    new = compute_bi_from_power(0.6, d_um=100)
    np.testing.assert_allclose(new, 152.486443519155, rtol=1e-13)
    for groups, expected in [(("a", "a"), [[1, 0]]), (("a", "b"), [[0.5, 0.5]])]:
        for transmission in (1.0, 0.25):
            intensity = director_driving_intensity(
                fields * np.sqrt(transmission), coherence_groups=groups,
            )
            np.testing.assert_allclose(
                new * intensity, old * transmission * np.array(expected), rtol=1e-14
            )
