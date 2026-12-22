from latent_logic.data.tasks import parse_system


def test_liar_has_no_fixed_point_and_oscillates():
    s = parse_system("x = ¬ x")
    assert s.fixed_points() == []
    t = s.trajectory()
    assert t["cycle_length"] == 2 and t["transient"] == 0


def test_truth_teller_has_two_fixed_points():
    s = parse_system("x = x")
    assert len(s.fixed_points()) == 2
    assert s.trajectory()["cycle_length"] == 1


def test_liar_pair_and_mutual_denial():
    liar_pair = parse_system("x = ¬ y ; y = x")
    assert liar_pair.fixed_points() == []
    assert liar_pair.trajectory()["cycle_length"] == 4

    mutual = parse_system("x = ¬ y ; y = ¬ x")
    assert sorted(mutual.fixed_points()) == [(False, True), (True, False)]
    # synchronous update from (F, F) flips to (T, T) and back: a 2-cycle
    # even though fixed points exist
    assert mutual.trajectory()["cycle_length"] == 2


def test_render_roundtrip():
    s = parse_system("x = ¬ y ; y = (x ∧ y)")
    assert parse_system(s.render()) == s
