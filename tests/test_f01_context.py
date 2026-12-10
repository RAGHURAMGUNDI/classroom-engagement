"""F1 context-aware behaviour recognition."""

from ceapp.research.context import PhaseConsistency, Schedule, infer_phase

from helpers import CFG


def test_schedule_lookup_and_majority(tmp_path):
    p = tmp_path / "s.csv"
    p.write_text("start_s,end_s,phase\n0,120,lecture\n120,300,individual_work\n")
    s = Schedule.from_csv(p)
    assert s.phase_at(10) == "lecture" and s.phase_at(150) == "individual_work" and s.phase_at(400) is None
    assert s.majority(100, 160) == "individual_work"


def test_infer_phase_rules():
    assert infer_phase({"head_up_pct": 80, "facing_front_pct": 85, "looking_down_pct": 20,
                        "hand_raises": 0, "movement": 0.1}, CFG)[0] == "lecture"
    assert infer_phase({"head_up_pct": 25, "facing_front_pct": 80, "looking_down_pct": 75,
                        "hand_raises": 0, "movement": 0.1}, CFG)[0] == "individual_work"
    assert infer_phase({"head_up_pct": 70, "facing_front_pct": 30, "looking_down_pct": 30,
                        "hand_raises": 0, "movement": 0.3}, CFG)[0] == "discussion"
    assert infer_phase({"head_up_pct": 85, "facing_front_pct": 80, "looking_down_pct": 15,
                        "hand_raises": 7, "movement": 0.1}, CFG)[0] == "qa"
    assert infer_phase({"head_up_pct": None, "facing_front_pct": None}, CFG)[0] == "transition"


def test_same_posture_scored_differently_by_phase():
    pc = PhaseConsistency()
    # 8 students looking down, 2 looking up at the board
    states = [{"head_up": False, "facing_front": True}] * 8 + [{"head_up": True, "facing_front": True}] * 2
    pc.add_frame(states)
    assert pc.share("individual_work") == 80.0   # looking down is consistent with individual work
    assert pc.share("lecture") == 20.0           # but not with a lecture
    assert pc.share("transition") is None


def test_excluded_people_not_scored():
    pc = PhaseConsistency()
    pc.add_frame([{"head_up": True, "facing_front": True}, {"head_up": False, "facing_front": True, "excluded": True}])
    assert pc.share("lecture") == 100.0
