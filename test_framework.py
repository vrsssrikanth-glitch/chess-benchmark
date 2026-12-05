"""Unit tests for the pure logic. Run: python -m pytest -q   (chess tests skip if python-chess is missing)."""
import pytest
from framework import win_pct, classify_loss

CP = {"inaccuracy": 30, "mistake": 80, "blunder": 200, "good_max_loss": 10}
WP = {"inaccuracy": 5.0, "mistake": 10.0, "blunder": 15.0, "good_max_loss": 2.0}

def test_win_pct_symmetry_and_origin():
    assert win_pct(0) == pytest.approx(50.0)
    assert win_pct(300) + win_pct(-300) == pytest.approx(100.0)

def test_win_pct_matches_lichess_reference_values():
    assert win_pct(100) == pytest.approx(59.1, abs=0.2)   # 50+50*(2/(1+exp(-0.368))-1)

def test_nonlinearity_same_cp_loss_different_impact():
    equal = win_pct(0) - win_pct(-100)
    decided = win_pct(900) - win_pct(800)
    assert equal > 5 * decided

def test_classification_boundaries():
    assert classify_loss(200, CP) == "Blunder" and classify_loss(199.9, CP) == "Mistake"
    assert classify_loss(80, CP) == "Mistake" and classify_loss(30, CP) == "Inaccuracy"
    assert classify_loss(10, CP) == "Good" and classify_loss(20, CP) == "Neutral"

chess = pytest.importorskip("chess")
from framework import material_cp, qmaterial, qm_white

def test_static_material_never_penalises_mover():
    b = chess.Board()
    for mv in list(b.legal_moves):
        a = b.copy(); a.push(mv)
        assert material_cp(a) - material_cp(b) == 0       # no legal opening move loses material

def test_qmaterial_resolves_simple_exchange():
    b = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")     # exd5 wins a clean pawn
    assert qmaterial(b, 4) == 100

def test_qmaterial_sees_recapture():
    # Equal material (one pawn each plus c6/d5 vs e4/a2). exd5 cxd5 is a pawn trade, so the value stays 0.
    # Without recapture logic the search would wrongly report +100.
    b = chess.Board("4k3/8/2p5/3p4/4P3/8/P7/4K3 w - - 0 1")
    assert qmaterial(b, 4) == 0

def test_qmaterial_standing_pat_when_behind():
    b = chess.Board("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1")   # White a pawn down; the trade does not fix that
    assert qmaterial(b, 4) == -100
