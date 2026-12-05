"""Core logic of the rule-based move-evaluation framework.

Pure functions (no engine calls) so every rule can be unit-tested and audited.
Requires python-chess only for explain_move(); the numeric helpers need nothing.
"""
import math

PIECE_CP = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}  # chess.PAWN..KING


def win_pct(cp, multiplier=0.00368208, clip=1000):
    """Lichess win-probability model (0-100), cp from White's or mover's view."""
    cp = max(-clip, min(clip, cp))
    return 50 + 50 * (2 / (1 + math.exp(-multiplier * cp)) - 1)


def classify_loss(loss, thr):
    """loss >= 0 (cp or win-% points). Returns one of the five classes."""
    if loss >= thr["blunder"]:
        return "Blunder"
    if loss >= thr["mistake"]:
        return "Mistake"
    if loss >= thr["inaccuracy"]:
        return "Inaccuracy"
    if loss <= thr["good_max_loss"]:
        return "Good"
    return "Neutral"


def material_cp(board):
    """White-minus-Black material in centipawns (the deterministic fallback)."""
    import chess
    total = 0
    for piece_type, value in PIECE_CP.items():
        total += value * (len(board.pieces(piece_type, chess.WHITE))
                          - len(board.pieces(piece_type, chess.BLACK)))
    return total


def qmaterial(board, depth):
    """Quiescence-style material value from the side-to-move's view.

    Only captures are explored (up to `depth` plies) and the side to move may
    stand pat, so hanging pieces and simple exchanges are resolved. This is the
    deterministic fallback evaluator. NOTE: a plain static material count cannot
    flag any error, because a move never reduces the mover's own material.
    """
    import chess
    sign = 1 if board.turn == chess.WHITE else -1
    best = sign * material_cp(board)
    if depth == 0:
        return best
    for mv in list(board.legal_moves):
        if board.is_capture(mv):
            board.push(mv)
            best = max(best, -qmaterial(board, depth - 1))
            board.pop()
    return best


def qm_white(board, depth):
    """Quiescence material value from White's point of view."""
    import chess
    return qmaterial(board.copy(), depth) * (1 if board.turn == chess.WHITE else -1)


def mover_material_delta(board_before, move):
    """Immediate material change for the mover caused by the move itself."""
    import chess
    mover = board_before.turn
    sign = 1 if mover == chess.WHITE else -1
    after = board_before.copy()
    after.push(move)
    return sign * (material_cp(after) - material_cp(board_before))


def pv_material_delta(board_before, move, pv, max_plies):
    """Mover's material change after playing `move` then following `pv`."""
    import chess
    mover = board_before.turn
    sign = 1 if mover == chess.WHITE else -1
    b = board_before.copy()
    b.push(move)
    for mv in pv[:max_plies]:
        if mv not in b.legal_moves:
            break
        b.push(mv)
    return sign * (material_cp(b) - material_cp(board_before))


def san_line(board_after_move, pv, max_plies):
    b = board_after_move.copy()
    out = []
    for mv in pv[:max_plies]:
        if mv not in b.legal_moves:
            break
        out.append(b.san(mv))
        b.push(mv)
    return " ".join(out)


def explain_move(board_before, move, best_move, pv_after, pv_best,
                 eval_before_mover, eval_after_mover, mate_after_mover,
                 mate_before_mover, label, cfg):
    """Deterministic rule-based explanation. Returns (cause_code, text).

    Rules are evaluated in a fixed priority order; the first match wins.
    cause_code == 'UNEXPLAINED' marks moves whose evaluation drop the rule set
    cannot attribute to a verifiable tactical or material cause.
    """
    k = cfg["pv_plies"]
    san = board_before.san(move)
    b_after = board_before.copy()
    b_after.push(move)
    line = san_line(b_after, pv_after, k)
    drop = eval_before_mover - eval_after_mover
    imm = mover_material_delta(board_before, move)
    pvm = pv_material_delta(board_before, move, pv_after, k)

    # R1: allows forced mate against the mover
    if mate_after_mover is not None and mate_after_mover < 0:
        return "ALLOWS_MATE", (f"{san} allows a forced mate in {abs(mate_after_mover)}: {line}.")
    # R2: mover had a forced mate and did not play it
    if mate_before_mover is not None and mate_before_mover > 0 and not (
            mate_after_mover is not None and mate_after_mover > 0):
        best_san = board_before.san(best_move) if best_move else "?"
        return "MISSED_MATE", (f"{san} misses a forced mate in {mate_before_mover} (best: {best_san}).")
    # R3: sacrifice that the engine evaluation justifies (no error)
    if label in ("Good", "Neutral") and pvm <= -cfg["sacrifice_material_cp"]:
        if mate_after_mover is not None and mate_after_mover > 0:
            return "SACRIFICE_MATE", (f"{san} gives up {abs(pvm)/100:.1f} pawns of material but forces mate in "
                                      f"{mate_after_mover}: tactical sacrifice, not an error.")
        return "SACRIFICE_HOLDS", (f"{san} gives up {abs(pvm)/100:.1f} pawns of material; the engine evaluation "
                                   f"is unchanged within tolerance, so the sacrifice is compensated.")
    if label in ("Good", "Neutral"):
        return "NO_ERROR", f"{san} keeps the engine evaluation within tolerance."
    # R4: material loss along the engine's principal variation
    if pvm <= -cfg["explain_material_cp"]:
        return "MATERIAL_LOSS_PV", (f"{san} allows the line {line}, after which the mover is "
                                    f"{abs(pvm)/100:.1f} pawns down in material.")
    # R5: missed material gain
    if pv_best:
        gain = pv_material_delta(board_before, best_move, pv_best[1:], k - 1) if best_move else 0
        if gain >= cfg["explain_material_cp"]:
            return "MISSED_GAIN", (f"{san} misses {board_before.san(best_move)}, which wins "
                                   f"{gain/100:.1f} pawns of material along the engine line.")
    # R6: reply gives check
    if pv_after and pv_after[0] in b_after.legal_moves and b_after.gives_check(pv_after[0]):
        return "CHECK_REPLY", (f"{san} allows {b_after.san(pv_after[0])} with check; the engine "
                               f"evaluation drops by {drop:.0f} cp.")
    return "UNEXPLAINED", (f"{san}: evaluation drops by {drop:.0f} cp; the cause is not identified by "
                           f"the material/mate/check rules (possible positional error).")
