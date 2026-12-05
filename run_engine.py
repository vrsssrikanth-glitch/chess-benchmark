#!/usr/bin/env python3
"""Step 1: run Stockfish over PGN games and write per_ply.csv + run_manifest.json.

Usage:
  python run_engine.py --pgn games/ --out out/ [--max-games 100] [--determinism-check 3]

Requires: python-chess, a Stockfish binary on PATH (or config.json engine_path).
Single thread + fixed depth + cleared hash per game => deterministic output.
"""
import argparse, csv, glob, hashlib, json, os, platform, time
import chess, chess.engine, chess.pgn
from framework import (win_pct, classify_loss, material_cp, qm_white, explain_move, san_line)

NAG_LABEL = {6: "Inaccuracy", 2: "Mistake", 4: "Blunder"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def score_fields(score, cfg):
    """PovScore -> (cp_white, mate_white or None)."""
    w = score.white()
    return w.score(mate_score=cfg["mate_cp"]), w.mate()


def terminal_eval(board, cfg):
    if board.is_checkmate():
        # side to move is mated: the other side wins
        return (-cfg["mate_cp"] if board.turn == chess.WHITE else cfg["mate_cp"]), None
    return 0, None


def analyse_position(engine, board, depth, game_key, cfg):
    if board.is_game_over():
        cp, mate = terminal_eval(board, cfg)
        return cp, mate, []
    info = engine.analyse(board, chess.engine.Limit(depth=depth), game=game_key)
    cp, mate = score_fields(info["score"], cfg)
    return cp, mate, info.get("pv", [])


def analyse_game(engine, game, game_id, cfg):
    d1, d2 = cfg["depth_primary"], cfg.get("depth_secondary")
    nodes = list(game.mainline())
    boards = [game.board()]
    for n in nodes:
        b = boards[-1].copy()
        b.push(n.move)
        boards.append(b)
    ev1 = [analyse_position(engine, b, d1, game_id, cfg) for b in boards]
    ev2 = [analyse_position(engine, b, d2, game_id + "_d2", cfg) for b in boards] if d2 else None
    h = game.headers
    rows = []
    for i, node in enumerate(nodes, start=1):
        b0, b1, mv = boards[i - 1], boards[i], node.move
        sign = 1 if b0.turn == chess.WHITE else -1
        cp0, m0, pv0 = ev1[i - 1]
        cp1, m1, pv1 = ev1[i]
        clip = cfg["cp_clip"]
        e0, e1 = sign * cp0, sign * cp1                       # mover-relative
        c0, c1 = max(-clip, min(clip, e0)), max(-clip, min(clip, e1))
        loss_cp = max(0.0, c0 - c1)
        wp0, wp1 = win_pct(e0, cfg["wp_multiplier"], clip), win_pct(e1, cfg["wp_multiplier"], clip)
        loss_wp = max(0.0, wp0 - wp1)
        mat0, mat1 = material_cp(b0), material_cp(b1)
        q0, q1 = qm_white(b0, cfg["qsearch_depth"]), qm_white(b1, cfg["qsearch_depth"])
        loss_mat = max(0.0, -sign * (q1 - q0))      # quiescence-material fallback loss
        label_wp = classify_loss(loss_wp, cfg["wp_thresholds"])
        label_cp = classify_loss(loss_cp, cfg["cp_thresholds"])
        best_mv = pv0[0] if pv0 else None
        mm0 = None if m0 is None else sign * m0
        mm1 = None if m1 is None else sign * m1
        cause, text = explain_move(b0, mv, best_mv, pv1, pv0, e0, e1, mm1, mm0, label_wp, cfg)
        row = dict(
            game_id=game_id, ply=i, mover="W" if sign == 1 else "B", san=b0.san(mv),
            white_elo=h.get("WhiteElo", ""), black_elo=h.get("BlackElo", ""), result=h.get("Result", ""),
            is_capture=int(b0.is_capture(mv)), gives_check=int(b0.gives_check(mv)),
            played_is_best=int(best_mv == mv) if best_mv else 0,
            best_san=b0.san(best_mv) if best_mv else "",
            eval_before_white=cp0, eval_after_white=cp1, mate_before_white=m0 if m0 is not None else "",
            mate_after_white=m1 if m1 is not None else "",
            loss_cp=round(loss_cp, 2), loss_wp=round(loss_wp, 3), loss_material=loss_mat,
            material_delta_mover=sign * (mat1 - mat0),
            label_cp=label_cp, label_wp=label_wp, cause=cause, explanation=text,
            pv_after_san=san_line(b1, pv1, cfg["pv_plies"]),
        )
        if ev2:
            c0b, c1b = max(-clip, min(clip, sign * ev2[i - 1][0])), max(-clip, min(clip, sign * ev2[i][0]))
            row["loss_cp_d2"] = round(max(0.0, c0b - c1b), 2)
        # Lichess server annotations present in the PGN (optional comparison)
        ev = node.eval()
        row["lichess_eval_after_white"] = ev.white().score(mate_score=cfg["mate_cp"]) if ev else ""
        lab = ""
        for nag in node.nags:
            lab = NAG_LABEL.get(nag, lab)
        row["lichess_label"] = lab if ev else ""
        row["lichess_analysed"] = int(ev is not None)
        rows.append(row)
    return rows


def iter_games(pgn_arg, min_plies, max_games):
    paths = sorted(glob.glob(os.path.join(pgn_arg, "*.pgn"))) if os.path.isdir(pgn_arg) else [pgn_arg]
    n = 0
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            while True:
                g = chess.pgn.read_game(f)
                if g is None:
                    break
                if sum(1 for _ in g.mainline_moves()) < min_plies:
                    continue
                n += 1
                yield p, g
                if max_games and n >= max_games:
                    return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pgn", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--config", default="config.json")
    ap.add_argument("--max-games", type=int, default=0)
    ap.add_argument("--min-plies", type=int, default=20)
    ap.add_argument("--determinism-check", type=int, default=0,
                    help="re-analyse the first N games and compare outputs")
    a = ap.parse_args()
    cfg = json.load(open(a.config))
    os.makedirs(a.out, exist_ok=True)

    engine = chess.engine.SimpleEngine.popen_uci(cfg["engine_path"])
    engine.configure({"Threads": cfg["threads"], "Hash": cfg["hash_mb"]})
    all_rows, times, inputs, first_rows = [], [], set(), []
    for k, (path, game) in enumerate(iter_games(a.pgn, a.min_plies, a.max_games), start=1):
        inputs.add(path)
        gid = f"G{k:04d}"
        t0 = time.perf_counter()
        rows = analyse_game(engine, game, gid, cfg)
        times.append(time.perf_counter() - t0)
        all_rows.extend(rows)
        if k <= a.determinism_check:
            first_rows.append((gid, game, rows))
        print(f"{gid}: {len(rows)} plies in {times[-1]:.1f}s", flush=True)

    det = None
    if a.determinism_check:
        same = 0
        for gid, game, rows in first_rows:
            again = analyse_game(engine, game, gid, cfg)
            key = lambda rs: [(r["ply"], r["eval_after_white"], r["label_wp"], r["explanation"]) for r in rs]
            same += int(key(rows) == key(again))
        det = {"games_checked": len(first_rows), "identical": same}
    engine_name = engine.id.get("name", "unknown")
    engine.quit()

    out_csv = os.path.join(a.out, "per_ply.csv")
    cols = list(all_rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(all_rows)
    manifest = dict(
        engine=engine_name, config=cfg, python=platform.python_version(),
        python_chess=chess.__version__, games=len(times), plies=len(all_rows),
        mean_seconds_per_game=sum(times) / len(times), median_seconds_per_game=sorted(times)[len(times) // 2],
        input_files={p: sha256(p) for p in sorted(inputs)}, per_ply_sha256=sha256(out_csv),
        determinism_check=det, hardware=platform.processor() or platform.machine(), os=platform.platform(),
    )
    json.dump(manifest, open(os.path.join(a.out, "run_manifest.json"), "w"), indent=2)
    print("done:", out_csv)


if __name__ == "__main__":
    main()
