import { describe, it, expect } from 'vitest';
import { search } from '../mcts';
import type { Evaluator } from '../evaluator';
import { newGame, applyMove, copyState, isTerminal, type EngineState } from '../state';
import { getLegalMoves } from '../moves';
import { NUM_ACTIONS, END_TURN_ACTION } from '../bitboard';

// The AI must never hang. Search is deterministic and bounded: a fixed number
// of simulations, each a descent through a finite tree, plus pass quiescence
// capped at passQuiescenceMaxDepth. These tests play whole games the way the
// app does (search, apply, repeat until the turn passes) with adversarial
// networks, and check that every search returns a legal move within a fixed
// evaluation budget, every AI turn ends, and every game ends.
//
// KB_FUZZ_GAMES=200 runs a longer soak.

const GAMES = Number(process.env.KB_FUZZ_GAMES ?? 6);
/** useGame gives up on a turn after this many sub-moves. */
const MAX_AI_MOVES = 10;

function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A network with random (seeded) priors and values: stresses every branch. */
function chaoticNet(seed: number, counter: { evals: number }): Evaluator {
  const r = rng(seed);
  return {
    async evaluate(state: EngineState) {
      counter.evals++;
      const policy = new Float32Array(NUM_ACTIONS);
      for (const m of getLegalMoves(state)) policy[m === -1 ? END_TURN_ACTION : m] = r() ** 4;
      return { policy, value: r() * 2 - 1 };
    },
  };
}

/** Prefers passing: drives the longest pass chains the rules allow. */
function passHappyNet(counter: { evals: number }): Evaluator {
  return {
    async evaluate(state: EngineState) {
      counter.evals++;
      const policy = new Float32Array(NUM_ACTIONS);
      for (const m of getLegalMoves(state)) policy[m === -1 ? END_TURN_ACTION : m] = m === -1 ? 0.001 : 1;
      return { policy, value: state.hasPassed ? 0.9 : -0.1 };
    },
  };
}

// Phone ladder settings that differ in kind: 1 sim, small, batched sizes.
const SIMS = [1, 4, 16, 45, 128];

async function playOut(net: Evaluator, sims: number, counter: { evals: number }) {
  const state = newGame();
  let longestTurn = 0;
  let worstEvalsPerSearch = 0;
  while (!isTerminal(state)) {
    const player = state.currentPlayer;
    let subMoves = 0;
    while (!isTerminal(state) && state.currentPlayer === player) {
      const legal = getLegalMoves(state);
      expect(legal.length, `no legal moves at ply ${state.ply}`).toBeGreaterThan(0);
      const before = counter.evals;
      const res = await search(copyState(state), net, { numSimulations: sims });
      worstEvalsPerSearch = Math.max(worstEvalsPerSearch, counter.evals - before);
      expect(legal).toContain(res.bestMove);
      applyMove(state, res.bestMove);
      subMoves++;
    }
    longestTurn = Math.max(longestTurn, subMoves);
    expect(subMoves).toBeLessThanOrEqual(MAX_AI_MOVES);
  }
  return { plies: state.ply, longestTurn, worstEvalsPerSearch };
}

describe('the AI always finishes its move', () => {
  for (const sims of SIMS) {
    it(`games at ${sims} sims end, every search legal and bounded`, async () => {
      for (let g = 0; g < GAMES; g++) {
        const counter = { evals: 0 };
        const net = g % 3 === 2 ? passHappyNet(counter) : chaoticNet(1000 * sims + g, counter);
        const { plies, longestTurn, worstEvalsPerSearch } = await playOut(net, sims, counter);
        expect(plies).toBeLessThanOrEqual(202);
        expect(longestTurn).toBeLessThanOrEqual(MAX_AI_MOVES);
        // Quiescence adds evals beyond the sims; it must stay a small multiple.
        expect(worstEvalsPerSearch).toBeLessThanOrEqual(sims * 8 + 200);
      }
    }, 300_000);
  }
});
