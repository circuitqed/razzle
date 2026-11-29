import { describe, it, expect } from 'vitest';
import { search } from '../mcts';
import type { Evaluator } from '../evaluator';
import { newGame, type EngineState } from '../state';
import { getLegalMoves } from '../moves';
import { NUM_ACTIONS } from '../bitboard';

/** Uniform priors except one favoured move; value 0 everywhere. */
function favouring(move: number): Evaluator {
  return {
    async evaluate(state: EngineState) {
      const policy = new Float32Array(NUM_ACTIONS);
      for (const m of getLegalMoves(state)) if (m >= 0) policy[m] = 0.01;
      policy[move] = 0.9;
      return { policy, value: 0 };
    },
  };
}

describe('low-sim search follows the network', () => {
  // Levels 1-7 search 1-32 sims. The first simulation used to see zero root
  // visits (no exploration term), ignore the priors and take the first legal
  // move, so 1-4 sim levels played the lowest-numbered move every turn.
  const legal = getLegalMoves(newGame()).filter((m) => m >= 0);
  const favourite = legal[legal.length - 1]; // last in move order, never the default

  for (const sims of [1, 2, 4, 8]) {
    it(`plays the top-prior move at ${sims} sims`, async () => {
      const res = await search(newGame(), favouring(favourite), { numSimulations: sims });
      expect(res.bestMove).toBe(favourite);
    });
  }
});

describe('opening variety', () => {
  const legal = getLegalMoves(newGame()).filter((m) => m >= 0);
  // Three good moves (0.3 each) and the rest poor.
  const good = legal.slice(0, 3);
  const net: Evaluator = {
    async evaluate(state: EngineState) {
      const policy = new Float32Array(NUM_ACTIONS);
      for (const m of getLegalMoves(state)) if (m >= 0) policy[m] = 0.001;
      if (state.ply === 0) for (const m of good) policy[m] = 0.3;
      return { policy, value: 0 };
    },
  };

  for (const sims of [1, 64]) {
    it(`at ${sims} sims picks only near-best moves, the same for the same seed`, async () => {
      const seen = new Set<number>();
      for (let seed = 1; seed <= 40; seed++) {
        const a = await search(newGame(), net, { numSimulations: sims, varietySeed: seed });
        const b = await search(newGame(), net, { numSimulations: sims, varietySeed: seed });
        expect(a.bestMove).toBe(b.bestMove);
        expect(good).toContain(a.bestMove);
        seen.add(a.bestMove);
      }
      expect(seen.size).toBeGreaterThan(1);
    }, 60_000);
  }

  it('is off by default', async () => {
    const moves = new Set<number>();
    for (let i = 0; i < 5; i++) moves.add((await search(newGame(), net, { numSimulations: 64 })).bestMove);
    expect(moves.size).toBe(1);
  });
});
