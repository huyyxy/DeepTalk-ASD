import { test } from "node:test";
import assert from "node:assert/strict";
import { SpeakerHandoff } from "../src/handoff.js";

function checkSequence(steps) {
  const turn = new SpeakerHandoff();
  steps.forEach(([scores, expected], i) => {
    turn.select(new Map(scores), 1 + i * 0.12);
    assert.equal(turn.primary, expected, `check ${i + 1}, scores ${JSON.stringify(scores)}`);
  });
}

test("a pause keeps the primary, breaks a weak challenge and expires the turn", () => {
  const turn = new SpeakerHandoff();
  for (let i = 1; i <= 7; i++) turn.observe(0.9, i * 0.032);
  assert.equal(turn.confirmed, true);
  turn.select(new Map([[1, 1], [2, 0.2]]));
  const weak = new Map([[1, 0.1], [2, 0.7]]);
  turn.select(weak);
  turn.observe(0.1, 0.256);
  assert.equal(turn.primary, 1);
  turn.observe(0.8, 0.288);
  turn.select(weak);
  assert.equal(turn.primary, 1);
  turn.select(weak);
  assert.equal(turn.primary, 2);
  turn.select(new Map([[1, 1], [2, 0.1]]));
  assert.equal(turn.primary, 1);
  turn.observe(0, 0.512);
  assert.equal(turn.primary, 1);
  turn.observe(0, 0.544);
  assert.equal(turn.primary, null);
  assert.equal(turn.confirmed, false);
});

test("only the first check of a turn accepts any positive score", () => {
  checkSequence([
    [[[7, 0.01]], 7], [[[7, -1]], 7], [[], 7], [[[7, 0]], null],
    [[[7, 0.01]], null], [[[7, 0.5]], null], [[[8, 0.5]], null],
    [[[8, 0.5]], 8], [[], 8], [[], 8], [[], null], [[[7, 0.75]], 7],
  ]);
  for (const scores of [[], [[7, 0]], [[7, -1]], [[7, NaN]], [[7, Infinity]]]) {
    checkSequence([[scores, null], [[[7, 0.01]], null]]);
  }
  const turn = new SpeakerHandoff();
  turn.select(new Map([[1, 0.1]]), 1);
  turn.select(new Map([[2, 0.1]]), 2);
  assert.equal(turn.primary, null);
  turn.reset();
  turn.select(new Map([[2, 0.1]]), 3);
  assert.equal(turn.primary, 2);
});

test("a clear lead can switch below entry but the challenger must exceed 0.2", () => {
  checkSequence([
    [[[1, 1]], 1],
    [[[1, -1], [2, 0.2]], 1],
    [[[1, -1], [2, 0.2]], 1],
    [[[1, -0.5], [2, 0.3]], 2],
    [[[1, 0.25], [2, -0.5]], 1],
  ]);
});

test("a weak challenge on exit does not count as first entry", () => {
  checkSequence([
    [[[1, 1]], 1], [[], 1], [[], 1], [[[2, 0.3]], null],
    [[[2, 0.5]], null], [[[2, 0.5]], 2],
  ]);
});

test("the same challenger needs two consecutive leads below 0.75", () => {
  for (const [current, challenger] of [[-0.3, 0.25], [0.4, 0.9], [0.55, 1.05], [0.55, 1.29]]) {
    const scores = [[1, current], [2, challenger]];
    checkSequence([[[[1, 1]], 1], [scores, 1], [scores, 2]]);
  }
  checkSequence([
    [[[1, 1]], 1],
    [[[1, 0.3], [2, 0.9]], 1],
    [[[1, 0.3], [3, 0.9]], 1],
    [[[3, 0.9], [1, 0.9]], 1],
    [[[1, 0.3], [3, 0.9]], 1],
    [[[1, 0.3], [3, 0.79]], 1],
    [[[1, 0.3], [3, 0.79]], 1],
  ]);
});

test("weak positives retain the primary and handoff takes priority on miss three", () => {
  checkSequence([
    [[[1, 1]], 1], [[], 1], [[], 1], [[[1, 0.01]], 1],
    [[[1, 0.01]], 1], [[[1, 0.01]], 1], [[[1, 0.01]], 1],
    [[[1, NaN]], 1], [[[1, Infinity]], 1], [[[1, 0]], null],
    [[[1, 1]], 1], [[], 1],
    [[[1, 0], [2, 0.5]], 1], [[[1, 0], [2, 0.5]], 2],
    [[], 2], [[], 2], [[[1, 0.6]], null], [[[1, 0.6]], 1],
  ]);
});

test("recovery and pauses break misses, stalled scoring expires", () => {
  const turn = new SpeakerHandoff();
  turn.select(new Map([[7, 1]]), 1);
  [[], [], [[7, 0.4]], [], []].forEach((scores, i) =>
    turn.select(new Map(scores), 1.12 + i * 0.12));
  turn.observe(0, 1.7);
  turn.select(new Map([[7, -1]]), 1.8);
  assert.equal(turn.primary, 7);
  turn.expire(2.7);
  assert.equal(turn.primary, null);
  turn.select(new Map([[7, 0.6]]), 2.8);
  assert.equal(turn.primary, null);
});
