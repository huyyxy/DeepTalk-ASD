import { test } from "node:test";
import assert from "node:assert/strict";
import { SpeakerHandoff } from "../src/handoff.js";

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
