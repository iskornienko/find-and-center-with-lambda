import assert from "node:assert/strict";
import { compose } from "../src/crop.js";
const box = { x: 0, y: 10, w: 25, h: 50, label: "person" };
const input = {
  width: 180,
  height: 100,
  boxes: [box, { ...box, x: 15, label: "skis" }],
};
assert.equal(compose(input).retained.grouped, 100);
assert.equal(compose(input).retained.center, 0);
assert.deepEqual(
  compose({ ...input, boxes: [] }).variants.adjusted,
  compose(input).variants.center,
);
assert.throws(() => compose({ ...input, boxes: [{ ...box, x: NaN }] }));
for (const ratio of [1, 9 / 16, 16 / 9, 4 / 5, 3 / 2])
  for (let x = 0; x < 180; x++) {
    const { variants } = compose({ ...input, ratio, point: [x, 100 - x] });
    for (const c of Object.values(variants))
      assert(c.x >= 0 && c.y >= 0 && c.x + c.w <= 180 && c.y + c.h <= 100);
  }
import { handler } from "../src/lambda.js";
assert.deepEqual(await handler(input), compose(input));
