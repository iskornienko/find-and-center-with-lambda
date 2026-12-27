import { compose } from "../src/crop.js";
import snow from "./snow.json" with { type: "json" };
const cases = {
  slope: snow,
  missing: [],
  sideline: [
    { x: 0, y: 220, w: 280, h: 310, label: "person" },
    { x: 400, y: 390, w: 45, h: 45, label: "sports ball" },
  ],
  crowd: [
    { x: 80, y: 100, w: 600, h: 700, label: "person" },
    { x: 650, y: 100, w: 530, h: 690, label: "person" },
  ],
};
for (const [name, boxes] of Object.entries(cases))
  console.log(
    name,
    compose({ width: 1290, height: 960, ratio: 9 / 16, boxes }).retained,
  );
