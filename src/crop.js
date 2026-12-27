import { group, validate } from "./group.js";
const clamp = (x, max) => Math.max(0, Math.min(x, max));
function frame(W, H, ratio, cx, cy, height) {
  const h = Math.min(H, W / ratio, height),
    w = h * ratio;
  return {
    x: Math.round(clamp(cx - w / 2, W - w)),
    y: Math.round(clamp(cy - h / 2, H - h)),
    w: Math.max(1, Math.round(w)),
    h: Math.max(1, Math.round(h)),
  };
}
export function coverage(c, b) {
  const span = (x, w, y, v) =>
    Math.max(0, Math.min(x + w, y + v) - Math.max(x, y));
  return (span(c.x, c.w, b.x, b.w) * span(c.y, c.h, b.y, b.h)) / (b.w * b.h);
}
export function compose({
  width: W,
  height: H,
  boxes,
  ratio = 4 / 5,
  index = -1,
  zoom = 1,
  point,
}) {
  if (![W, H, ratio, zoom].every((x) => Number.isFinite(x) && x > 0))
    throw Error("Invalid frame");
  const detections = validate(boxes, W, H),
    subjects = group(detections, index);
  const center = frame(W, H, ratio, W / 2, H / 2, Infinity);
  function around(list) {
    if (!list.length) return center;
    const left = Math.min(...list.map((b) => b.x)),
      top = Math.min(...list.map((b) => b.y));
    const right = Math.max(...list.map((b) => b.x + b.w)),
      bottom = Math.max(...list.map((b) => b.y + b.h));
    const height = Math.max((right - left) / ratio, bottom - top) * 1.35;
    return frame(W, H, ratio, (left + right) / 2, (top + bottom) / 2, height);
  }
  const single = around(subjects.slice(0, 1)),
    grouped = around(subjects);
  const target = point || [
    grouped.x + grouped.w / 2,
    grouped.y + grouped.h / 2,
  ];
  const adjusted = frame(W, H, ratio, ...target, grouped.h / zoom);
  const variants = { adjusted, grouped, single, center };
  const retained = Object.fromEntries(
    Object.entries(variants).map(([name, c]) => [
      name,
      subjects.length
        ? Math.round(
            (100 * subjects.reduce((sum, b) => sum + coverage(c, b), 0)) /
              subjects.length,
          )
        : null,
    ]),
  );
  const reason = subjects.length
    ? "Framed " +
      subjects.map((b) => b.label).join(" + ") +
      ". Nearby athletes and gear within 55% of the lead subject’s longest side are included. Target margin: 17.5% per side."
    : "No subject found. Using the largest centered frame.";
  return {
    width: W,
    height: H,
    ratio,
    detections,
    subjects,
    variants,
    retained,
    reason,
  };
}
