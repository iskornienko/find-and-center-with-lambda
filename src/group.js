const gear = new Set([
  "skis",
  "snowboard",
  "bicycle",
  "surfboard",
  "skateboard",
  "tennis racket",
  "sports ball",
  "baseball bat",
  "baseball glove",
  "frisbee",
  "kite",
  "horse",
  "motorcycle",
]);
export function validate(boxes, width, height) {
  if (!Array.isArray(boxes) || boxes.length > 100)
    throw Error("Expected an array of up to 100 boxes");
  return boxes.map(({ x, y, w, h, label, score = 1 }) => {
    if (
      ![x, y, w, h, score].every(Number.isFinite) ||
      w <= 0 ||
      h <= 0 ||
      x >= width ||
      y >= height ||
      x + w <= 0 ||
      y + h <= 0 ||
      typeof label !== "string" ||
      !label.trim() ||
      score < 0 ||
      score > 1
    )
      throw Error("Invalid detection");
    const left = Math.max(x, 0),
      top = Math.max(y, 0);
    return {
      x: left,
      y: top,
      w: Math.min(width, x + w) - left,
      h: Math.min(height, y + h) - top,
      label,
      score,
    };
  });
}
export function group(boxes, index) {
  const weight = (b) => b.score * b.w * b.h * (b.label === "person" ? 5 : 1);
  const anchor =
    boxes[index] || [...boxes].sort((a, b) => weight(b) - weight(a))[0];
  if (!anchor) return [];
  const related = boxes.filter((b) => {
    if (b === anchor || !(gear.has(b.label) || b.label === "person"))
      return false;
    const dx = Math.max(0, b.x - anchor.x - anchor.w, anchor.x - b.x - b.w);
    const dy = Math.max(0, b.y - anchor.y - anchor.h, anchor.y - b.y - b.h);
    return Math.hypot(dx, dy) < Math.max(anchor.w, anchor.h) * 0.55;
  });
  return [anchor, ...related];
}
