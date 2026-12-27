export function crop(image, c, limit = Infinity) {
  const canvas = document.createElement("canvas"),
    scale = Math.min(1, limit / Math.max(c.w, c.h));
  canvas.width = Math.max(1, c.w * scale);
  canvas.height = Math.max(1, c.h * scale);
  canvas
    .getContext("2d")
    .drawImage(image, c.x, c.y, c.w, c.h, 0, 0, canvas.width, canvas.height);
  return canvas;
}
export function show(canvas, image, c, boxes, subjects, guides) {
  const ctx = canvas.getContext("2d"),
    unit = image.width / 850;
  canvas.width = image.width;
  canvas.height = image.height;
  ctx.drawImage(image, 0, 0);
  ctx.fillStyle = "#080807aa";
  ctx.beginPath();
  ctx.rect(0, 0, image.width, image.height);
  ctx.rect(c.x, c.y, c.w, c.h);
  ctx.fill("evenodd");
  ctx.strokeStyle = "white";
  ctx.lineWidth = unit * 2;
  ctx.strokeRect(c.x, c.y, c.w, c.h);
  if (!guides) return;
  ctx.strokeStyle = "#ffffff99";
  ctx.lineWidth = unit;
  for (const t of [1 / 3, 2 / 3]) {
    ctx.strokeRect(c.x + c.w * t, c.y, 0, c.h);
    ctx.strokeRect(c.x, c.y + c.h * t, c.w, 0);
  }
  ctx.font = "bold " + unit * 13 + "px monospace";
  for (const b of boxes) {
    ctx.strokeStyle = ctx.fillStyle = subjects.includes(b) ? "#ff9127" : "#ddd";
    ctx.strokeRect(b.x, b.y, b.w, b.h);
    ctx.fillText(b.label, b.x, Math.max(b.y - 5 * unit, 14 * unit));
  }
}
