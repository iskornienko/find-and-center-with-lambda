import { compose } from "./crop.js";
import { validate } from "./group.js";
import { crop, show } from "./render.js";
import { detect } from "./detect.js";
import { zipSync, strToU8 } from "fflate";
import snow from "../examples/snow.json";
const $ = (q) => document.querySelector(q),
  scene = $("#scene"),
  items = [],
  status = (t) => ($("#state").textContent = t);
let active;
const decision = (item) => {
  const { width, height } = item.image;
  const result = compose({
    ...item,
    width,
    height,
    ratio: Number($("#ratio").value),
  });
  return {
    ...result,
    file: item.name,
    source: item.source,
    selected: item.mode,
    crop: result.variants[item.mode],
  };
};
function paint() {
  const r = decision(active);
  show(
    scene,
    active.image,
    r.crop,
    r.detections,
    r.subjects,
    $("#guides").checked,
  );
  $("#dimensions").textContent = r.crop.w + " × " + r.crop.h + " px";
  $("#why").textContent =
    (r.selected === "center"
      ? "Centered on the image."
      : r.selected === "single"
        ? "Framed the lead subject alone."
        : active.point || active.zoom !== 1
          ? "Manual framing."
          : r.reason) +
    " " +
    (r.retained[r.selected] < 100 && r.subjects.length
      ? "Some subject area is cut."
      : "");
  $("#compare").replaceChildren();
  for (const mode of ["grouped", "single", "center"]) {
    const b = document.createElement("button");
    b.append(
      crop(active.image, r.variants[mode], 180),
      mode + " " + (r.retained[mode] === null ? "—" : r.retained[mode] + "%"),
    );
    b.setAttribute("aria-current", r.selected === mode);
    b.onclick = () => {
      reset();
      active.mode = mode;
      paint();
    };
    $("#compare").append(b);
  }
}
function select(item) {
  active = item;
  $("#name").textContent = item.name + " / " + item.source;
  $("#subject").replaceChildren(
    new Option("Auto", "-1"),
    ...item.boxes.map(
      (b, i) =>
        new Option(
          i +
            1 +
            " · " +
            b.label +
            " " +
            Math.round((b.score ?? 1) * 100) +
            "%",
          i,
        ),
    ),
  );
  $("#subject").value = item.index;
  $("#zoom").value = item.zoom * 100;
  items.forEach((x) => x.button.setAttribute("aria-current", x === item));
  paint();
}
function add(image, name, boxes, source) {
  const button = document.createElement("button");
  const item = {
    name,
    image,
    boxes,
    source,
    button,
    index: -1,
    mode: "adjusted",
    zoom: 1,
  };
  button.append(
    crop(image, { x: 0, y: 0, w: image.width, h: image.height }, 190),
    name,
  );
  button.onclick = () => select(item);
  items.push(item);
  $("nav").append(button);
  select(item);
}
function reset() {
  active.mode = "adjusted";
  active.point = null;
  active.zoom = 1;
  $("#zoom").value = 100;
}
$("#ratio").onchange = $("#guides").onchange = paint;
$("#subject").onchange = (e) => {
  active.index = Number(e.target.value);
  reset();
  paint();
};
$("#reset").onclick = () => {
  reset();
  active.index = -1;
  select(active);
};
$("#zoom").oninput = (e) => {
  active.mode = "adjusted";
  active.zoom = e.target.value / 100;
  paint();
};
function move(e) {
  const scale = Math.min(
    scene.clientWidth / scene.width,
    scene.clientHeight / scene.height,
  );
  active.point = [
    (e.offsetX - scene.clientWidth / 2) / scale + scene.width / 2,
    (e.offsetY - scene.clientHeight / 2) / scale + scene.height / 2,
  ];
  active.mode = "adjusted";
  paint();
}
scene.onpointerdown = move;
scene.onpointermove = (e) => {
  if (e.buttons) move(e);
};
$("#load").onchange = async (e) => {
  const item = active;
  try {
    const data = JSON.parse(await e.target.files[0].text());
    item.boxes = validate(
      data.detections ?? data,
      item.image.width,
      item.image.height,
    );
    item.source = "Saved boxes";
    item.index = -1;
    select(item);
    reset();
    paint();
    status("Loaded saved detections");
  } catch (err) {
    status(err.message);
  }
  e.target.value = "";
};
$("#files").onchange = async (e) => {
  const files = [...e.target.files];
  if (!files.length) return;
  if (items[0]?.source === "Example" || items[0]?.example) {
    items.shift().button.remove();
  }
  let failures = 0;
  for (const file of files) {
    status("Developing " + file.name + "…");
    try {
      const image = await createImageBitmap(file);
      let boxes = [],
        source = "EfficientDet";
      try {
        boxes = validate(await detect(image), image.width, image.height);
      } catch (err) {
        console.warn(err);
        source = "Detector unavailable · manual";
        failures++;
      }
      add(image, file.name, boxes, source);
    } catch (err) {
      console.warn(err);
      failures++;
    }
  }
  status(
    items.length +
      " photographs · " +
      failures +
      " errors · ratio applies to all",
  );
  e.target.value = "";
};
function save(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
const jpeg = (item) =>
  new Promise((resolve) =>
    crop(item.image, decision(item).crop).toBlob(resolve, "image/jpeg", 0.95),
  );
$("#save").onclick = async () => save(await jpeg(active), "crop.jpg");
$("#data").onclick = () =>
  save(new Blob([JSON.stringify(decision(active), null, 2)]), "decision.json");
$("#all").onclick = async () => {
  const files = {};
  for (const [i, item] of items.entries())
    files[i + 1 + ".jpg"] = new Uint8Array(
      await (await jpeg(item)).arrayBuffer(),
    );
  files["decisions.json"] = strToU8(
    JSON.stringify(items.map(decision), null, 2),
  );
  save(new Blob([zipSync(files, { level: 0 })]), "contact-sheet.zip");
};
const example = await createImageBitmap(
  await (await fetch("sample.png")).blob(),
  31,
  132,
  1290,
  960,
);
add(example, "Slope 01", snow, "Example");
active.example = true;
status("Saved detections · ratio applies to all");
$("#files").disabled = false;
