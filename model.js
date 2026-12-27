import { mkdir, writeFile, readFile } from "node:fs/promises";
import { createHash } from "node:crypto";
const url =
  "https://storage.googleapis.com/mediapipe-models/object_detector/efficientdet_lite0/int8/1/efficientdet_lite0.tflite";
const path = ".cache/model.tflite";
await mkdir(".cache", { recursive: true });
const bytes = await readFile(path).catch(
  async () => new Uint8Array(await (await fetch(url)).arrayBuffer()),
);
if (
  createHash("sha256").update(bytes).digest("hex") !==
  "0720bf247bd76e6594ea28fa9c6f7c5242be774818997dbbeffc4da460c723bb"
)
  throw Error("Unexpected model bytes. Check network and .cache/model.tflite");
await writeFile(path, bytes);
