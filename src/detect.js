import { FilesetResolver, ObjectDetector } from "@mediapipe/tasks-vision";
let model;
export async function detect(image) {
  const files = await FilesetResolver.forVisionTasks(
    new URL("wasm", document.baseURI).href,
  );
  model ??= await ObjectDetector.createFromOptions(files, {
    baseOptions: {
      modelAssetPath: new URL("model.tflite", document.baseURI).href,
    },
    scoreThreshold: 0.25,
    maxResults: 30,
  });
  return model
    .detect(image)
    .detections.map(({ boundingBox: b, categories: [c] }) => ({
      label: c.categoryName,
      score: c.score,
      x: b.originX,
      y: b.originY,
      w: b.width,
      h: b.height,
    }));
}
