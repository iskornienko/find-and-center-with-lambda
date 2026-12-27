# Find & Center

Frame a rider and their equipment together, compare other crops and export a contact sheet’s worth of JPEGs.

**[▶ Open the crop studio](https://iskornienko.github.io/find-and-center-with-lambda/)** · [Still preview](preview.png)

[![A snowboard photograph reframed across aspect ratios and compared with a centered crop.](preview.gif)](https://iskornienko.github.io/find-and-center-with-lambda/)

> **Just for fun** · I created this repo on October 21, 2018, before I used generative AI. I gave it a quick AI-assisted cleanup for fun, without checking whether the idea is still relevant or useful. Treat it as a playground.

Try the snowboard example. Switch to 9∶16, compare group, single and center previews, then drag the frame. Add several photos to run detection locally. The aspect ratio applies to the collection. Focus, zoom and manual framing stay with each image.

## Run locally

Use Node 22.12+ and npm. From the repository root run

```sh
npm ci
npm start
```

Open [localhost on port 4173](http://127.0.0.1:4173).

### Follow a decision

1. [Detection](src/detect.js) runs EfficientDet Lite0 with MediaPipe in the browser. The first build downloads [the pinned model](model.js) and verifies its SHA-256. The example uses hand-labelled [boxes](examples/snow.json). For manual operation or saved detections without a model download, run `SKIP_MODEL=1 npm start`.
2. [Grouping](src/group.js) ranks area × confidence with a 5× person preference. Nearby people and sports gear join the anchor when the gap between boxes is below 55% of its longest side. Select a different anchor to override the ranking.
3. [Geometry](src/crop.js) fits the group with 35% extra space, clamps to the image and compares with a single-subject crop and the largest centered rectangle. The reported percentage is the unweighted mean fraction of each selected box retained. Overlapping boxes count individually.
4. [Rendering](src/render.js) draws the overlays separately from exported pixels. ZIPs contain numbered JPEGs and ordered decisions with source dimensions, detections, selected subjects, candidate frames, retention and final crop. Pixel coordinates start at the top left. Load a decision JSON or a list of `{x,y,w,h,label,score}` boxes for the same oriented image.

### Reproduce the evaluation

Run `node examples/evaluate.js` to compare 9∶16 frames on four saved layouts. Import `compose({width,height,boxes,ratio})` for a Node service or Lambda handler. For direct Lambda invocation, deploy the src folder with package.json and select src/lambda.handler. Pass the same object as the event. This optional adapter returns geometry only. No AWS account is required for the studio.

| Layout | Group | Single | Center |
|---|---:|---:|---:|
| Snowboard | 100% | 97% | 100% |
| Sideline ball | 100% | 50% | 50% |
| Wide crowd | 50% | 45% | 50% |
| No detection | — | — | — |

These are geometry checks on labelled and synthetic cases. They do not measure model accuracy or artistic preference. A tight vertical frame cannot cover the crowd. A distant ball may be missed. No boxes gives a centered fallback. Large batches retain decoded images in browser memory. JPEG exports omit EXIF.

## Verify and publish

```sh
npx playwright install chromium
npm test
```

The suite builds `dist/`, checks core behavior and runs Chromium against the built application. Use `CAPTURE=1 npm test` to refresh the still preview. Pull requests run verification. The published demo uses the static build on `gh-pages`. To switch to automatic deployment on default-branch updates, select GitHub Actions as the Pages source and run the experience workflow.

[Earlier implementation · Python Lambda handler and vendor snapshot](https://github.com/iskornienko/find-and-center-with-lambda/tree/04567c5f6259921b40af3d6cc2266baca316d149) · Original code is covered by [MIT](LICENSE). The original photo is included for demonstration. Model and MediaPipe assets retain their upstream terms.
