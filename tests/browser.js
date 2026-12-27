import { chromium } from "playwright";
import { context } from "esbuild";
import assert from "node:assert/strict";
const server = await context({});
const { port } = await server.serve({ servedir: "dist", host: "127.0.0.1" });
const browser = await chromium.launch();
try {
  const page = await browser.newPage();
  const errors = [];
  page.on("pageerror", (e) => {
    console.error(e);
    errors.push(e.message);
  });
  await page.goto("http://127.0.0.1:" + port);
  page.setDefaultTimeout(15000);
  await page.waitForSelector("nav button");
  await page.click("#scene");
  await page.click("#reset");
  await Promise.all([page.waitForEvent("download"), page.click("#all")]);
  if (!process.env.SKIP_MODEL) {
    const probe = await browser.newPage();
    probe.on("pageerror", (e) => errors.push(e.message));
    await probe.goto(page.url());
    await probe.waitForSelector("nav button");
    await probe.setInputFiles("#files", [
      "sample_image.png",
      "sample_image.png",
    ]);
    await probe.getByText(/2 photographs/).waitFor({ timeout: 20000 });
    assert.match(await probe.textContent("#state"), /0 errors/);
    assert.equal(await probe.locator("nav button").count(), 2);
    await probe.setInputFiles("#load", "examples/snow.json");
    await probe.getByText("Loaded saved detections").waitFor();
    await Promise.all([probe.waitForEvent("download"), probe.click("#data")]);
    await probe.close();
  }
  await page.evaluate(() => window.scrollTo(0, 0));
  if (process.env.CAPTURE) await page.screenshot({ path: "preview.png" });
  await page.setViewportSize({ width: 390, height: 844 });
  assert(
    await page.evaluate(
      () => document.documentElement.scrollWidth <= innerWidth,
    ),
  );
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
  await server.dispose();
}
