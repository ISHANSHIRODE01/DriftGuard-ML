import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "chrome" });
try {
  for (const width of [1440, 375]) {
    const p = await browser.newPage({ viewport: { width, height: 900 } });
    p.setDefaultTimeout(10000);
    const t = Date.now();
    await p.goto("http://127.0.0.1:3000/?guest=1", {
      waitUntil: "domcontentloaded",
    });
    await p.waitForSelector("article [_echarts_instance_] svg");
    const chart = Date.now() - t;
    let release;
    const gate = new Promise((resolve) => {
      release = resolve;
    });
    await p.route("**/api/snapshot", async (route) => {
      await gate;
      await route.continue();
    });
    const intercepted = p.waitForRequest("**/api/snapshot");
    await p.getByRole("button", { name: "Refresh monitoring" }).click();
    await intercepted;
    const timings = [];
    for (const name of [
      "Predict",
      "Compare CSVs",
      "Models",
      "Live",
      "Overview",
    ]) {
      const ms = await p.evaluate(async (name) => {
        const button = Array.from(document.querySelectorAll("nav button")).find(
          (b) => b.textContent === name,
        );
        const t = performance.now();
        button.click();
        await new Promise((resolve) =>
          requestAnimationFrame(() => requestAnimationFrame(resolve)),
        );
        return Math.round(performance.now() - t);
      }, name);
      assert.equal(await p.locator("nav [aria-current]").innerText(), name);
      timings.push(ms);
    }
    const done = p.waitForResponse("**/api/snapshot");
    release();
    assert.ok((await done).ok());
    await p.waitForSelector("article [_echarts_instance_] svg");
    console.log({ width, chartReadyMs: chart, navTwoFramesMs: timings });
    await p.close();
  }
} finally {
  await browser.close();
}
