import { chromium } from "playwright-core";
import assert from "node:assert/strict";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const p = await browser.newPage({ viewport: { width: 1440, height: 960 } });
  p.setDefaultTimeout(8000);
  const errors = [];
  p.on("pageerror", (e) => errors.push(e.message));
  const click = (name) =>
    p.getByRole("button", { name, exact: true }).first().click();
  await p.goto("http://127.0.0.1:3000/?guest=1");
  await p.getByText("Performance over time").waitFor();
  await p.waitForSelector("article [_echarts_instance_] svg");
  await p.waitForFunction(
    () =>
      document.querySelectorAll("article [_echarts_instance_] svg path")
        .length > 10,
  );
  if (process.env.SCREENSHOTS)
    await p.screenshot({ path: "../.local/console.png" });
  await click("Predict");
  await click("Midday");
  await click("Run prediction");
  await p.waitForSelector(".ring");
  const prediction = await p.locator(".ring").innerText();
  await click("Dark");
  assert.equal(await p.locator(".ring").innerText(), prediction);
  await click("Compare CSVs");
  await click("Try sample data");
  await click("Compare datasets");
  await p.getByText(/inputs shifted/).waitFor();
  await p.waitForSelector("article [_echarts_instance_] svg");
  for (const type of ["JSON", "HTML"]) {
    const download = p.waitForEvent("download");
    await click("Download " + type);
    assert.equal(await (await download).failure(), null);
  }
  await click("+ New project");
  await p.getByPlaceholder("Customer activity").fill("Second");
  for (const [i, k] of ["reference", "incoming"].entries()) {
    await p.locator("input[name=" + k + "]").setInputFiles({
      name: k + ".csv",
      mimeType: "text/csv",
      buffer: Buffer.from(
        "count\n" +
          Array.from({ length: 100 }, (_, j) => j + i * 100).join("\n"),
      ),
    });
  }
  await click("Inspect data");
  await click("Compare datasets");
  await p.getByText("1 of 1 inputs shifted").waitFor();
  await click("1 · Customer visits");
  await p.getByText(/of 3 inputs shifted/).waitFor();
  for (const width of [375, 768, 1440]) {
    await p.setViewportSize({ width, height: 864 });
    for (const tab of [
      "Overview",
      "Predict",
      "Drift",
      "Models",
      "Live",
      "Compare CSVs",
    ]) {
      await click(tab);
      await p.waitForTimeout(150);
      assert.equal(
        await p.evaluate(() => document.documentElement.scrollWidth),
        width,
        tab + " " + width,
      );
    }
  }
  assert.deepEqual(errors, []);
  console.log("Dashboard checks passed");
} finally {
  await browser.close();
}
