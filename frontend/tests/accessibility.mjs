import { chromium } from "playwright-core";
import { createRequire } from "node:module";
const require = createRequire(import.meta.url);
const browser = await chromium.launch({ channel: "chrome" });
try {
  const p = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  await p.goto("http://127.0.0.1:3000/?guest=1");
  await p.waitForSelector("article [_echarts_instance_] svg");
  await p.addScriptTag({ path: require.resolve("axe-core/axe.min.js") });
  let count = 0;
  for (const mode of ["Light", "Dark"]) {
    await p.getByRole("button", { name: mode, exact: true }).click();
    for (const name of [
      "Overview",
      "Predict",
      "Compare CSVs",
      "Drift",
      "Models",
      "Live",
    ]) {
      await p.getByRole("button", { name, exact: true }).click();
      await p.waitForTimeout(300);
      const issues = await p.evaluate(async () =>
        (
          await window.axe.run(document, {
            runOnly: {
              type: "tag",
              values: ["wcag2a", "wcag2aa", "wcag21a", "wcag21aa"],
            },
          })
        ).violations.map((x) => [
          x.id,
          x.nodes.length,
          x.nodes[0].target,
          x.nodes[0].failureSummary?.slice(0, 180),
        ]),
      );
      if (issues.length) console.log(mode, name, JSON.stringify(issues));
      count += issues.length;
    }
  }
  console.log("Automated accessibility violations across 12 views:", count);
  if (count) process.exitCode = 1;
} finally {
  await browser.close();
}
