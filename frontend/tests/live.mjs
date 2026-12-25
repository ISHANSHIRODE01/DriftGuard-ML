import { DatabaseSync } from "node:sqlite";
import { randomUUID } from "node:crypto";
import { chromium } from "playwright-core";
const browser = await chromium.launch({ channel: "chrome" });
try {
  const root = "http://127.0.0.1:3019";
  const assert = (await import("node:assert/strict")).default;
  assert.equal((await fetch(root)).status, 200);
  assert.equal((await fetch(root + "/api/snapshot")).status, 401);
  const google = await fetch(root + "/api/auth/sign-in/social", {
    method: "POST",
    headers: { Origin: root, "Content-Type": "application/json" },
    body: JSON.stringify({
      provider: "google",
      callbackURL: "/",
      disableRedirect: true,
    }),
  });
  const destination = new URL((await google.json()).url);
  assert.equal(destination.hostname, "accounts.google.com");
  assert.equal(
    destination.searchParams.get("redirect_uri"),
    root + "/api/auth/callback/google",
  );
  const db = new DatabaseSync(process.env.DG_AUTH_SQLITE);
  async function create(role) {
    const page = await browser.newPage();
    page.setDefaultTimeout(8000);
    const email = role + "@example.com";
    const res = await page.request.post(root + "/api/auth/sign-up/email", {
      headers: { Origin: root },
      data: { name: role, email, password: randomUUID() },
    });
    assert.ok(res.ok(), String(res.status()));
    const { user } = await res.json();
    const before = await (
      await page.request.get(root + "/api/snapshot")
    ).json();
    assert.equal(before.data.demo, true);
    db.prepare("INSERT INTO dg_grants(owner,role) VALUES(?,?)").run(
      user.id,
      role,
    );
    await page.goto(root);
    await page.getByText("API connected").waitFor();
    return page;
  }
  const viewer = await create("viewer");
  await viewer.getByRole("button", { name: "Predict", exact: true }).click();
  await viewer.getByText("Market inputs").waitFor();
  assert.equal(await viewer.getByText("Record a live observation").count(), 0);
  await viewer.close();
  const p = await create("operator");
  db.close();
  p.setDefaultTimeout(10000);
  const click = (name) => p.getByRole("button", { name, exact: true }).click();

  await p.getByText("API connected").waitFor();
  await click("Predict");
  await click("Run prediction");
  await p.waitForSelector(".ring");
  await p.getByText("Record a live observation").click();

  await click("Save observation");
  await click("Actual · Above");
  await p.getByText("Outcome recorded.").waitFor();
  await click("Live");
  await p.getByText(/1 results/).waitFor();
  console.log("Live preview, save and delayed outcome passed");
} finally {
  await browser.close();
}
