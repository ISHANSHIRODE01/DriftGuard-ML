import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { randomUUID } from "node:crypto";
const browser = await chromium.launch({ channel: "chrome" });
const root = "http://127.0.0.1:3000";
const pass = randomUUID(),
  email = randomUUID() + "@example.com";
async function login(page, email, create = true, password = pass) {
  await page.goto(root);
  if (create) {
    await button(page, "Create account").click();
    await page.getByLabel("Full name").fill("QA Analyst");
  }
  await page.getByLabel("Email address").fill(email);
  await page.locator("#pass").fill(password);
  await button(page, create ? "Create account" : "Sign in").click();
  await page.locator(".account-link").waitFor();
}
const button = (p, name) => p.getByRole("button", { name, exact: true });
async function profile(p, n) {
  await p.locator(".account-link").click();
  await p.getByText(n + " of 100 items", { exact: false }).waitFor();
}
async function remove(p) {
  await p.getByText("Account and security").click();
  p.once("dialog", (d) => d.accept());
  await button(p, "Delete account").click();
  await p.getByText("Welcome back").waitFor();
}
let p = await browser.newPage({ viewport: { width: 1440, height: 900 } });
p.setDefaultTimeout(8000);
try {
  await login(p, email);
  await button(p, "Predict").click();
  await button(p, "Run prediction").click();
  await button(p, "Save privately").click();
  await p.getByText("Saved in My workspace").waitFor();
  await button(p, "Compare CSVs").click();
  await button(p, "Try sample data").click();
  await button(p, "Compare datasets").click();
  await button(p, "Save privately").click();
  await p
    .getByText("Saved in My workspace")
    .first()
    .waitFor({ state: "attached" });
  await profile(p, 2);
  await button(p, "Sign out").click();
  await p.getByText("Welcome back").waitFor();
  await login(p, randomUUID() + "@example.com");
  await profile(p, 0);
  assert.equal(await p.locator(".saved").count(), 0);
  await remove(p);
  await login(p, email, false);
  await profile(p, 2);
  await p.getByText("Account and security").click();
  await p.getByLabel("Current password").fill(pass);
  const next = randomUUID();
  await p.getByLabel("New password").fill(next);
  await button(p, "Change password").click();
  await p.getByText("Password updated.").waitFor();
  await button(p, "Sign out").click();
  await p.getByText("Welcome back").waitFor();
  await login(p, email, false, next);
  await profile(p, 2);
  await remove(p);
  console.log(
    "Personal accounts, two private items, account isolation, password change, sign-out and deletion passed",
  );
} catch (e) {
  console.error((await p.locator("body").innerText()).slice(-420));
  throw e;
} finally {
  await browser.close();
}
