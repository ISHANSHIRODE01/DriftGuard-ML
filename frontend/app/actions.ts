"use server";
import { cache } from "react";
import { account, identity } from "@/lib/identity";
const user = cache(account);
async function role() {
  return (
    (await user())?.role ?? (process.env.DG_MODE === "demo" ? "guest" : null)
  );
}
async function demo() {
  const actor = await role();
  return actor === "guest" || actor === "personal";
}
async function api(path: string, body?: unknown) {
  const actor = await role();
  if (!actor) throw Error("Sign in to continue.");
  if (path === "/predict" || path.startsWith("/labels/")) {
    if (actor !== "operator") throw Error("Operator access required.");
  }
  const key = process.env.DG_API_KEY;
  const url = process.env.DG_API_URL;
  if (!url || !key)
    throw Error("Configure DG_API_URL and DG_API_KEY on the web server.");
  const res = await fetch(url.replace(/\/$/, "") + path, {
    cache: "no-store",
    redirect: "error",
    signal: AbortSignal.timeout(
      path === "/monitoring/snapshot" || path === "/console/benchmark"
        ? 50000
        : 20000,
    ),
    method: body ? "POST" : "GET",
    headers: { "X-API-Key": key, "Content-Type": "application/json" },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await res.json();
  if (!res.ok)
    throw Error(
      typeof data.detail === "string"
        ? data.detail
        : "Check your input values.",
    );
  return data;
}
async function safe(task: () => Promise<unknown>) {
  try {
    return { data: await task() };
  } catch (e) {
    return { error: e instanceof Error ? e.message : "Request failed" };
  }
}

export async function overview() {
  return safe(async () => {
    if (await demo())
      return { ...(await api("/console/benchmark")), demo: true };
    return {
      ...(await api("/monitoring/snapshot")),
      demo: false,
      canWrite: (await role()) === "operator",
    };
  });
}
export async function predict(record: Record<string, number>) {
  return safe(async () =>
    (await demo())
      ? api("/console/preview", record)
      : api("/predict?preview=true", { records: [record] }),
  );
}
export async function compare(body: object) {
  return safe(() => api("/console/compare", body));
}
export async function observe(record: Record<string, number>) {
  return safe(() => api("/predict", { records: [record] }));
}
export async function label(id: string, value: number) {
  if (!/^[-a-f0-9]{36}$/i.test(id))
    return { error: "Check the observation ID and credentials." };
  return safe(() => api("/labels/" + id, { label: value }));
}
