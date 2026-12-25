"use server";
import { account, identity } from "@/lib/identity";
import { randomUUID } from "node:crypto";
async function personal() {
  const person = await account();
  if (!person) throw Error("Sign in again");
  return { owner: person.id, query: (await identity()).query };
}
export async function saveItem(
  expected: string,
  title: string,
  kind: string,
  data: object,
) {
  const { owner, query } = await personal();
  if (
    owner !== expected ||
    !["Report", "Prediction"].includes(kind) ||
    !title.trim() ||
    title.length > 150
  )
    return false;
  const content = JSON.stringify(data);
  if (Buffer.byteLength(content) > 524288) return false;
  const result = await query(
    "INSERT INTO dg_saved(id,owner,title,kind,content,created) SELECT $1,$2,$3,$4,$5,$6 WHERE (SELECT count(*) FROM dg_saved WHERE owner=$7)<100 RETURNING id",
    [
      randomUUID(),
      owner,
      title,
      kind,
      content,
      new Date().toISOString(),
      owner,
    ],
  );
  return !!result.length;
}
export async function items() {
  const { owner, query } = await personal();
  const rows = await query(
    "SELECT id,title,kind,created FROM dg_saved WHERE owner=$1 ORDER BY created DESC",
    [owner],
  );
  return rows.map((row) => ({ ...row }));
}
export async function openItem(id: string) {
  const { owner, query } = await personal();
  const rows = await query(
    "SELECT content FROM dg_saved WHERE owner=$1 AND id=$2",
    [owner, id],
  );
  return rows[0]?.content ?? null;
}
export async function removeItem(id: string) {
  const { owner, query } = await personal();
  await query("DELETE FROM dg_saved WHERE owner=$1 AND id=$2", [owner, id]);
}
