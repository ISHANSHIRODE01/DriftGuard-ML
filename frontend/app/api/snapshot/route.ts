import { account } from "@/lib/identity";
import { overview } from "../../actions";
export const dynamic = "force-dynamic";
export async function GET() {
  if (process.env.DG_MODE !== "demo" && !(await account()))
    return Response.json({ error: "Sign in required." }, { status: 401 });
  const result = await overview();
  return Response.json(result, {
    status: result.error ? 503 : 200,
    headers: { "Cache-Control": "private, no-store" },
  });
}
