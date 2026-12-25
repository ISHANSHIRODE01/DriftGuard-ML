import { identity } from "@/lib/identity";
export async function GET(request: Request) {
  return (await identity()).auth.handler(request);
}
export const POST = GET;
