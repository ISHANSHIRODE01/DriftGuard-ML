import { account, identity, googleEnabled, mailEnabled } from "@/lib/identity";
import Dashboard from "./dashboard";
import Login from "./login";
export const dynamic = "force-dynamic";
export default async function Page({
  searchParams,
}: {
  searchParams: Promise<{ guest?: string; token?: string; error?: string }>;
}) {
  const params = await searchParams;
  const { local } = await identity();
  const person = await account();
  const demo = process.env.DG_MODE === "demo";
  if (!params.token && (person || (demo && params.guest === "1")))
    return <Dashboard person={person} />;
  return (
    <Login
      google={googleEnabled()}
      email={local || mailEnabled()}
      mail={mailEnabled()}
      demo={demo}
      token={params.token}
      failed={!!params.error}
    />
  );
}
