import { betterAuth } from "better-auth";
import { getMigrations } from "better-auth/db/migration";
import { DatabaseSync } from "node:sqlite";
import { Pool } from "pg";
import nodemailer from "nodemailer";
import { headers } from "next/headers";

export const googleEnabled = () =>
  Boolean(process.env.GOOGLE_CLIENT_ID && process.env.GOOGLE_CLIENT_SECRET);
export const mailEnabled = () =>
  Boolean(process.env.SMTP_URL && process.env.MAIL_FROM);
async function initialize() {
  const secret = process.env.BETTER_AUTH_SECRET,
    baseURL = process.env.BETTER_AUTH_URL;
  if (!baseURL || !secret || secret.length < 32)
    throw Error(
      "Configure BETTER_AUTH_URL and a persistent BETTER_AUTH_SECRET.",
    );
  const local = ["localhost", "127.0.0.1"].includes(new URL(baseURL).hostname);
  if (
    !local &&
    (!baseURL.startsWith("https://") || !process.env.DG_AUTH_DATABASE_URL)
  )
    throw Error("Hosted accounts need HTTPS and DG_AUTH_DATABASE_URL.");
  const postgres = process.env.DG_AUTH_DATABASE_URL
    ? new Pool({ connectionString: process.env.DG_AUTH_DATABASE_URL, max: 4 })
    : null;
  const sqlite = postgres
    ? null
    : new DatabaseSync(process.env.DG_AUTH_SQLITE || "accounts.db");
  sqlite?.exec(
    "PRAGMA foreign_keys=ON; PRAGMA busy_timeout=5000; PRAGMA journal_mode=WAL;",
  );
  const send = async (email: string, subject: string, url: string) => {
    await nodemailer
      .createTransport(process.env.SMTP_URL!)
      .sendMail({
        from: process.env.MAIL_FROM,
        to: email,
        subject,
        text:
          subject +
          "\n\n" +
          url +
          "\n\nIf you did not request this, ignore this message.",
      });
  };
  const auth = betterAuth({
    appName: "DriftGuard",
    baseURL,
    secret,
    database: postgres ?? sqlite!,
    trustedOrigins: local
      ? [
          baseURL,
          baseURL.replace("127.0.0.1", "localhost"),
          baseURL.replace("localhost", "127.0.0.1"),
        ]
      : [baseURL],
    emailAndPassword: {
      enabled: local || mailEnabled(),
      minPasswordLength: 12,
      requireEmailVerification: mailEnabled(),
      revokeSessionsOnPasswordReset: true,
      sendResetPassword: mailEnabled()
        ? async ({ user, url }) =>
            send(user.email, "Reset your DriftGuard password", url)
        : undefined,
    },
    emailVerification: mailEnabled()
      ? {
          sendOnSignUp: true,
          autoSignInAfterVerification: true,
          sendVerificationEmail: async ({ user, url }) =>
            send(user.email, "Verify your DriftGuard email", url),
        }
      : undefined,
    socialProviders: googleEnabled()
      ? {
          google: {
            clientId: process.env.GOOGLE_CLIENT_ID!,
            clientSecret: process.env.GOOGLE_CLIENT_SECRET!,
            prompt: "select_account",
          },
        }
      : {},
    account: { accountLinking: { enabled: false } },
    session: { expiresIn: 604800, updateAge: 86400 },
    user: { deleteUser: { enabled: true } },
    rateLimit: { enabled: true, window: 60, max: 100 },
  });
  const migrations = await getMigrations(auth.options);
  await migrations.runMigrations();
  async function query(
    sql: string,
    args: string[] = [],
  ): Promise<Record<string, string>[]> {
    if (postgres) return (await postgres.query(sql, args)).rows;
    return sqlite!.prepare(sql.replace(/\$\d+/g, "?")).all(...args) as Record<
      string,
      string
    >[];
  }
  await query(
    'CREATE TABLE IF NOT EXISTS dg_grants (owner TEXT PRIMARY KEY REFERENCES "user"(id) ON DELETE CASCADE, role TEXT NOT NULL)',
  );
  await query(
    'CREATE TABLE IF NOT EXISTS dg_saved (id TEXT PRIMARY KEY, owner TEXT NOT NULL REFERENCES "user"(id) ON DELETE CASCADE, title TEXT NOT NULL, kind TEXT NOT NULL, content TEXT NOT NULL, created TEXT NOT NULL)',
  );
  await query(
    "CREATE INDEX IF NOT EXISTS dg_saved_owner ON dg_saved(owner,created)",
  );
  return { auth, query, local };
}
const shared = globalThis as typeof globalThis & {
  dgIdentity?: ReturnType<typeof initialize>;
};
export function identity() {
  return (shared.dgIdentity ??= initialize().catch((e) => {
    shared.dgIdentity = undefined;
    throw e;
  }));
}
export async function account() {
  const { auth, query } = await identity();
  const session = await auth.api.getSession({ headers: await headers() });
  if (!session) return null;
  const { id, name, email, emailVerified } = session.user;
  const grant =
    process.env.DG_MODE === "demo"
      ? null
      : (await query("SELECT role FROM dg_grants WHERE owner=$1", [id]))[0];
  const role =
    grant?.role === "operator"
      ? "operator"
      : grant?.role === "viewer"
        ? "viewer"
        : "personal";
  return { id, name, email, emailVerified, role };
}
