import { useRef, useState } from "react";
import { Bookmark, Download, Trash2, X, LogOut } from "lucide-react";
import { Button } from "@/components/ui/button";
import { client } from "@/lib/client";
import { items, openItem, removeItem, saveItem } from "./library";
export type Person = {
  name: string;
  id: string;
  email: string;
  emailVerified: boolean;
  role: string;
};
export function Save({
  owner,
  title,
  kind,
  data,
}: {
  owner: string;
  title: string;
  kind: string;
  data: object;
}) {
  const [status, S] = useState("");
  return (
    <div className="mt-4">
      <Button
        type="button"
        variant="outline"
        disabled={status === "Saving…"}
        onClick={async () => {
          S("Saving…");
          try {
            S(
              (await saveItem(owner, title, kind, data))
                ? "Saved in My workspace"
                : "Could not save. Check account or storage limits.",
            );
          } catch {
            S("Sign in again to save.");
          }
        }}
      >
        <Bookmark size={16} />
        Save privately
      </Button>
      <div role="status">{status}</div>
    </div>
  );
}
export default function Profile({ person }: { person: Person }) {
  const ref = useRef<HTMLDialogElement>(null);
  const [list, L] = useState<Record<string, string>[] | null>(null),
    [message, M] = useState(""),
    [detail, D] = useState("");
  async function run(fn: () => Promise<void>) {
    M("");
    try {
      await fn();
    } catch {
      M("Request failed. Check your session and try again.");
    }
  }
  async function load() {
    const rows = await items();
    L(rows);
  }
  return (
    <>
      <button
        className="account-link"
        onClick={() => {
          ref.current?.showModal();
          D("");
          L(null);
          run(load);
        }}
      >
        <b>{person.name.slice(0, 1).toUpperCase()}</b>
        <span>
          My workspace<small>{person.name}</small>
        </span>
      </button>
      <dialog className="profile" ref={ref} aria-label="My workspace">
        <button
          className="float-right"
          aria-label="Close"
          onClick={() => ref.current?.close()}
        >
          <X />
        </button>
        <h2>{person.name}</h2>
        <p>
          {person.email} · {person.emailVerified ? "Verified" : "Unverified"} ·{" "}
          {person.role}
        </p>
        <div role="status">{message}</div>
        <details>
          <summary>Account and security</summary>
          <p>Account ID · {person.id}</p>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const name = String(
                new FormData(e.currentTarget).get("name"),
              ).trim();
              run(async () => {
                const r = await client.updateUser({ name });
                if (r.error) M("Could not update your profile.");
                else location.reload();
              });
            }}
          >
            <label>
              Display name
              <input
                name="name"
                defaultValue={person.name}
                maxLength={80}
                required
              />
            </label>
            <Button>Update profile</Button>
          </form>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              const form = e.currentTarget,
                body = new FormData(form);
              run(async () => {
                const r = await client.changePassword({
                  currentPassword: String(body.get("current")),
                  newPassword: String(body.get("new")),
                  revokeOtherSessions: true,
                });
                M(
                  r.error
                    ? "Check your password. Google-only accounts use Google to sign in."
                    : "Password updated.",
                );
                form.reset();
              });
            }}
          >
            <label>
              Current password
              <input
                name="current"
                type="password"
                autoComplete="current-password"
                required
              />
            </label>
            <label>
              New password
              <input
                name="new"
                type="password"
                minLength={12}
                autoComplete="new-password"
                required
              />
            </label>
            <Button variant="outline">Change password</Button>
          </form>
          <Button
            variant="outline"
            onClick={() =>
              run(async () => {
                const r = await client.revokeOtherSessions();
                M(r.error ? "Try again." : "Other sessions signed out.");
              })
            }
          >
            Sign out other devices
          </Button>
          <Button
            variant="outline"
            onClick={() =>
              run(async () => {
                if (
                  confirm("Permanently delete your account and all saved work?")
                ) {
                  const r = await client.deleteUser();
                  if (r.error) M("Sign in again before deleting your account.");
                  else {
                    localStorage.setItem("dg-account", Date.now().toString());
                    location.replace("/");
                  }
                }
              })
            }
          >
            Delete account
          </Button>
        </details>
        <h2 className="mt-6">Saved work</h2>
        <p>
          {list === null ? "Loading..." : list.length + " of 100 items"} ·
          Private to your account
        </p>
        {list?.map((x) => (
          <div className="saved" key={x.id}>
            <button
              onClick={() => run(async () => D((await openItem(x.id)) ?? ""))}
            >
              <b>{x.title}</b>
              <br />
              {x.kind} · {new Date(x.created).toLocaleDateString()}
            </button>
            <button
              aria-label={"Download " + x.title}
              onClick={() =>
                run(async () => {
                  const text = await openItem(x.id);
                  if (!text) return;
                  const a = document.createElement("a");
                  a.href = URL.createObjectURL(
                    new Blob([text], { type: "application/json" }),
                  );
                  a.download = "driftguard.json";
                  a.click();
                  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
                })
              }
            >
              <Download size={17} />
            </button>
            <button
              aria-label={"Delete " + x.title}
              onClick={() =>
                run(async () => {
                  if (confirm("Delete this saved item?")) {
                    await removeItem(x.id);
                    D("");
                    await load();
                  }
                })
              }
            >
              <Trash2 size={17} />
            </button>
          </div>
        ))}
        {detail && <pre>{JSON.stringify(JSON.parse(detail), null, 2)}</pre>}
        <Button
          className="mt-6"
          onClick={() =>
            run(async () => {
              const r = await client.signOut();
              if (r.error) M("Please try again.");
              else {
                localStorage.setItem("dg-account", Date.now().toString());
                location.replace("/");
              }
            })
          }
        >
          <LogOut size={16} />
          Sign out
        </Button>
      </dialog>
    </>
  );
}
