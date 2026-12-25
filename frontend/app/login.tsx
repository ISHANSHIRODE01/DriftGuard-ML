"use client";
import { useState } from "react";
import {
  Activity,
  ArrowRight,
  Eye,
  EyeOff,
  Bookmark,
  ShieldCheck,
} from "lucide-react";
import { Button } from "@/components/ui/button";
import { client } from "@/lib/client";
export default function Login({
  google,
  email,
  mail,
  demo,
  token,
  failed,
}: {
  google: boolean;
  email: boolean;
  mail: boolean;
  demo: boolean;
  token?: string;
  failed: boolean;
}) {
  const [mode, set] = useState(token ? "reset" : "login"),
    [show, toggle] = useState(false),
    [busy, B] = useState(false),
    [note, N] = useState(
      failed ? "This sign-in link could not be used. Please try again." : "",
    );
  const signup = mode === "create",
    forgot = mode === "forgot",
    reset = mode === "reset";
  function change(m: string) {
    N("");
    set(m);
    toggle(false);
  }
  async function submit(form: FormData) {
    B(true);
    N("");
    const email = String(form.get("email")).trim(),
      password = String(form.get("password")),
      name = String(form.get("name")).trim();
    try {
      if (forgot) {
        const r = await client.requestPasswordReset({
          email,
          redirectTo: location.origin + "/",
        });
        N(
          r.error
            ? "Could not request a reset. Try again later."
            : "If the account exists, check your email for a reset link.",
        );
        return;
      }
      if (reset) {
        const r = await client.resetPassword({ token, newPassword: password });
        if (r.error) {
          N("This link is invalid or expired.");
          return;
        }
        {
          localStorage.setItem("dg-account", Date.now().toString());
          location.replace("/");
        }
        return;
      }
      if (signup && !name) {
        N("Enter your name.");
        return;
      }
      const r = signup
        ? await client.signUp.email({ name, email, password, callbackURL: "/" })
        : await client.signIn.email({
            email,
            password,
            rememberMe: form.has("remember"),
            callbackURL: "/",
          });
      if (r.error) {
        N(
          signup
            ? "Could not create your account. Check your details or try signing in."
            : "Check your email and password. Verify your email if requested.",
        );
        return;
      }
      if (signup && mail) {
        N("Check your inbox to verify your account.");
        return;
      }
      {
        localStorage.setItem("dg-account", Date.now().toString());
        location.replace("/");
      }
    } catch {
      N("Connection failed. Please try again.");
    } finally {
      B(false);
    }
  }
  return (
    <main className="entry">
      <div className="welcome">
        <strong className="brand">
          <i>
            <Activity />
          </i>
          DriftGuard
        </strong>
        <div>
          <span className="kicker">MODEL MONITORING</span>
          <h1>
            See what changed.
            <br />
            <em>Keep the evidence.</em>
          </h1>
          <p>
            Compare datasets, explore model predictions and keep your results in
            one private workspace.
          </p>
          <svg viewBox="0 0 500 126" aria-hidden="true">
            {[20, 50, 80, 110].map((y) => (
              <path key={y} d={"M0 " + y + " H500"} stroke="#ffffff17" />
            ))}
            <path
              d="M0 87 L40 77 74 94 114 66 152 70 190 40 230 58 264 30 302 52 338 43 378 65 423 23 454 47 500 9"
              stroke="#9e91ff"
              strokeWidth="3"
              fill="none"
            />
            <path
              d="M0 100 L40 89 74 102 114 86 152 93 190 75 230 97 264 68 302 88 338 69 378 88 423 55 454 71 500 42"
              stroke="#55dbc6"
              strokeWidth="3"
              fill="none"
            />
          </svg>
        </div>
        <div className="flex gap-6 text-sm">
          <span>
            <Bookmark size={16} /> Saved reports
          </span>
          <span>
            <ShieldCheck size={16} /> Personal access
          </span>
        </div>
      </div>
      <div className="entryBody">
        <div className="entryCard">
          <h1>
            {signup
              ? "Create your account"
              : forgot
                ? "Reset your password"
                : reset
                  ? "Choose a new password"
                  : "Welcome back"}
          </h1>
          <p>
            {signup
              ? "Save your work across sessions."
              : forgot
                ? "Enter your account email."
                : reset
                  ? "Use at least 12 characters."
                  : "Sign in to your DriftGuard workspace."}
          </p>
          {!forgot && !reset && (
            <>
              <Button
                className="w-full"
                variant="outline"
                disabled={!google || busy}
                onClick={async () => {
                  B(true);
                  try {
                    const r = await client.signIn.social({
                      provider: "google",
                      callbackURL: "/",
                    });
                    if (r.error) N("Google sign-in is unavailable.");
                  } catch {
                    N("Could not reach Google.");
                  } finally {
                    B(false);
                  }
                }}
              >
                <b className="text-blue-600 text-lg">G</b> Continue with Google
              </Button>
              {!google && (
                <small>Google sign-in is awaiting configuration.</small>
              )}
              {email && <div className="divider">or use email</div>}
            </>
          )}
          {email && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                submit(new FormData(e.currentTarget));
              }}
            >
              {signup && (
                <label>
                  Full name
                  <input
                    name="name"
                    autoComplete="name"
                    maxLength={80}
                    required
                  />
                </label>
              )}
              {!reset && (
                <label>
                  Email address
                  <input
                    type="email"
                    autoComplete="email"
                    name="email"
                    required
                    placeholder="you@example.com"
                  />
                </label>
              )}
              {!forgot && (
                <>
                  <label htmlFor="pass">Password</label>
                  <div className="pass">
                    <input
                      id="pass"
                      name="password"
                      required
                      minLength={12}
                      maxLength={128}
                      type={show ? "text" : "password"}
                      autoComplete={
                        signup || reset ? "new-password" : "current-password"
                      }
                      placeholder="At least 12 characters"
                    />
                    <button
                      type="button"
                      aria-label={show ? "Hide password" : "Show password"}
                      onClick={() => toggle(!show)}
                    >
                      {show ? <EyeOff size={18} /> : <Eye size={18} />}
                    </button>
                  </div>
                </>
              )}
              {mode === "login" && (
                <div className="flex items-center justify-between text-sm">
                  <label>
                    <input type="checkbox" name="remember" defaultChecked />{" "}
                    Remember me
                  </label>
                  {mail && (
                    <button type="button" onClick={() => change("forgot")}>
                      Forgot password?
                    </button>
                  )}
                </div>
              )}
              <Button className="w-full mt-3" disabled={busy}>
                {busy
                  ? "Please wait…"
                  : signup
                    ? "Create account"
                    : forgot
                      ? "Send reset link"
                      : reset
                        ? "Save new password"
                        : "Sign in"}
                <ArrowRight size={17} />
              </Button>
            </form>
          )}
          <div role="status">{note}</div>
          {email && (
            <div className="entryLinks">
              {mode === "login" ? "New to DriftGuard? " : ""}
              <button
                onClick={() => change(mode === "login" ? "create" : "login")}
              >
                {mode === "login" ? "Create account" : "Back to sign in"}
              </button>
            </div>
          )}
          {demo && (
            <a href="/?guest=1">Explore the demo without signing in →</a>
          )}
        </div>
      </div>
    </main>
  );
}
