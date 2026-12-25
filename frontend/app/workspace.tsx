import { Save } from "./profile";
import { useState } from "react";
import dynamic from "next/dynamic";
import { Button } from "../components/ui/button";
import { compare } from "./actions";
const Chart = dynamic(() => import("./chart"), { ssr: false });
type Column = {
  type: string;
  missing: number;
  distinct: number;
  nonfinite: number;
};
type Profile = {
  rows: number;
  duplicate_rows: number;
  columns: Record<string, Column>;
};
type Feature = {
  labels?: string[];
  reference: number[];
  incoming: number[];
  status: string;
  explanation: string;
};
type Report = {
  flagged: number;
  tested: number;
  skipped: number;
  features: Record<string, Feature>;
  rule: string;
};
type Project = {
  name: string;
  files: { reference: string; incoming: string; example: boolean };
  reference: Profile;
  incoming: Profile;
  selected: string[];
  categorical: string[];
  target: string;
  report?: Report;
  html?: string;
  field: string;
};
function download(file: string, content: string) {
  const link = document.createElement("a");
  link.href = URL.createObjectURL(
    new Blob([content], { type: "application/octet-stream" }),
  );
  link.download = file;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 5000);
}
async function read(f: File | null) {
  if (!f || !f.size || f.size > 2097152)
    throw Error("Select a nonempty CSV up to 2 MB.");
  return new TextDecoder("utf-8", { fatal: true }).decode(
    await f.arrayBuffer(),
  );
}
export default function Workspace({
  dark,
  owner,
}: {
  dark: boolean;
  owner?: string;
}) {
  const [projects, P] = useState<Project[]>([]),
    [index, I] = useState(-1),
    [busy, B] = useState(false),
    [error, E] = useState("");
  const p = projects[index],
    r = p?.report,
    f = r?.features[p?.field];
  function patch(changes: Partial<Project>) {
    P(projects.map((x, i) => (i === index ? { ...x, ...changes } : x)));
  }
  function edit(changes: Partial<Project>) {
    patch({ ...changes, report: undefined, html: undefined });
  }
  async function request(task: () => Promise<void>) {
    B(true);
    E("");
    try {
      await task();
    } catch (e) {
      E(e instanceof Error ? e.message : "Comparison failed");
    } finally {
      B(false);
    }
  }
  function create(form?: FormData) {
    request(async () => {
      const example = !form,
        name = form ? String(form.get("name")).trim() : "Customer visits";
      if (!name) throw Error("Name your project.");
      const files = {
        example,
        reference: form ? await read(form.get("reference") as File) : "",
        incoming: form ? await read(form.get("incoming") as File) : "",
      };
      const res = await compare(files);
      if (res.error) throw Error(res.error);
      const profiles = res.data as Pick<Project, "reference" | "incoming">;
      const target = example ? "converted" : "";
      P([
        ...projects,
        {
          ...profiles,
          name,
          files,
          target,
          selected: Object.keys(profiles.reference.columns).filter(
            (k) => k !== target,
          ),
          categorical: [],
          field: "",
        },
      ]);
      I(projects.length);
    });
  }
  function analyze() {
    request(async () => {
      const res = await compare({
        ...p.files,
        name: p.name,
        target: p.target || null,
        selected: p.selected,
        categorical: p.categorical,
      });
      if (res.error) throw Error(res.error);
      const result = res.data as { report: Report; html: string };
      patch({ ...result, field: Object.keys(result.report.features)[0] });
    });
  }
  const keys = p ? Object.keys(p.reference.columns) : [];
  return (
    <fieldset disabled={busy}>
      <div className="flex gap-2 flex-wrap mb-4">
        {projects.map((x, i) => (
          <Button
            variant={index === i ? "default" : "outline"}
            key={i}
            onClick={() => {
              I(i);
              E("");
            }}
          >
            {i + 1} · {x.name}
          </Button>
        ))}
        {projects.length < 5 && index >= 0 && (
          <Button variant="outline" onClick={() => I(-1)}>
            + New project
          </Button>
        )}
      </div>
      {busy && <p role="status">Processing files…</p>}
      {error && <p role="alert">{error}</p>}
      {!p ? (
        <div className="grid2">
          <article>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                create(new FormData(e.currentTarget));
              }}
            >
              <h2>Upload datasets</h2>
              <p>
                Use non-sensitive UTF-8 CSVs with headers, up to 2 MB each.
                Files are processed on the server. Projects stay in this tab
                until reload.
              </p>
              <label>
                Project name
                <input
                  name="name"
                  required
                  maxLength={100}
                  placeholder="Customer activity"
                />
              </label>
              <label>
                Reference CSV · typical data
                <input type="file" required name="reference" accept=".csv" />
              </label>
              <label>
                Incoming CSV · recent data
                <input type="file" required name="incoming" accept=".csv" />
              </label>
              <Button>Inspect data</Button>
            </form>
          </article>
          <article>
            <h2>Explore a sample</h2>
            <p>
              Compare two groups of 400 simulated visits. Check whether visit
              frequency, device use and time spent changed.
            </p>
            <Button variant="outline" onClick={() => create()}>
              Try sample data
            </Button>
          </article>
        </div>
      ) : (
        <>
          <article>
            <div className="heading">
              <h2>Data quality</h2>
              <Button
                variant="outline"
                onClick={() => {
                  P(projects.filter((_, i) => i !== index));
                  I(-1);
                  E("");
                }}
              >
                Remove project
              </Button>
            </div>
            <p>
              Reference → incoming · {p.reference.rows} → {p.incoming.rows} rows
              · {p.reference.duplicate_rows} → {p.incoming.duplicate_rows}{" "}
              duplicates
            </p>
            {!p.files.example && (
              <details>
                <summary>Replace incoming CSV</summary>
                <p>Replacing clears the current report. Download it first.</p>
                <input
                  aria-label="Replace incoming CSV"
                  type="file"
                  accept=".csv"
                  onChange={(e) => {
                    const file = e.target.files?.[0];
                    if (!file) return;
                    e.target.value = "";
                    request(async () => {
                      const files = { ...p.files, incoming: await read(file) };
                      const result = await compare(files);
                      if (result.error) throw Error(result.error);
                      edit({
                        files,
                        incoming: (result.data as Project).incoming,
                      });
                    });
                  }}
                />
              </details>
            )}
            <label>
              Outcome to exclude
              <select
                value={p.target}
                onChange={(e) =>
                  edit({
                    target: e.target.value,
                    selected: p.selected.filter((k) => k !== e.target.value),
                  })
                }
              >
                <option value="">None</option>
                {keys.map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </label>
            <p>
              Uncheck identifiers and names. Mark numeric codes as categories.
            </p>
            <table>
              <thead>
                <tr>
                  <th>Include</th>
                  <th>Field</th>
                  <th>Type</th>
                  <th>Missing</th>
                  <th>Distinct</th>
                  <th>Infinite</th>
                  <th>Category</th>
                </tr>
              </thead>
              <tbody>
                {Array.from(
                  new Set([...keys, ...Object.keys(p.incoming.columns)]),
                ).map((k) => {
                  const toggle = (prop: "selected" | "categorical") => (
                    <input
                      aria-label={prop + " " + k}
                      type="checkbox"
                      disabled={!keys.includes(k) || p.target === k}
                      checked={p[prop].includes(k)}
                      onChange={(e) =>
                        edit({
                          [prop]: e.target.checked
                            ? [...p[prop], k]
                            : p[prop].filter((n) => n !== k),
                        })
                      }
                    />
                  );
                  return (
                    <tr key={k}>
                      <td>{toggle("selected")}</td>
                      <td>{k}</td>
                      {(
                        ["type", "missing", "distinct", "nonfinite"] as const
                      ).map((j) => (
                        <td key={j}>
                          {p.reference.columns[k]?.[j] ?? "—"} →{" "}
                          {p.incoming.columns[k]?.[j] ?? "—"}
                        </td>
                      ))}
                      <td>{toggle("categorical")}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
            <Button
              className="mt-4"
              disabled={!p.selected.length}
              onClick={analyze}
            >
              Compare datasets
            </Button>
          </article>
          {r && f && (
            <div className="grid2">
              <article>
                <h2>
                  {r.flagged} of {r.tested} inputs shifted
                </h2>
                <p>
                  {r.skipped} skipped · {r.rule}
                </p>
                {Object.entries(r.features).map(([k, v]) => (
                  <button
                    className="row"
                    key={k}
                    aria-pressed={k === p.field}
                    onClick={() => patch({ field: k })}
                  >
                    {k}
                    <b>{v.status}</b>
                  </button>
                ))}
                <p>Reports contain field names and category values.</p>
                <Button
                  variant="outline"
                  onClick={() => download("report.html", p.html!)}
                >
                  Download HTML
                </Button>{" "}
                <Button
                  variant="outline"
                  onClick={() =>
                    download("report.json", JSON.stringify(r, null, 2))
                  }
                >
                  Download JSON
                </Button>
                {owner && (
                  <Save owner={owner} title={p.name} kind="Report" data={r} />
                )}
              </article>
              <article>
                <h2>{p.field}</h2>
                <p>{f.explanation}</p>
                {f.labels && (
                  <Chart
                    bars
                    dark={dark}
                    labels={f.labels}
                    series={{ Reference: f.reference, Incoming: f.incoming }}
                  />
                )}
              </article>
            </div>
          )}
        </>
      )}
    </fieldset>
  );
}
