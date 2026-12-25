import { Save } from "./profile";
import { useState } from "react";
import { Button } from "../components/ui/button";
import { predict, observe, label } from "./actions";
const keys = [
  "nswprice",
  "nswdemand",
  "vicprice",
  "vicdemand",
  "transfer",
  "period",
  "day",
];
const names = [
  "NSW price",
  "NSW demand",
  "Victoria price",
  "Victoria demand",
  "Interstate transfer",
  "Time of day",
  "Weekday (1–7)",
];
const samples = [
  [0.077759, 0.541208, 0.005114, 0.566028, 0.532895, 0.340426, 3],
  [0.047286, 0.360607, 0.003467, 0.422915, 0.414912, 0.510638, 6],
  [0.028011, 0.350491, 0.000841, 0.357846, 0.661404, 0, 4],
];
type Result = {
  model_version: number;
  predictions: {
    probability_up: number;
    prediction: number;
    prediction_id?: string;
  }[];
};
export default function Predict({
  owner,
  demo,
  canWrite,
  refresh,
}: {
  owner?: string;
  demo: boolean;
  canWrite: boolean;
  refresh: () => void;
}) {
  const [values, V] = useState(samples[0].map(String)),
    [result, R] = useState<Result>(),
    [busy, B] = useState(false),
    [msg, M] = useState(""),
    [ids, I] = useState<string[]>([]);
  function change(v: string[]) {
    V(v);
    R(undefined);
    M("");
  }
  async function run(save: boolean, outcome?: number, id = "") {
    B(true);
    M("");
    try {
      const record = Object.fromEntries(
        keys.map((k, i) => [k, Number(values[i])]),
      );
      const response =
        outcome !== undefined
          ? await label(id, outcome)
          : save
            ? await observe(record)
            : await predict(record);
      if (!("data" in response)) {
        M(response.error);
        return;
      }
      if (outcome !== undefined) {
        I(ids.filter((x) => x !== id));
        M("Outcome recorded.");
        refresh();
        return;
      }
      const data = response.data as Result;
      R(data);
      const uid = data.predictions[0].prediction_id;
      if (uid) {
        I([...ids, uid]);
        refresh();
      }
    } catch {
      M("Could not reach the API.");
    } finally {
      B(false);
    }
  }
  const p = result?.predictions[0],
    up = p?.probability_up ?? 0,
    score = ((p?.prediction ? up : 1 - up) * 100).toFixed(1);
  return (
    <div className="grid2">
      <article>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            run(false);
          }}
        >
          <fieldset disabled={busy}>
            <h2>Market inputs</h2>
            <p>Choose a sample or adjust the scaled values from 0 to 1.</p>
            <div className="flex gap-2 flex-wrap my-5">
              {samples.map((s, i) => (
                <Button
                  type="button"
                  key={i}
                  variant={s.join() === values.join() ? "default" : "outline"}
                  onClick={() => change(s.map(String))}
                >
                  {["Morning", "Midday", "Midnight"][i]}
                </Button>
              ))}
            </div>
            <div className="grid sm:grid-cols-2 gap-4">
              {names.map((n, i) => (
                <label key={n}>
                  {n}
                  <input
                    required
                    type="number"
                    min={i === 6 ? 1 : 0}
                    max={i === 6 ? 7 : 1}
                    step={i === 6 ? 1 : "any"}
                    value={values[i]}
                    onChange={(e) =>
                      change(
                        values.map((v, j) => (j === i ? e.target.value : v)),
                      )
                    }
                  />
                </label>
              ))}
            </div>
            <Button className="w-full mt-6">
              {busy ? "Processing…" : "Run prediction"}
            </Button>
            {canWrite && (
              <details>
                <summary>Record a live observation</summary>
                <p>
                  Saving adds an observation to the shared registry. Keep this
                  tab open to label it.
                </p>
                <Button
                  type="button"
                  variant="outline"
                  onClick={(e) => {
                    if (e.currentTarget.form?.reportValidity()) run(true);
                  }}
                >
                  Save observation
                </Button>
              </details>
            )}
          </fieldset>
        </form>
        {ids.map((id) => (
          <div key={id}>
            <p className="break-all">{id}</p>
            {["Below", "Above"].map((n, i) => (
              <Button
                key={i}
                disabled={busy}
                variant="outline"
                onClick={() => run(false, i, id)}
              >
                Actual · {n}
              </Button>
            ))}
          </div>
        ))}
        <p role="status">{msg}</p>
      </article>
      <article className="result" aria-live="polite">
        <h2>{p ? "Model v" + result?.model_version : "Prediction"}</h2>
        {p ? (
          <>
            <div
              className="ring"
              style={{
                background:
                  "conic-gradient(var(--accent) " + score + "%,var(--line) 0)",
              }}
            >
              <strong>{score}%</strong>
            </div>
            <h1>{p.prediction ? "Above average" : "Below average"}</h1>
            <p>
              Above {(up * 100).toFixed(1)}% · Below{" "}
              {((1 - up) * 100).toFixed(1)}%
            </p>
            <p>
              The percentage estimates the likelihood of the selected class, not
              how far the price moves.
            </p>
            {owner && result && (
              <Save
                owner={owner}
                title={
                  (p.prediction ? "Above" : "Below") +
                  " average - " +
                  score +
                  "%"
                }
                kind="Prediction"
                data={{
                  inputs: Object.fromEntries(
                    keys.map((k, i) => [k, Number(values[i])]),
                  ),
                  result,
                  demo,
                }}
              />
            )}
          </>
        ) : (
          <p>Run a prediction to see the probability for each class.</p>
        )}
        <p>
          {demo ? "Saved benchmark model" : "Live model"} · Previews do not save
          observations.
        </p>
      </article>
    </div>
  );
}
