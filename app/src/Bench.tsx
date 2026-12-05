import { useState } from "react";
import { analyze, ensureModel } from "./ml/model";

// On-device latency benchmark (proposal: inference time on a mid-range Android phone).
// Open the app with #bench at the end of the address. Runs the full pipeline on the demo image:
// cold model load, 3 warm-up runs, then N timed runs.

type Row = { run: number; inferenceMs: number; totalMs: number };

function stats(xs: number[]) {
  const s = [...xs].sort((a, b) => a - b);
  const q = (p: number) => s[Math.min(s.length - 1, Math.floor(p * (s.length - 1)))];
  const mean = xs.reduce((a, b) => a + b, 0) / xs.length;
  return { median: q(0.5), p90: q(0.9), min: s[0], max: s[s.length - 1], mean };
}

const DEMO = `${import.meta.env.BASE_URL}assets/demo-lesion.png`;

export default function Bench() {
  const [runs, setRuns] = useState(30);
  const [status, setStatus] = useState("Ready");
  const [loadMs, setLoadMs] = useState<number | null>(null);
  const [rows, setRows] = useState<Row[]>([]);
  const [version, setVersion] = useState("");

  const start = async () => {
    setRows([]);
    setStatus("Loading model…");
    const t0 = performance.now();
    const { meta } = await ensureModel();
    setLoadMs(performance.now() - t0);
    setVersion(meta.version ?? "");
    for (let i = 0; i < 3; i++) {
      setStatus(`Warm-up ${i + 1} of 3…`);
      await analyze(DEMO);
    }
    const out: Row[] = [];
    for (let i = 0; i < runs; i++) {
      setStatus(`Run ${i + 1} of ${runs}…`);
      const a = await analyze(DEMO);
      out.push({ run: i + 1, inferenceMs: a.inferenceMs, totalMs: a.totalMs });
      setRows([...out]);
      await new Promise((r) => setTimeout(r, 50));
    }
    setStatus("Done");
  };

  const inf = rows.length ? stats(rows.map((r) => r.inferenceMs)) : null;
  const tot = rows.length ? stats(rows.map((r) => r.totalMs)) : null;
  const report = [
    `DermXplain on-device benchmark`,
    `Date: ${new Date().toISOString()}`,
    `Model: ${version}`,
    `User agent: ${navigator.userAgent}`,
    `CPU threads: ${navigator.hardwareConcurrency}`,
    `Model load (cold, ms): ${loadMs?.toFixed(0) ?? "-"}`,
    inf && `Inference ms (n=${rows.length}): median ${inf.median.toFixed(1)}, p90 ${inf.p90.toFixed(1)}, mean ${inf.mean.toFixed(1)}, min ${inf.min.toFixed(1)}, max ${inf.max.toFixed(1)}`,
    tot && `End-to-end ms incl. preprocessing + Grad-CAM++ (n=${rows.length}): median ${tot.median.toFixed(1)}, p90 ${tot.p90.toFixed(1)}, mean ${tot.mean.toFixed(1)}`,
    "",
    "run,inference_ms,total_ms",
    ...rows.map((r) => `${r.run},${r.inferenceMs.toFixed(2)},${r.totalMs.toFixed(2)}`),
  ]
    .filter(Boolean)
    .join("\n");

  const download = () => {
    const url = URL.createObjectURL(new Blob([report], { type: "text/plain" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "dermxplain-benchmark.txt";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <main id="main-content" className="page bench">
      <h1>On-device benchmark</h1>
      <p>Runs the full analysis on the demo image: cold model load, 3 warm-up runs, then timed runs. Keep the screen on.</p>
      <label>
        Timed runs{" "}
        <select value={runs} onChange={(e) => setRuns(Number(e.target.value))} disabled={status !== "Ready" && status !== "Done"}>
          {[10, 30, 50, 100].map((n) => (
            <option key={n}>{n}</option>
          ))}
        </select>
      </label>{" "}
      <button className="button primary" onClick={start} disabled={status !== "Ready" && status !== "Done"}>
        Start benchmark
      </button>
      <p>
        <strong>Status:</strong> {status}
      </p>
      <pre className="bench-report">{report}</pre>
      {status === "Done" && (
        <button className="button outline" onClick={download}>
          Download results
        </button>
      )}
    </main>
  );
}
