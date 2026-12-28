import { useEffect, useMemo, useState } from "react";
import Trace from "./Trace";
import Wheel from "./Wheel";

export interface Frame {
  steer: number;
  speed: number;
  boxes: { label: string; score: number; box: number[] }[];
  lanes: number[][];
}
interface Meta {
  epochs: number[];
  clips: { id: string; night: boolean; frames: number }[];
  metrics: {
    train_frames: number;
    held_out_frames: number;
    straight_baseline: { mae: number; turn_mae: number };
    history: { epoch: number; held_out: { mae: number; turn_mae: number } }[];
  };
}

const DEGREES = 360; // steering value 1.0 drawn as this many degrees of wheel
const STRESS = { dark: "Night", fog: "Fog", noise: "Sensor noise" } as const;
type Stress = Record<keyof typeof STRESS, number>;
const CLEAR: Stress = { dark: 0, fog: 0, noise: 0 };

function arc(steer: number) {
  const points = Array.from({ length: 16 }, (_, i) => {
    const t = i / 15;
    return `${320 + steer * 620 * t * t},${478 - 190 * t}`;
  });
  return "M" + points.join("L");
}

const json = async <T,>(url: string): Promise<T> => {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status}`);
  return response.json();
};

export default function App() {
  const [meta, setMeta] = useState<Meta>();
  const [clip, setClip] = useState("");
  const [frames, setFrames] = useState<Frame[]>([]);
  const [epoch, setEpoch] = useState(3);
  const [stress, setStress] = useState<Stress>(CLEAR);
  const [applied, setApplied] = useState<Stress>(CLEAR);
  const [predicted, setPredicted] = useState<number[]>([]);
  const [index, setIndex] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [layers, setLayers] = useState({ path: true, lanes: true, objects: true });
  const [error, setError] = useState("");

  useEffect(() => {
    json<Meta>("/api/meta")
      .then((m) => {
        setMeta(m);
        setClip(m.clips[0].id);
      })
      .catch(() => setError("The API is not reachable"));
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => setApplied(stress), 350);
    return () => window.clearTimeout(timer);
  }, [stress]);

  useEffect(() => {
    if (!clip) return;
    let stale = false;
    setFrames([]);
    setIndex(0);
    json<{ frames: Frame[] }>(`/api/clips/${clip}`).then((c) => !stale && setFrames(c.frames)).catch(() => setError("Could not load the clip"));
    return () => { stale = true; };
  }, [clip]);

  const query = `dark=${applied.dark}&fog=${applied.fog}&noise=${applied.noise}`;

  useEffect(() => {
    if (!clip) return;
    let stale = false;
    setPredicted([]);
    json<number[]>(`/api/clips/${clip}/predictions?epoch=${epoch}&${query}`)
      .then((p) => !stale && (setPredicted(p), setError("")))
      .catch(() => !stale && setError("Could not run the model"));
    return () => { stale = true; };
  }, [clip, epoch, query]);

  useEffect(() => {
    if (!playing || !frames.length) return;
    const timer = window.setInterval(() => setIndex((i) => (i + 1) % frames.length), 220);
    return () => window.clearInterval(timer);
  }, [playing, frames.length]);

  const src = (i: number) => `/api/clips/${clip}/frames/${i}?${query}`;
  useEffect(() => {
    if (!frames.length) return;
    for (let k = 1; k <= 4; k++) new Image().src = src((index + k) % frames.length);
  });

  const clipError = useMemo(() => {
    if (predicted.length !== frames.length || !frames.length) return null;
    return predicted.reduce((sum, p, i) => sum + Math.abs(p - frames[i].steer), 0) / frames.length;
  }, [predicted, frames]);

  if (!meta || !frames.length) return <p className="loading">{error || "Loading the drive"}</p>;
  const frame = frames[index] ?? frames[0];
  const model = predicted[index];
  const held = meta.metrics.history.find((h) => h.epoch === epoch)?.held_out;
  const base = meta.metrics.straight_baseline;

  return (
    <div className="cockpit">
      <header>
        <h1>Drive<em>Mind</em></h1>
        <p>A network learning to steer from one camera, trained on {meta.metrics.train_frames.toLocaleString()} recorded CARLA frames</p>
        <nav aria-label="Drive">
          {meta.clips.map((c, i) => (
            <button key={c.id} className={clip === c.id ? "on" : ""} onClick={() => setClip(c.id)}>Unseen drive {i + 1}</button>
          ))}
        </nav>
      </header>

      <main>
        <section className="stage">
          <svg viewBox="0 0 640 480" role="img" aria-label="Front camera with model overlays">
            <image href={src(index)} width="640" height="480" />
            {layers.lanes && frame.lanes.map((l, i) => <line key={i} className="lane" x1={l[0]} y1={l[1]} x2={l[2]} y2={l[3]} />)}
            {layers.objects && frame.boxes.map((b, i) => (
              <g key={i} className="object">
                <rect x={b.box[0]} y={b.box[1]} width={b.box[2] - b.box[0]} height={b.box[3] - b.box[1]} />
                <text x={b.box[0]} y={b.box[1] - 4}>{b.label} {Math.round(b.score * 100)}%</text>
              </g>
            ))}
            {layers.path && <path className="path driver" d={arc(frame.steer)} />}
            {layers.path && model !== undefined && <path className="path model" d={arc(model)} />}
          </svg>
          <div className="controls">
            <button className="play" onClick={() => setPlaying(!playing)}>{playing ? "Pause" : "Play"}</button>
            {(Object.keys(layers) as (keyof typeof layers)[]).map((k) => (
              <button key={k} aria-pressed={layers[k]} className={layers[k] ? "on" : ""} onClick={() => setLayers({ ...layers, [k]: !layers[k] })}>{k}</button>
            ))}
            <span>frame {index + 1} of {frames.length}</span>
          </div>
        </section>

        <aside>
          <div className="wheels">
            <Wheel label="Recorded driver" angle={frame.steer * DEGREES} tone="driver" />
            <Wheel label="Model" angle={(model ?? 0) * DEGREES} tone="model" />
          </div>
          <p className="speed"><b>{Math.round(frame.speed)}</b> km/h</p>

          <h2>How long it has trained</h2>
          <div className="epochs">
            {meta.epochs.map((e) => (
              <button key={e} className={epoch === e ? "on" : ""} onClick={() => setEpoch(e)}>
                <b>{e}</b>{e === 0 ? "untrained" : e === 1 ? "pass" : "passes"}
              </button>
            ))}
          </div>
          <dl>
            <div><dt>Error on this drive</dt><dd>{clipError === null ? "..." : (clipError * DEGREES).toFixed(1) + "°"}</dd></div>
            <div><dt>Error in turns, unseen data</dt><dd>{held ? (held.turn_mae * DEGREES).toFixed(1) + "°" : "-"}</dd></div>
            <div><dt>Same, if it never steered</dt><dd>{(base.turn_mae * DEGREES).toFixed(1)}°</dd></div>
          </dl>

          <h2>Make it harder</h2>
          {(Object.keys(STRESS) as (keyof Stress)[]).map((k) => (
            <label key={k}>
              {STRESS[k]}<output>{Math.round(stress[k] * 100)}%</output>
              <input type="range" min={0} max={1} step={0.05} value={stress[k]} onChange={(e) => setStress({ ...stress, [k]: +e.target.value })} />
            </label>
          ))}
          <button className="clear" onClick={() => setStress(CLEAR)}>Clear conditions</button>
          {error && <p className="error">{error}</p>}
        </aside>

        <Trace frames={frames} predicted={predicted} index={index} scale={DEGREES} onSeek={(i) => { setPlaying(false); setIndex(i); }} />
      </main>
    </div>
  );
}
