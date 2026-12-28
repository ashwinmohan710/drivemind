import type { Frame } from "./App";

const W = 1200;
const H = 130;

export default function Trace({ frames, predicted, index, scale, onSeek }: {
  frames: Frame[];
  predicted: number[];
  index: number;
  scale: number;
  onSeek: (i: number) => void;
}) {
  const peak = Math.max(0.1, ...frames.map((f) => Math.abs(f.steer)), ...predicted.map(Math.abs));
  const x = (i: number) => (i / Math.max(1, frames.length - 1)) * W;
  const y = (v: number) => H / 2 - (v / peak) * (H / 2 - 8);
  const line = (values: number[]) => values.map((v, i) => `${x(i)},${y(v)}`).join(" ");
  const seek = (e: React.PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    const share = Math.min(1, Math.max(0, (e.clientX - box.left) / box.width));
    onSeek(Math.round(share * (frames.length - 1)));
  };

  return (
    <section className="trace">
      <h2>Steering over the whole drive <span><i className="driver" />driver <i className="model" />model, peak {Math.round(peak * scale)}°. Click to jump.</span></h2>
      <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" onPointerDown={seek} onPointerMove={(e) => e.buttons === 1 && seek(e)} role="img" aria-label="Recorded and predicted steering">
        <line className="zero" x1="0" x2={W} y1={H / 2} y2={H / 2} />
        <polyline className="driver" points={line(frames.map((f) => f.steer))} />
        <polyline className="model" points={line(predicted)} />
        <line className="head" x1={x(index)} x2={x(index)} y1="0" y2={H} />
      </svg>
    </section>
  );
}
