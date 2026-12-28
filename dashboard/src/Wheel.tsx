export default function Wheel({ label, angle, tone }: { label: string; angle: number; tone: "driver" | "model" }) {
  return (
    <figure className={`wheel ${tone}`}>
      <svg viewBox="-50 -50 100 100" aria-hidden>
        <g style={{ transform: `rotate(${angle}deg)` }}>
          <circle r="42" />
          <path d="M-41 -4 L-12 -6 Q0 -14 12 -6 L41 -4 M0 8 L0 42" />
          <circle r="9" />
          <line y1="-48" y2="-36" />
        </g>
      </svg>
      <figcaption>{label}<b>{angle >= 0.5 ? "R " : angle <= -0.5 ? "L " : ""}{Math.abs(angle).toFixed(0)}°</b></figcaption>
    </figure>
  );
}
