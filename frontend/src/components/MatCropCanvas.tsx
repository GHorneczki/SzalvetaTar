import { useCallback, useEffect, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent } from "react";
import type { QuadNorm } from "../types";

interface MatCropCanvasProps {
  matUrl: string;
  quad: QuadNorm;
  rotationDeg: number;
  disabled?: boolean;
  onChange: (nextQuad: QuadNorm) => void;
  onCommit: (nextQuad: QuadNorm) => void;
}

function clamp01(value: number): number {
  return Math.max(0, Math.min(1, value));
}

export default function MatCropCanvas({
  matUrl,
  quad,
  rotationDeg,
  disabled = false,
  onChange,
  onCommit,
}: MatCropCanvasProps) {
  const svgRef = useRef<SVGSVGElement | null>(null);
  const draggingIndexRef = useRef<number | null>(null);
  const latestQuadRef = useRef<QuadNorm>(quad);
  const [draggingIndex, setDraggingIndex] = useState<number | null>(null);

  useEffect(() => {
    latestQuadRef.current = quad;
  }, [quad]);

  const toNorm = useCallback((clientX: number, clientY: number): [number, number] | null => {
    const svg = svgRef.current;
    if (!svg) return null;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return null;
    return [clamp01((clientX - rect.left) / rect.width), clamp01((clientY - rect.top) / rect.height)];
  }, []);

  const handlePointerDown = useCallback(
    (index: number, e: ReactPointerEvent<SVGCircleElement>) => {
      if (disabled) return;
      e.preventDefault();
      e.stopPropagation();
      e.currentTarget.setPointerCapture(e.pointerId);
      draggingIndexRef.current = index;
      setDraggingIndex(index);
    },
    [disabled],
  );

  const handlePointerMove = useCallback(
    (e: ReactPointerEvent<SVGCircleElement>) => {
      const idx = draggingIndexRef.current;
      if (idx === null) return;
      const pt = toNorm(e.clientX, e.clientY);
      if (!pt) return;
      const next = latestQuadRef.current.map((p, i) => (i === idx ? pt : p)) as QuadNorm;
      latestQuadRef.current = next;
      onChange(next);
    },
    [onChange, toNorm],
  );

  const handlePointerUp = useCallback(
    (e: ReactPointerEvent<SVGCircleElement>) => {
      if (draggingIndexRef.current === null) return;
      try {
        e.currentTarget.releasePointerCapture(e.pointerId);
      } catch {
        // ignore if already released
      }
      draggingIndexRef.current = null;
      setDraggingIndex(null);
      onCommit(latestQuadRef.current);
    },
    [onCommit],
  );

  const pts = quad.map(([u, v]) => [u * 1000, v * 1000] as const);
  const polyPoints = pts.map(([x, y]) => `${x},${y}`).join(" ");
  const maskPath = `M 0 0 H 1000 V 1000 H 0 Z M ${pts[0][0]} ${pts[0][1]} L ${pts[1][0]} ${pts[1][1]} L ${pts[2][0]} ${pts[2][1]} L ${pts[3][0]} ${pts[3][1]} Z`;

  // Highlight which edge becomes the top edge after applying rotationDeg
  const normRot = ((rotationDeg % 360) + 360) % 360;
  const topEdgeIndex = normRot === 90 ? 3 : normRot === 180 ? 2 : normRot === 270 ? 1 : 0;
  const topA = pts[topEdgeIndex];
  const topB = pts[(topEdgeIndex + 1) % 4];

  return (
    <div className="crop-svg-frame">
      <img className="stage-media" src={matUrl} alt="Rögzített filc kép" draggable={false} />
      <svg
        ref={svgRef}
        className="crop-svg-overlay"
        viewBox="0 0 1000 1000"
        preserveAspectRatio="none"
        aria-label="Vágókeret szerkesztő"
      >
        <path d={maskPath} fill="rgba(0, 0, 0, 0.56)" fillRule="evenodd" />
        <polygon
          points={polyPoints}
          fill="none"
          stroke="#ffffff"
          strokeWidth={3}
          vectorEffect="non-scaling-stroke"
        />
        <line
          x1={topA[0]}
          y1={topA[1]}
          x2={topB[0]}
          y2={topB[1]}
          stroke="#22c55e"
          strokeWidth={4}
          vectorEffect="non-scaling-stroke"
        />
        {pts.map(([x, y], i) => (
          <g key={i}>
            <circle
              cx={x}
              cy={y}
              r={draggingIndex === i ? 24 : 18}
              fill="rgba(255, 255, 255, 0.92)"
              stroke="#18181b"
              strokeWidth={2.5}
              vectorEffect="non-scaling-stroke"
              style={{ cursor: disabled ? "default" : "grab" }}
              onPointerDown={(e) => handlePointerDown(i, e)}
              onPointerMove={handlePointerMove}
              onPointerUp={handlePointerUp}
              onPointerCancel={handlePointerUp}
            />
          </g>
        ))}
      </svg>
    </div>
  );
}
