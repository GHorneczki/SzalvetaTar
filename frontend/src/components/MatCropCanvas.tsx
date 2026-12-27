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
  const [imgSize, setImgSize] = useState<{ w: number; h: number }>({ w: 1000, h: 1000 });

  useEffect(() => {
    latestQuadRef.current = quad;
  }, [quad]);

  useEffect(() => {
    let cancelled = false;
    const im = new Image();
    im.onload = () => {
      if (!cancelled && im.naturalWidth > 0 && im.naturalHeight > 0) {
        setImgSize({ w: im.naturalWidth, h: im.naturalHeight });
      }
    };
    im.src = matUrl;
    return () => {
      cancelled = true;
    };
  }, [matUrl]);

  const toNorm = useCallback(
    (clientX: number, clientY: number): [number, number] | null => {
      const svg = svgRef.current;
      if (!svg) return null;
      const ctm = svg.getScreenCTM();
      if (!ctm) return null;
      const pt = new DOMPoint(clientX, clientY).matrixTransform(ctm.inverse());
      return [clamp01(pt.x / imgSize.w), clamp01(pt.y / imgSize.h)];
    },
    [imgSize.h, imgSize.w],
  );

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

  const pts = quad.map(([u, v]) => [u * imgSize.w, v * imgSize.h] as const);
  const polyPoints = pts.map(([x, y]) => `${x},${y}`).join(" ");
  const maskPath = `M 0 0 H ${imgSize.w} V ${imgSize.h} H 0 Z M ${pts[0][0]} ${pts[0][1]} L ${pts[1][0]} ${pts[1][1]} L ${pts[2][0]} ${pts[2][1]} L ${pts[3][0]} ${pts[3][1]} Z`;
  const unit = Math.max(imgSize.w, imgSize.h) / 1000;

  // Highlight which edge becomes the top edge after applying rotationDeg
  const normRot = ((rotationDeg % 360) + 360) % 360;
  const topEdgeIndex = normRot === 90 ? 3 : normRot === 180 ? 2 : normRot === 270 ? 1 : 0;
  const topA = pts[topEdgeIndex];
  const topB = pts[(topEdgeIndex + 1) % 4];

  return (
    <svg
      ref={svgRef}
      className="crop-svg-canvas"
      viewBox={`0 0 ${imgSize.w} ${imgSize.h}`}
      preserveAspectRatio="xMidYMid meet"
      aria-label="Vágókeret szerkesztő"
    >
      <image
        href={matUrl}
        x={0}
        y={0}
        width={imgSize.w}
        height={imgSize.h}
        preserveAspectRatio="none"
      />
      <path d={maskPath} fill="rgba(0, 0, 0, 0.56)" fillRule="evenodd" />
      <polygon
        points={polyPoints}
        fill="none"
        stroke="#ffffff"
        strokeWidth={2.5}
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
            r={30 * unit}
            fill="transparent"
            style={{ cursor: disabled ? "default" : "grab" }}
            onPointerDown={(e) => handlePointerDown(i, e)}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerCancel={handlePointerUp}
          />
          <circle
            cx={x}
            cy={y}
            r={(draggingIndex === i ? 17 : 13) * unit}
            fill="rgba(255, 255, 255, 0.94)"
            stroke="#18181b"
            strokeWidth={2.5}
            vectorEffect="non-scaling-stroke"
            pointerEvents="none"
          />
        </g>
      ))}
    </svg>
  );
}
