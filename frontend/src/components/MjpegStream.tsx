import { useLayoutEffect, useRef } from "react";

export const STREAM_CLIENT_ID =
  Math.random().toString(36).slice(2, 10) + Date.now().toString(36);

interface MjpegStreamProps {
  src: string;
  alt: string;
  className?: string;
}

export default function MjpegStream({ src, alt, className }: MjpegStreamProps) {
  const imgRef = useRef<HTMLImageElement | null>(null);

  useLayoutEffect(() => {
    const el = imgRef.current;
    if (!el) return;

    const releaseStream = () => {
      el.src = "";
      el.removeAttribute("src");
    };

    el.src = src;
    window.addEventListener("pagehide", releaseStream);
    window.addEventListener("beforeunload", releaseStream);
    return () => {
      window.removeEventListener("pagehide", releaseStream);
      window.removeEventListener("beforeunload", releaseStream);
      releaseStream();
    };
  }, [src]);

  return <img ref={imgRef} className={className} alt={alt} draggable={false} />;
}
