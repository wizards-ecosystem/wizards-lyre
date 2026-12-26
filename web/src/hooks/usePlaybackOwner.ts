import { useCallback, useEffect, useRef } from "react";

export function usePlaybackOwner() {
  const registered = useRef(new Set<HTMLMediaElement>());

  const onPlay = useCallback((event: Event) => {
    const started = event.target;
    if (!(started instanceof HTMLMediaElement)) return;
    const others = new Set(registered.current);
    document.querySelectorAll<HTMLMediaElement>("audio, video").forEach((el) => others.add(el));
    for (const el of others) {
      if (el !== started && !el.paused) el.pause();
    }
  }, []);

  useEffect(() => {
    document.addEventListener("play", onPlay, true);
    return () => document.removeEventListener("play", onPlay, true);
  }, [onPlay]);

  // WaveSurfer keeps its audio inside a shadow root. Neither its play event
  // nor the element itself is visible to the document listener and query.
  const register = useCallback(
    (el: HTMLMediaElement) => {
      registered.current.add(el);
      el.addEventListener("play", onPlay);
      return () => {
        el.removeEventListener("play", onPlay);
        registered.current.delete(el);
      };
    },
    [onPlay],
  );

  return { register };
}

/** Clamp a playhead carried from one take to another of a different length
 *  (A/B switching). Stays a moment short of the end so the target does not
 *  finish the instant it starts. */
export function clampPlayhead(time: number, duration: number): number {
  if (!Number.isFinite(duration) || duration <= 0) return 0;
  return Math.max(0, Math.min(time, Math.max(duration - 0.05, 0)));
}
