import { useRef } from "react";
import { api } from "../api";
import { PLAN_SAVE_DEBOUNCE_MS } from "../constants";

type NoteSlot = {
  projectId: string;
  takeId: string;
  notes?: string;
  timer?: ReturnType<typeof setTimeout>;
  flight?: Promise<void>;
  keepalive?: boolean;
};

export function useTakeNotes({
  getProjectId,
  onNotesChange,
  onError,
}: {
  getProjectId: () => string | null;
  onNotesChange: (takeId: string, notes: string) => void;
  onError: (message: string) => void;
}) {
  const slots = useRef(new Map<string, NoteSlot>());
  const reads = useRef(new Set<{ projectId: string; ids: Set<string> }>());

  function beginNoteRead(projectId: string) {
    const ids = new Set(
      Array.from(slots.current.values())
        .filter((slot) => slot.projectId === projectId)
        .map((slot) => slot.takeId),
    );
    const read = { projectId, ids };
    reads.current.add(read);
    return { ids, end: () => reads.current.delete(read) };
  }

  const keyFor = (projectId: string, takeId: string) => JSON.stringify([projectId, takeId]);

  async function flush(key: string, slot: NoteSlot, opts?: { keepalive?: boolean }): Promise<void> {
    if (opts?.keepalive) {
      slot.keepalive = true;
      if (slot.flight && slot.notes !== undefined) {
        api
          .patchTake(slot.projectId, slot.takeId, { notes: slot.notes }, { keepalive: true })
          .catch(() => {});
      }
    }
    while (slots.current.get(key) === slot) {
      if (slot.timer !== undefined) clearTimeout(slot.timer);
      slot.timer = undefined;
      if (slot.flight) {
        await slot.flight;
        continue;
      }
      const notes = slot.notes;
      if (notes === undefined) {
        slots.current.delete(key);
        return;
      }
      delete slot.notes;
      slot.flight = api
        .patchTake(
          slot.projectId,
          slot.takeId,
          { notes },
          slot.keepalive ? { keepalive: true } : undefined,
        )
        .then(() => {})
        .catch((err: unknown) => {
          if (slot.notes === undefined) slot.notes = notes;
          throw err;
        })
        .finally(() => {
          slot.flight = undefined;
        });
      await slot.flight;
    }
  }

  async function flushTakeNotes(takeId: string, opts?: { keepalive?: boolean }): Promise<void> {
    const projectId = getProjectId();
    if (!projectId) return;
    const key = keyFor(projectId, takeId);
    const slot = slots.current.get(key);
    if (slot) await flush(key, slot, opts);
  }

  async function flushAllPendingTakeNotes(opts?: { keepalive?: boolean }): Promise<void> {
    while (slots.current.size) {
      await Promise.all(Array.from(slots.current, ([key, slot]) => flush(key, slot, opts)));
    }
  }

  function saveTakeNotes(takeId: string, notes: string): void {
    const projectId = getProjectId();
    if (!projectId) return;
    for (const read of reads.current) {
      if (read.projectId === projectId) read.ids.add(takeId);
    }
    onNotesChange(takeId, notes);
    const key = keyFor(projectId, takeId);
    const slot: NoteSlot = slots.current.get(key) ?? { projectId, takeId };
    slots.current.set(key, slot);
    slot.notes = notes;
    if (slot.timer !== undefined) clearTimeout(slot.timer);
    slot.timer = setTimeout(() => {
      flush(key, slot).catch((err) => {
        if (getProjectId() === projectId && slots.current.get(key) === slot) onError(String(err));
      });
    }, PLAN_SAVE_DEBOUNCE_MS);
  }

  function reset(): void {
    for (const slot of slots.current.values()) {
      if (slot.timer !== undefined) clearTimeout(slot.timer);
    }
    slots.current.clear();
  }

  return { saveTakeNotes, flushTakeNotes, flushAllPendingTakeNotes, beginNoteRead, reset };
}
