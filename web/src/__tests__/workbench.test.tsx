import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { api } from "../api";
import {
  createMockLyreServer,
  makeProjectDetail,
  makeProjectSummary,
  makeTake,
  makeTakes,
} from "../test/mockServer";
import { renderOpenedProject, type OpenedProject } from "../test/renderApp";

const waveform = vi.hoisted(() => ({
  playPause: vi.fn(() => Promise.resolve()),
}));

vi.mock("wavesurfer.js", () => ({
  default: {
    create: () => ({
      on: () => {},
      destroy: () => {},
      playPause: waveform.playPause,
    }),
  },
}));

vi.mock("wavesurfer.js/plugins/regions", () => ({
  default: {
    create: () => ({
      on: () => {},
      getRegions: () => [],
      enableDragSelection: () => {},
      addRegion: () => {},
    }),
  },
}));

let app: OpenedProject | undefined;

afterEach(() => {
  app?.cleanup();
  app = undefined;
  waveform.playPause.mockClear();
  cleanup();
});

describe("Resonance Workbench interactions", () => {
  it("keeps the previous project's controls out of a pending project switch", async () => {
    const server = createMockLyreServer();
    const next = makeProjectDetail([makeTake("only-b", 34)]);
    next.project = { ...next.project, id: "proj-b", title: "Second project" };
    server.state.projects.push(
      makeProjectSummary({ id: next.project.id, title: next.project.title }),
    );
    server.install();
    const original = api.getProject;
    let release!: () => void;
    const waiting = new Promise<void>((resolve) => {
      release = resolve;
    });
    const read = vi.spyOn(api, "getProject").mockImplementation(async (id) => {
      if (id !== next.project.id) return original(id);
      await waiting;
      return next;
    });
    const urls = vi.spyOn(api, "takeAudioUrl");
    const mounted = render(<App />);
    try {
      fireEvent.click(await screen.findByRole("button", { name: "Open Test Song" }));
      await screen.findByRole("heading", { name: "Test Song" });
      expect(screen.getByRole("listitem", { name: /seed 1001/ })).toBeTruthy();
      fireEvent.click(screen.getByRole("button", { name: "Open Second project" }));
      await screen.findByText("Project details aren’t available yet.");
      expect(screen.queryByRole("button", { name: "Cover" })).toBeNull();
      expect(screen.queryByRole("listitem", { name: /seed 1001/ })).toBeNull();
      fireEvent.keyDown(window, { key: "ArrowDown" });
      fireEvent.keyDown(window, { key: "g" });
      await act(async () => {
        release();
      });
      await screen.findByRole("heading", { name: "Second project" });
      expect(server.jobRequests()).toHaveLength(0);
      expect(
        urls.mock.calls.some(([project, take]) => project === "proj-b" && take !== "only-b"),
      ).toBe(false);
      fireEvent.click(screen.getByRole("listitem", { name: /seed 1034/ }));
      fireEvent.click(screen.getByRole("button", { name: "Cover" }));
      await waitFor(() => expect(server.jobRequests("cover")).toHaveLength(1));
      expect(server.jobRequests("cover")[0]).toMatchObject({
        url: "/api/projects/proj-b/jobs",
        body: { source_take_id: "only-b" },
      });
    } finally {
      release();
      mounted.unmount();
      read.mockRestore();
      urls.mockRestore();
      server.uninstall();
    }
  });

  it("auto-selects the active take and routes Space to the selected waveform transport", async () => {
    app = await renderOpenedProject({ takes: makeTakes(2) });
    const active = screen.getByRole("listitem", { name: /seed 1001/ });
    expect(active.className).toMatch(/active-take/);
    expect(active.className).toMatch(/selected/);

    fireEvent.keyDown(window, { key: " ", code: "Space" });
    expect(waveform.playPause).toHaveBeenCalledTimes(1);
  });

  it("exposes Takes and Style Packs as an accessible tab pair", async () => {
    app = await renderOpenedProject();
    const takes = screen.getByRole("tab", { name: /Takes/ });
    const styles = screen.getByRole("tab", { name: /Style packs/ });
    expect(takes.getAttribute("aria-selected")).toBe("true");

    fireEvent.click(styles);
    expect(styles.getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("button", { name: "Train style pack" })).toBeTruthy();

    fireEvent.click(takes);
    expect(takes.getAttribute("aria-selected")).toBe("true");
  });

  it.each(["success", "error"] as const)(
    "ignores a late %s from an earlier visit to the same project",
    async (outcome) => {
      const server = createMockLyreServer();
      const first = makeProjectDetail([makeTake("obsolete", 71)]);
      const latest = makeProjectDetail([makeTake("current", 72)]);
      latest.plan.query = "current plan";
      const other = makeProjectDetail([]);
      other.project = { ...other.project, id: "proj-b", title: "Second project" };
      server.state.projects.push(
        makeProjectSummary({ id: other.project.id, title: other.project.title }),
      );
      server.install();
      let release!: () => void;
      const waiting = new Promise<void>((resolve) => {
        release = resolve;
      });
      let visits = 0;
      const read = vi.spyOn(api, "getProject").mockImplementation(async (id) => {
        if (id === other.project.id) return other;
        if (++visits > 1) return latest;
        await waiting;
        if (outcome === "error") throw new Error("previous visit failed");
        return first;
      });
      const mounted = render(<App />);
      try {
        const openA = await screen.findByRole("button", { name: "Open Test Song" });
        fireEvent.click(openA);
        await waitFor(() => expect(visits).toBe(1));
        fireEvent.click(screen.getByRole("button", { name: "Open Second project" }));
        await screen.findByRole("heading", { name: "Second project" });
        fireEvent.click(screen.getByRole("button", { name: "Open Test Song" }));
        const current = await screen.findByRole("listitem", { name: /seed 1072/ });
        const prompt = screen.getByPlaceholderText(
          "Describe the song you want to explore...",
        ) as HTMLTextAreaElement;
        expect(prompt.value).toBe("current plan");
        await act(async () => {
          release();
        });
        expect(screen.queryByRole("listitem", { name: /seed 1071/ })).toBeNull();
        expect(screen.getByRole("listitem", { name: /seed 1072/ })).toBe(current);
        expect(current.className).toContain("selected");
        expect(prompt.value).toBe("current plan");
        expect(screen.queryByText(/previous visit failed/)).toBeNull();
      } finally {
        release();
        mounted.unmount();
        read.mockRestore();
        server.uninstall();
      }
    },
  );

  it("announces plan autosave progress and completion", async () => {
    app = await renderOpenedProject();
    fireEvent.change(screen.getByPlaceholderText("Describe the song you want to explore..."), {
      target: { value: "a restrained chamber pulse" },
    });
    expect(screen.getByText("Saving...")).toBeTruthy();
    await screen.findByText("Saved");
  });

  it("uploads through the keyboard-accessible file picker", async () => {
    app = await renderOpenedProject({ takes: makeTakes(1) });
    const file = new File(["RIFF....WAVEfmt "], "picker-source.wav", {
      type: "audio/wav",
    });
    fireEvent.change(screen.getByLabelText("Choose audio source"), {
      target: { files: [file] },
    });

    await screen.findByText("picker-source.wav");
    expect(
      app.server.requests.some(
        (request) => request.method === "POST" && request.url.endsWith("/uploads"),
      ),
    ).toBe(true);
    expect(screen.getByRole("listitem", { name: /seed 1001/ }).className).not.toMatch(/selected/);
  });

  it("commits project-title edits with Enter and restores edits with Escape", async () => {
    app = await renderOpenedProject();
    fireEvent.click(screen.getByTitle("Edit project title"));
    const input = screen.getByLabelText("Project title") as HTMLInputElement;
    fireEvent.change(input, { target: { value: "Resonant Study" } });
    fireEvent.keyDown(input, { key: "Enter" });
    fireEvent.blur(input);

    await waitFor(() => {
      expect(
        app!.server.requests.filter(
          (request) =>
            request.method === "PATCH" &&
            request.url === "/api/projects/proj-1" &&
            (request.body as { title?: string }).title === "Resonant Study",
        ),
      ).toHaveLength(1);
    });
    await screen.findByRole("heading", { name: "Resonant Study" });

    fireEvent.click(screen.getByTitle("Edit project title"));
    const secondInput = screen.getByLabelText("Project title") as HTMLInputElement;
    fireEvent.change(secondInput, { target: { value: "Discard this" } });
    fireEvent.keyDown(secondInput, { key: "Escape" });
    expect(screen.getByRole("heading", { name: "Resonant Study" })).toBeTruthy();
  });

  it("closes confirmation with Escape and restores focus to its trigger", async () => {
    app = await renderOpenedProject();
    const library = screen.getByRole("complementary", { name: "Project library" });
    const trigger = within(library).getByRole("button", { name: "Delete Test Song" });
    trigger.focus();
    fireEvent.click(trigger);
    expect(screen.getByRole("alertdialog", { name: /Delete.*Test Song/ })).toBeTruthy();

    fireEvent.keyDown(window, { key: "Escape" });
    await waitFor(() => expect(screen.queryByRole("alertdialog")).toBeNull());
    await waitFor(() => expect(document.activeElement).toBe(trigger));
    expect(app.server.requests.some((request) => request.method === "DELETE")).toBe(false);
  });
});
