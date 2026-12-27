import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { useState } from "react";
import { describe, expect, it, vi } from "vitest";
import { AdvancedCommandEditor } from "@/components/AdvancedCommandEditor";
import { ModelScalingTab } from "@/components/ModelScalingTab";
import { TooltipProvider } from "@/components/ui/tooltip";
import { createSnapshot } from "./fixtures";

function HarnessAdvancedEditor({
  initialExtraLlama = "--n-gpu-layers 999 --jinja",
  enableVision = false,
}: {
  initialExtraLlama?: string;
  enableVision?: boolean;
} = {}) {
  const [extraVllm, setExtraVllm] = useState("--gpu-memory-utilization 0.92 --enable-chunked-prefill");
  const [extraLlama, setExtraLlama] = useState(initialExtraLlama);
  const [extraPoly, setExtraPoly] = useState("--kv q8_0");
  const [engine, setEngine] = useState<"vllm" | "sglang" | "llama_cpp" | "polystrata">("vllm");

  return (
    <TooltipProvider>
      <button type="button" onClick={() => setEngine("llama_cpp")}>
        Switch to Llama
      </button>
      <button type="button" onClick={() => setEngine("polystrata")}>
        Switch to PolyStrata
      </button>
      <AdvancedCommandEditor
        engine={engine}
        engineDisplayShort={
          engine === "llama_cpp" ? "llama.cpp" : engine === "polystrata" ? "PolyStrata" : "vLLM"
        }
        extraVllmArgs={extraVllm}
        extraSglangArgs="--mem-fraction-static 0.88"
        extraLlamaArgs={extraLlama}
        extraPolystrataArgs={extraPoly}
        enableVision={enableVision}
        onUpdateEngineExtraArgs={(target, next) => {
          if (target === "vllm") setExtraVllm(next);
          if (target === "llama_cpp") setExtraLlama(next);
          if (target === "polystrata") setExtraPoly(next);
        }}
        advancedOpen={true}
        onToggleAdvanced={() => {}}
        flagsRefOpen={false}
        onToggleFlagsRef={() => {}}
        schema={null}
        schemaLoading={false}
        commandDirty={false}
        commandStatus="idle"
        commandError={null}
        commandValidating={false}
        launchCommandText="vllm serve Qwen/Qwen3-27B-FP8"
        onChangeLaunchCommand={() => {}}
        onValidateCommand={() => {}}
        onResetCommand={() => {}}
      />
      <output data-testid="vllm-raw">{extraVllm}</output>
      <output data-testid="llama-raw">{extraLlama}</output>
      <output data-testid="poly-raw">{extraPoly}</output>
    </TooltipProvider>
  );
}

describe("AdvancedCommandEditor numeric drafts and ModelScalingTab fixes", () => {
  it("allows clearing numeric engine flags without snapping back and clamps on blur", () => {
    render(<HarnessAdvancedEditor />);

    const gpuUtil = screen.getByLabelText(/GPU Memory Utilization/i) as HTMLInputElement;
    expect(gpuUtil.value).toBe("0.92");

    fireEvent.focus(gpuUtil);
    fireEvent.change(gpuUtil, { target: { value: "" } });
    // Stays blank while editing instead of snapping back to 0.92
    expect(gpuUtil.value).toBe("");

    fireEvent.change(gpuUtil, { target: { value: "1.5" } });
    expect(gpuUtil.value).toBe("1.5");

    // Blur clamps to 0.98 and commits to extraVllmArgs
    fireEvent.blur(gpuUtil);
    expect(gpuUtil.value).toBe("0.98");
    expect(screen.getByTestId("vllm-raw").textContent).toContain("--gpu-memory-utilization 0.98");

    // Switch to llama.cpp and test --n-gpu-layers draft & blur fallback
    fireEvent.click(screen.getByRole("button", { name: /Switch to Llama/i }));
    const ngl = screen.getByLabelText(/GPU Layers/i) as HTMLInputElement;
    expect(ngl.value).toBe("999");

    fireEvent.focus(ngl);
    fireEvent.change(ngl, { target: { value: "" } });
    expect(ngl.value).toBe("");
    fireEvent.blur(ngl);
    expect(ngl.value).toBe("999");

    // Test --reasoning-budget, --presence-penalty, --batch-size, --ubatch-size, and mutual exclusion between --n-cpu-moe and --cpu-moe
    const budget = screen.getByLabelText(/Reasoning Budget/i) as HTMLInputElement;
    fireEvent.change(budget, { target: { value: "2048" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--reasoning-budget 2048");

    const presence = screen.getByLabelText(/Presence Penalty/i) as HTMLInputElement;
    fireEvent.change(presence, { target: { value: "1.0" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--presence-penalty 1.0");

    const batchSize = screen.getByLabelText(/^Batch Size/i) as HTMLInputElement;
    fireEvent.change(batchSize, { target: { value: "2048" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--batch-size 2048");

    const ubatchSize = screen.getByLabelText(/Micro-Batch Size/i) as HTMLInputElement;
    fireEvent.change(ubatchSize, { target: { value: "64" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--ubatch-size 64");

    const imageMaxTokens = screen.getByLabelText(/Image Max Tokens/i) as HTMLInputElement;
    fireEvent.change(imageMaxTokens, { target: { value: "4096" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--image-max-tokens 4096");

    fireEvent.click(screen.getByLabelText(/Unified KV Pool/i));
    expect(screen.getByTestId("llama-raw").textContent).toContain("--kv-unified");

    const cacheRam = screen.getByLabelText(/RAM Prompt Cache/i) as HTMLInputElement;
    fireEvent.change(cacheRam, { target: { value: "65536" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--cache-ram 65536");

    fireEvent.click(screen.getByLabelText(/Drop Prior Reasoning/i));
    expect(screen.getByTestId("llama-raw").textContent).toContain("--no-reasoning-preserve");

    const nCpuMoe = screen.getByLabelText(/CPU MoE Layers/i) as HTMLInputElement;
    fireEvent.change(nCpuMoe, { target: { value: "16" } });
    expect(screen.getByTestId("llama-raw").textContent).toContain("--n-cpu-moe 16");
    fireEvent.click(screen.getByLabelText(/All MoE Experts on CPU/i));
    expect(screen.getByTestId("llama-raw").textContent).toContain("--cpu-moe");
    expect(screen.getByTestId("llama-raw").textContent).not.toContain("--n-cpu-moe");

    // Switch to PolyStrata and toggle --basinkv and --vram-pool
    fireEvent.click(screen.getByRole("button", { name: /Switch to PolyStrata/i }));
    const basin = screen.getByLabelText(/Basin KV Compression/i);
    fireEvent.click(basin);
    expect(screen.getByTestId("poly-raw").textContent).toContain("--basinkv");
    fireEvent.click(screen.getByLabelText(/Pre-allocate VRAM Pool/i));
    expect(screen.getByTestId("poly-raw").textContent).toContain("--vram-pool");
  });

  it("does not fire redundant /api/concurrency/preview on mount, awaits onSaved before onRestartEngine, and strips L4/T4 for high-VRAM vLLM save", async () => {
    const base = createSnapshot();
    const snapshot = createSnapshot({
      config: {
        engine: "vllm",
        gpu_chain: ["G4", "L4", "T4"],
      },
      concurrency: {
        ...base.concurrency,
        by_gpu: { G4: 8, H100: 6, A100: 6 },
      },
      state: {
        ...base.state,
        sessions: [{ name: "llm-studio-main", endpoint: "ep-1", hardware: "G4" }],
      },
    });

    const events: string[] = [];
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async (input, init) => {
      const url = typeof input === "string" ? input : input.toString();
      if (url === "/api/config") {
        events.push(`config:${String(init?.body ?? "")}`);
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      if (url === "/api/concurrency/preview") {
        events.push("preview");
        return new Response(JSON.stringify(snapshot.concurrency), { status: 200 });
      }
      return new Response(JSON.stringify({ ok: true }), { status: 200 });
    });

    const onSaved = vi.fn(async () => {
      await new Promise((r) => setTimeout(r, 20));
      events.push("onSaved-done");
    });
    const onRestartEngine = vi.fn(async () => {
      events.push("onRestartEngine");
    });
    const onToast = vi.fn();

    render(
      <TooltipProvider>
        <ModelScalingTab
          snapshot={snapshot}
          onSaved={onSaved}
          onRestartEngine={onRestartEngine}
          onToast={onToast}
        />
      </TooltipProvider>
    );

    // Wait past the 250ms debounce window — zero redundant preview calls on mount!
    await new Promise((r) => setTimeout(r, 320));
    expect(fetchSpy).not.toHaveBeenCalledWith("/api/concurrency/preview", expect.anything());

    fireEvent.click(screen.getByRole("button", { name: /Save & Apply to Live vLLM/i }));

    await waitFor(() => {
      expect(onRestartEngine).toHaveBeenCalledTimes(1);
    });

    // onSaved MUST complete before onRestartEngine runs
    const savedIdx = events.indexOf("onSaved-done");
    const restartIdx = events.indexOf("onRestartEngine");
    expect(savedIdx).toBeGreaterThan(-1);
    expect(restartIdx).toBeGreaterThan(savedIdx);

    // L4 and T4 were stripped from gpu_chain when saving vLLM whose preview does not fit L4/T4
    const configEvent = events.find((e) => e.startsWith("config:"));
    expect(configEvent).toBeDefined();
    const sentPayload = JSON.parse(configEvent!.slice("config:".length)) as { gpu_chain: string[] };
    expect(sentPayload.gpu_chain).toEqual(["G4"]);
  });

  it("shows llama.cpp #35476 warning only when enableVision and draft-dflash2 are both active", () => {
    const { rerender } = render(
      <HarnessAdvancedEditor
        initialExtraLlama="--n-gpu-layers 999 --jinja --spec-type draft-dflash2"
        enableVision={false}
      />
    );
    fireEvent.click(screen.getByRole("button", { name: /Switch to Llama/i }));
    expect(screen.queryByText(/llama\.cpp#35476/i)).toBeNull();

    rerender(
      <HarnessAdvancedEditor
        initialExtraLlama="--n-gpu-layers 999 --jinja --spec-type draft-dflash2"
        enableVision={true}
      />
    );
    expect(screen.getByText(/llama\.cpp#35476/i)).toBeTruthy();
  });
});
