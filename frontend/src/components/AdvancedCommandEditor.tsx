import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Loader2,
  RotateCcw,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Terminal,
} from "lucide-react";
import type { EngineId, LaunchCommandSchema } from "@/types";
import {
  formatFlagConstraint,
  getExtraFlagValue,
  hasExtraBoolFlag,
  updateExtraBoolFlag,
  updateExtraValueFlag,
} from "@/lib/launchArgs";
import type { ToastVariant } from "@/lib/toast";
import { useCopyFeedback } from "@/lib/useCopyFeedback";
import { clampNum } from "@/components/CostGuardPanel";
import { Alert } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardIcon, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Switch } from "@/components/ui/switch";
import { ActionTooltip } from "@/components/ui/tooltip";

const SENTINEL_NONE = "__none__";
const SENTINEL_AUTO = "__auto__";

function FlagSelect({
  id,
  label,
  value,
  emptySentinel,
  options,
  onChange,
}: {
  id: string;
  label: string;
  value: string;
  emptySentinel?: string;
  options: Array<{ value: string; label: string }>;
  onChange: (nextVal: string) => void;
}) {
  const selectVal = value === "" && emptySentinel ? emptySentinel : value;
  return (
    <div className="flex flex-col gap-1.5">
      <FieldLabel htmlFor={id} label={label} />
      <Select
        value={selectVal}
        onValueChange={(v) => onChange(emptySentinel && v === emptySentinel ? "" : v)}
      >
        <SelectTrigger id={id} className="font-mono">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectGroup>
            {options.map((opt) => (
              <SelectItem key={opt.value} value={opt.value} className="font-mono">
                {opt.label}
              </SelectItem>
            ))}
          </SelectGroup>
        </SelectContent>
      </Select>
    </div>
  );
}

/**
 * Two-line field label: title on top, the trailing "(…)" part (flag, range or hint) in mono underneath.
 * Every field gets both lines, so inputs in a row stay aligned however long a label is.
 */
function FieldLabel({ htmlFor, label }: { htmlFor: string; label: string }) {
  const m = label.match(/^(.*?)\s*\(([^()]*)\)\s*$/);
  const title = m ? m[1] : label;
  const hint = m ? m[2] : "";
  return (
    <Label htmlFor={htmlFor} className="flex min-w-0 flex-col items-start gap-0.5" title={label}>
      <span className="w-full truncate text-xs font-medium text-foreground">{title}</span>
      <span className="w-full truncate font-mono text-[11px] font-normal text-muted-foreground">
        {hint || "\u00a0"}
      </span>
    </Label>
  );
}

function FlagSwitchCard({
  id,
  title,
  flag,
  checked,
  onCheckedChange,
}: {
  id: string;
  title: string;
  flag: string;
  checked: boolean;
  onCheckedChange: (checked: boolean) => void;
}) {
  return (
    <div className="flex items-center justify-between gap-3 rounded-lg border border-border bg-muted/20 px-3.5 py-2.5">
      <Label htmlFor={id} className="flex flex-col gap-0.5 cursor-pointer min-w-0">
        <span className="text-xs font-medium text-foreground">{title}</span>
        <span className="text-[11px] font-normal text-muted-foreground font-mono truncate">{flag}</span>
      </Label>
      <Switch id={id} checked={checked} onCheckedChange={onCheckedChange} />
    </div>
  );
}

function NumericFlagInput({
  id,
  label,
  value,
  fallback,
  min,
  max,
  step,
  roundInt = false,
  onCommit,
}: {
  id: string;
  label: string;
  value: string;
  fallback: number;
  min: number;
  max: number;
  step?: number;
  roundInt?: boolean;
  onCommit: (nextValue: string) => void;
}) {
  const [draft, setDraft] = useState(value);
  const focusedRef = useRef(false);

  useEffect(() => {
    if (!focusedRef.current) {
      setDraft(value);
    }
  }, [value]);

  return (
    <div className="flex flex-col gap-1.5">
      <FieldLabel htmlFor={id} label={label} />
      <Input
        id={id}
        type="number"
        step={step}
        min={min}
        max={max}
        className="font-mono text-xs"
        value={draft}
        onFocus={() => {
          focusedRef.current = true;
        }}
        onChange={(e) => {
          const next = e.target.value;
          setDraft(next);
          const trimmed = next.trim();
          if (trimmed === "") return;
          const num = Number(trimmed);
          if (Number.isFinite(num) && num >= min && num <= max && (!roundInt || Number.isInteger(num))) {
            onCommit(trimmed);
          }
        }}
        onBlur={() => {
          focusedRef.current = false;
          const clamped = clampNum(draft, fallback, min, max, roundInt);
          const clampedStr = String(clamped);
          setDraft(clampedStr);
          if (clampedStr !== value) {
            onCommit(clampedStr);
          }
        }}
      />
    </div>
  );
}

interface AdvancedCommandEditorBodyProps {
  engine: EngineId;
  engineDisplayShort: string;
  extraVllmArgs: string;
  extraSglangArgs: string;
  extraLlamaArgs: string;
  extraPolystrataArgs?: string;
  enableVision?: boolean;
  onUpdateEngineExtraArgs: (targetEngine: EngineId, nextRaw: string) => void;
  flagsRefOpen: boolean;
  onToggleFlagsRef: () => void;
  schema: LaunchCommandSchema | null;
  schemaLoading: boolean;
  commandStatus: "idle" | "unvalidated" | "valid" | "invalid";
  commandError: string | null;
  commandValidating: boolean;
  launchCommandText: string;
  onChangeLaunchCommand: (next: string) => void;
  onValidateCommand: () => void;
  onResetCommand: () => void;
  onToast?: (msg: string, variant?: ToastVariant) => void;
}

function AdvancedCommandEditorBody({
  engine,
  engineDisplayShort,
  extraVllmArgs,
  extraSglangArgs,
  extraLlamaArgs,
  extraPolystrataArgs = "",
  enableVision = false,
  onUpdateEngineExtraArgs,
  flagsRefOpen,
  onToggleFlagsRef,
  schema,
  schemaLoading,
  commandStatus,
  commandError,
  commandValidating,
  launchCommandText,
  onChangeLaunchCommand,
  onValidateCommand,
  onResetCommand,
  onToast,
}: AdvancedCommandEditorBodyProps) {
  const { copiedKey, copy: copyWithFeedback } = useCopyFeedback<string>();
  const copiedCmd = copiedKey === "launch-cmd";
  const engineSchema = schema?.engines?.[engine] ?? null;

  // Only parse flags for the currently active engine, memoized on its args string
  const parsedFlags = useMemo(() => {
    if (engine === "vllm") {
      return {
        engine: "vllm" as const,
        vllmGpuUtil: getExtraFlagValue("vllm", extraVllmArgs, "--gpu-memory-utilization") || "0.92",
        vllmKvDtype: getExtraFlagValue("vllm", extraVllmArgs, "--kv-cache-dtype") || "auto",
        vllmQuant: getExtraFlagValue("vllm", extraVllmArgs, "--quantization"),
        vllmBatchedTokens: getExtraFlagValue("vllm", extraVllmArgs, "--max-num-batched-tokens"),
        vllmToolParser: getExtraFlagValue("vllm", extraVllmArgs, "--tool-call-parser"),
        vllmReasoningParser: getExtraFlagValue("vllm", extraVllmArgs, "--reasoning-parser"),
        vllmSpecMethod: getExtraFlagValue("vllm", extraVllmArgs, "--speculative-config.method"),
        vllmSpecTokens: getExtraFlagValue("vllm", extraVllmArgs, "--speculative-config.num_speculative_tokens"),
        vllmSpecModel: getExtraFlagValue("vllm", extraVllmArgs, "--speculative-config.model"),
        vllmChunkedPrefill: hasExtraBoolFlag("vllm", extraVllmArgs, "--enable-chunked-prefill"),
        vllmEnforceEager: hasExtraBoolFlag("vllm", extraVllmArgs, "--enforce-eager"),
        vllmTrustRemote: hasExtraBoolFlag("vllm", extraVllmArgs, "--trust-remote-code"),
      };
    }
    if (engine === "sglang") {
      return {
        engine: "sglang" as const,
        sglangMemFrac: getExtraFlagValue("sglang", extraSglangArgs, "--mem-fraction-static") || "0.88",
        sglangKvDtype: getExtraFlagValue("sglang", extraSglangArgs, "--kv-cache-dtype") || "auto",
        sglangQuant: getExtraFlagValue("sglang", extraSglangArgs, "--quantization"),
        sglangAttnBackend: getExtraFlagValue("sglang", extraSglangArgs, "--attention-backend"),
        sglangToolParser: getExtraFlagValue("sglang", extraSglangArgs, "--tool-call-parser"),
        sglangReasoningParser: getExtraFlagValue("sglang", extraSglangArgs, "--reasoning-parser"),
        sglangSchedulePolicy: getExtraFlagValue("sglang", extraSglangArgs, "--schedule-policy") || "lpm",
        sglangSpecAlg: getExtraFlagValue("sglang", extraSglangArgs, "--speculative-algorithm"),
        sglangSpecSteps: getExtraFlagValue("sglang", extraSglangArgs, "--speculative-num-steps"),
        sglangSpecTopk: getExtraFlagValue("sglang", extraSglangArgs, "--speculative-eagle-topk"),
        sglangSpecTokens: getExtraFlagValue("sglang", extraSglangArgs, "--speculative-num-draft-tokens"),
        sglangSpecDraft: getExtraFlagValue("sglang", extraSglangArgs, "--speculative-draft-model-path"),
        sglangDisableRadix: hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-radix-cache"),
        sglangDisableCudaGraph:
          hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-cuda-graph") ||
          (hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-decode-cuda-graph") &&
            hasExtraBoolFlag("sglang", extraSglangArgs, "--disable-prefill-cuda-graph")),
        sglangTrustRemote: hasExtraBoolFlag("sglang", extraSglangArgs, "--trust-remote-code"),
      };
    }
    if (engine === "polystrata") {
      return {
        engine: "polystrata" as const,
        polyKv: getExtraFlagValue("polystrata", extraPolystrataArgs, "--kv"),
        polyRamExpertsMib: getExtraFlagValue("polystrata", extraPolystrataArgs, "--ram-experts-mib"),
        polyVramReserveMib: getExtraFlagValue("polystrata", extraPolystrataArgs, "--vram-reserve-mib"),
        polyThreads: getExtraFlagValue("polystrata", extraPolystrataArgs, "--threads"),
        polyDmtpWeights: getExtraFlagValue("polystrata", extraPolystrataArgs, "--dmtp-weights"),
        polyBasinKv: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--basinkv"),
        polyColdLut: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--cold-lut"),
        polyVramPool: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--vram-pool"),
        polyColdPrefetch: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--cold-expert-prefetch"),
        polyDraftHeadQ4: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--draft-head-q4"),
        polyNoDraft: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-draft"),
        polyNoGraphs: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-graphs"),
        polyNoGpuExperts: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-gpu-experts"),
        polyLockExperts: hasExtraBoolFlag("polystrata", extraPolystrataArgs, "--lock-experts"),
      };
    }
    return {
      engine: "llama_cpp" as const,
      llamaGpuLayers: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--n-gpu-layers") || "999",
      llamaFlashAttn: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--flash-attn") || "on",
      llamaCacheK: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-k") || "q8_0",
      llamaCacheV: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-type-v") || "q8_0",
      llamaReasoning: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--reasoning"),
      llamaReasoningEffort: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--reasoning-effort"),
      llamaReasoningFmt: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--reasoning-format") || "auto",
      llamaReasoningBudget: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--reasoning-budget"),
      llamaPresencePenalty: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--presence-penalty"),
      llamaBatchSize: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--batch-size"),
      llamaUbatchSize: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--ubatch-size"),
      llamaImageMaxTokens: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--image-max-tokens"),
      llamaKvUnified: hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--kv-unified"),
      llamaCacheRam: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--cache-ram"),
      llamaNoReasoningPreserve: hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--no-reasoning-preserve"),
      llamaNCpuMoe: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--n-cpu-moe"),
      llamaMoeCacheMib: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--moe-cache-mib"),
      llamaCpuMoe: hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--cpu-moe"),
      llamaMoeCacheFit: hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--moe-cache-fit"),
      llamaSpecType: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--spec-type"),
      llamaSpecMax: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--spec-draft-n-max"),
      llamaSpecDraftNgl: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--spec-draft-ngl"),
      llamaSpecDraftHf: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--spec-draft-hf"),
      llamaSpecDraftFile: getExtraFlagValue("llama_cpp", extraLlamaArgs, "--spec-draft-hf-file"),
      llamaJinja: hasExtraBoolFlag("llama_cpp", extraLlamaArgs, "--jinja"),
    };
  }, [engine, extraVllmArgs, extraSglangArgs, extraLlamaArgs, extraPolystrataArgs]);

  async function handleCopyCommand() {
    if (!launchCommandText.trim()) return;
    const ok = await copyWithFeedback("launch-cmd", launchCommandText);
    if (!ok) {
      onToast?.("Could not copy launch command.", "error");
      return;
    }
    onToast?.("Copied launch command", "success");
  }

  return (
    <CardContent className="flex flex-col gap-6 border-t border-border pt-5">
      {/* Structured Engine-Specific Tuning Controls */}
      <div className="flex flex-col gap-3">
        <div className="text-xs font-semibold text-foreground">
          {engineDisplayShort} Tuning Parameters
        </div>

        {parsedFlags.engine === "vllm" ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <NumericFlagInput
                id="vllm-gpu-util"
                label="GPU Memory Utilization (0.50–0.98)"
                value={parsedFlags.vllmGpuUtil}
                fallback={0.92}
                min={0.5}
                max={0.98}
                step={0.01}
                onCommit={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--gpu-memory-utilization", val)
                  )
                }
              />

              <FlagSelect
                id="vllm-kv-dtype"
                label="KV Cache Dtype"
                value={parsedFlags.vllmKvDtype}
                options={[
                  { value: "auto", label: "auto" },
                  { value: "fp8", label: "fp8" },
                  { value: "fp8_e4m3", label: "fp8_e4m3" },
                  { value: "fp8_e5m2", label: "fp8_e5m2" },
                  { value: "nvfp4", label: "nvfp4" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--kv-cache-dtype", val)
                  )
                }
              />

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="vllm-batched-tokens" label="Max Batched Tokens (optional)" />
                <Input
                  id="vllm-batched-tokens"
                  type="number"
                  min={512}
                  max={131072}
                  step={512}
                  placeholder="Default"
                  className="font-mono text-xs"
                  value={parsedFlags.vllmBatchedTokens}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "vllm",
                      updateExtraValueFlag("vllm", extraVllmArgs, "--max-num-batched-tokens", e.target.value)
                    )
                  }
                />
              </div>

              <FlagSelect
                id="vllm-tool-parser"
                label="Tool Call Parser"
                value={parsedFlags.vllmToolParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3_coder", label: "qwen3_coder" },
                  { value: "hermes", label: "hermes" },
                  { value: "llama3_json", label: "llama3_json" },
                  { value: "mistral", label: "mistral" },
                  { value: "deepseek_v3", label: "deepseek_v3" },
                  { value: "pythonic", label: "pythonic" },
                ]}
                onChange={(val) => {
                  let next = updateExtraValueFlag("vllm", extraVllmArgs, "--tool-call-parser", val);
                  next = updateExtraBoolFlag("vllm", next, "--enable-auto-tool-choice", Boolean(val));
                  onUpdateEngineExtraArgs("vllm", next);
                }}
              />

              <FlagSelect
                id="vllm-reasoning-parser"
                label="Reasoning Parser"
                value={parsedFlags.vllmReasoningParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3", label: "qwen3" },
                  { value: "deepseek_r1", label: "deepseek_r1" },
                  { value: "granite", label: "granite" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--reasoning-parser", val)
                  )
                }
              />

              <FlagSelect
                id="vllm-quantization"
                label="Quantization (--quantization)"
                value={parsedFlags.vllmQuant}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Default)" },
                  { value: "fp8", label: "fp8" },
                  { value: "modelopt_fp4", label: "modelopt_fp4 (NVFP4)" },
                  { value: "mxfp4", label: "mxfp4" },
                  { value: "compressed-tensors", label: "compressed-tensors" },
                  { value: "fp4", label: "fp4" },
                  { value: "awq", label: "awq" },
                  { value: "gptq", label: "gptq" },
                  { value: "awq_marlin", label: "awq_marlin" },
                  { value: "gptq_marlin", label: "gptq_marlin" },
                  { value: "bitsandbytes", label: "bitsandbytes" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraValueFlag("vllm", extraVllmArgs, "--quantization", val)
                  )
                }
              />

              <FlagSelect
                id="vllm-spec-method"
                label="Speculative Method (--speculative-config.method)"
                value={parsedFlags.vllmSpecMethod}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "mtp", label: "mtp (Native)" },
                  { value: "eagle3", label: "eagle3" },
                  { value: "dflash", label: "dflash" },
                  { value: "draft_model", label: "draft_model" },
                  { value: "ngram", label: "ngram" },
                  { value: "suffix", label: "suffix" },
                ]}
                onChange={(val) => {
                  let next = updateExtraValueFlag("vllm", extraVllmArgs, "--speculative-config.method", val);
                  if (!val) {
                    next = updateExtraValueFlag("vllm", next, "--speculative-config.num_speculative_tokens", "");
                    next = updateExtraValueFlag("vllm", next, "--speculative-config.model", "");
                  } else if (val === "ngram" || val === "suffix") {
                    next = updateExtraValueFlag("vllm", next, "--speculative-config.model", "");
                  }
                  onUpdateEngineExtraArgs("vllm", next);
                }}
              />

              {parsedFlags.vllmSpecMethod ? (
                <div className="flex flex-col gap-1.5">
                  <FieldLabel
                    htmlFor="vllm-spec-tokens"
                    label="Speculative Tokens (1–16)"
                  />
                  <Input
                    id="vllm-spec-tokens"
                    type="number"
                    min={1}
                    max={16}
                    step={1}
                    placeholder="3"
                    className="font-mono text-xs"
                    value={parsedFlags.vllmSpecTokens}
                    onChange={(e) =>
                      onUpdateEngineExtraArgs(
                        "vllm",
                        updateExtraValueFlag(
                          "vllm",
                          extraVllmArgs,
                          "--speculative-config.num_speculative_tokens",
                          e.target.value
                        )
                      )
                    }
                  />
                </div>
              ) : null}

              {parsedFlags.vllmSpecMethod &&
              parsedFlags.vllmSpecMethod !== "ngram" &&
              parsedFlags.vllmSpecMethod !== "suffix" ? (
                <div className="flex flex-col gap-1.5">
                  <FieldLabel
                    htmlFor="vllm-spec-model"
                    label="Draft Model (org/repo)"
                  />
                  <Input
                    id="vllm-spec-model"
                    type="text"
                    placeholder="Optional for mtp"
                    className="font-mono text-xs"
                    value={parsedFlags.vllmSpecModel}
                    onChange={(e) =>
                      onUpdateEngineExtraArgs(
                        "vllm",
                        updateExtraValueFlag(
                          "vllm",
                          extraVllmArgs,
                          "--speculative-config.model",
                          e.target.value
                        )
                      )
                    }
                  />
                </div>
              ) : null}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="vllm-chunked-prefill"
                title="Chunked Prefill"
                flag="--enable-chunked-prefill"
                checked={parsedFlags.vllmChunkedPrefill}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraBoolFlag(
                      "vllm",
                      extraVllmArgs,
                      "--enable-chunked-prefill",
                      checked,
                      "--no-enable-chunked-prefill"
                    )
                  )
                }
              />
              <FlagSwitchCard
                id="vllm-enforce-eager"
                title="Enforce Eager"
                flag="--enforce-eager"
                checked={parsedFlags.vllmEnforceEager}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraBoolFlag("vllm", extraVllmArgs, "--enforce-eager", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="vllm-trust-remote"
                title="Trust Remote Code"
                flag="--trust-remote-code"
                checked={parsedFlags.vllmTrustRemote}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "vllm",
                    updateExtraBoolFlag("vllm", extraVllmArgs, "--trust-remote-code", checked)
                  )
                }
              />
            </div>
          </div>
        ) : parsedFlags.engine === "sglang" ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <NumericFlagInput
                id="sglang-mem-frac"
                label="Static Memory Fraction (0.50–0.95)"
                value={parsedFlags.sglangMemFrac}
                fallback={0.88}
                min={0.5}
                max={0.95}
                step={0.01}
                onCommit={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--mem-fraction-static", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-kv-dtype"
                label="KV Cache Dtype"
                value={parsedFlags.sglangKvDtype}
                options={[
                  { value: "auto", label: "auto" },
                  { value: "fp8_e4m3", label: "fp8_e4m3" },
                  { value: "fp8_e5m2", label: "fp8_e5m2" },
                  { value: "bf16", label: "bf16" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--kv-cache-dtype", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-attn"
                label="Attention Backend"
                value={parsedFlags.sglangAttnBackend}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Recommended)" },
                  { value: "flashinfer", label: "flashinfer" },
                  { value: "fa3", label: "fa3" },
                  { value: "triton", label: "triton" },
                  { value: "torch_native", label: "torch_native" },
                  { value: "qsa", label: "qsa" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--attention-backend", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-tool-parser"
                label="Tool Call Parser"
                value={parsedFlags.sglangToolParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "auto", label: "auto" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3_coder", label: "qwen3_coder" },
                  { value: "qwen25", label: "qwen25" },
                  { value: "llama3", label: "llama3" },
                  { value: "mistral", label: "mistral" },
                  { value: "deepseekv3", label: "deepseekv3" },
                  { value: "pythonic", label: "pythonic" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--tool-call-parser", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-reasoning-parser"
                label="Reasoning Parser"
                value={parsedFlags.sglangReasoningParser}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "auto", label: "auto" },
                  { value: "qwen4", label: "qwen4" },
                  { value: "qwen3", label: "qwen3" },
                  { value: "qwen3-thinking", label: "qwen3-thinking" },
                  { value: "deepseek-r1", label: "deepseek-r1" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--reasoning-parser", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-schedule"
                label="Schedule Policy"
                value={parsedFlags.sglangSchedulePolicy}
                options={[
                  { value: "lpm", label: "lpm (longest prefix)" },
                  { value: "fcfs", label: "fcfs" },
                  { value: "random", label: "random" },
                  { value: "dfs-weight", label: "dfs-weight" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--schedule-policy", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-quantization"
                label="Quantization (--quantization)"
                value={parsedFlags.sglangQuant}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Default)" },
                  { value: "fp8", label: "fp8" },
                  { value: "modelopt_fp4", label: "modelopt_fp4 (NVFP4)" },
                  { value: "mxfp4", label: "mxfp4" },
                  { value: "compressed-tensors", label: "compressed-tensors" },
                  { value: "w8a8_fp8", label: "w8a8_fp8" },
                  { value: "w8a8_int8", label: "w8a8_int8" },
                  { value: "awq", label: "awq" },
                  { value: "gptq", label: "gptq" },
                  { value: "awq_marlin", label: "awq_marlin" },
                  { value: "gptq_marlin", label: "gptq_marlin" },
                  { value: "bitsandbytes", label: "bitsandbytes" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraValueFlag("sglang", extraSglangArgs, "--quantization", val)
                  )
                }
              />

              <FlagSelect
                id="sglang-spec-alg"
                label="Speculative Algorithm (--speculative-algorithm)"
                value={parsedFlags.sglangSpecAlg}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "EAGLE3", label: "EAGLE3" },
                  { value: "EAGLE", label: "EAGLE" },
                  { value: "NEXTN", label: "NEXTN (MTP)" },
                  { value: "DFLASH", label: "DFLASH" },
                  { value: "STANDALONE", label: "STANDALONE" },
                  { value: "NGRAM", label: "NGRAM" },
                ]}
                onChange={(val) => {
                  let next = updateExtraValueFlag("sglang", extraSglangArgs, "--speculative-algorithm", val);
                  if (!val) {
                    next = updateExtraValueFlag("sglang", next, "--speculative-num-steps", "");
                    next = updateExtraValueFlag("sglang", next, "--speculative-eagle-topk", "");
                    next = updateExtraValueFlag("sglang", next, "--speculative-num-draft-tokens", "");
                    next = updateExtraValueFlag("sglang", next, "--speculative-draft-model-path", "");
                  } else if (val === "NGRAM") {
                    next = updateExtraValueFlag("sglang", next, "--speculative-draft-model-path", "");
                  }
                  onUpdateEngineExtraArgs("sglang", next);
                }}
              />

              {parsedFlags.sglangSpecAlg ? (
                <>
                  <div className="flex flex-col gap-1.5">
                    <FieldLabel htmlFor="sglang-spec-steps" label="Speculative Steps (1–16)" />
                    <Input
                      id="sglang-spec-steps"
                      type="number"
                      min={1}
                      max={16}
                      step={1}
                      placeholder="Auto"
                      className="font-mono text-xs"
                      value={parsedFlags.sglangSpecSteps}
                      onChange={(e) =>
                        onUpdateEngineExtraArgs(
                          "sglang",
                          updateExtraValueFlag("sglang", extraSglangArgs, "--speculative-num-steps", e.target.value)
                        )
                      }
                    />
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <FieldLabel htmlFor="sglang-spec-topk" label="EAGLE Top-K (1–16)" />
                    <Input
                      id="sglang-spec-topk"
                      type="number"
                      min={1}
                      max={16}
                      step={1}
                      placeholder="Auto"
                      className="font-mono text-xs"
                      value={parsedFlags.sglangSpecTopk}
                      onChange={(e) =>
                        onUpdateEngineExtraArgs(
                          "sglang",
                          updateExtraValueFlag("sglang", extraSglangArgs, "--speculative-eagle-topk", e.target.value)
                        )
                      }
                    />
                  </div>
                  <div className="flex flex-col gap-1.5">
                    <FieldLabel htmlFor="sglang-spec-tokens" label="Draft Tokens (1–64)" />
                    <Input
                      id="sglang-spec-tokens"
                      type="number"
                      min={1}
                      max={64}
                      step={1}
                      placeholder="Auto"
                      className="font-mono text-xs"
                      value={parsedFlags.sglangSpecTokens}
                      onChange={(e) =>
                        onUpdateEngineExtraArgs(
                          "sglang",
                          updateExtraValueFlag("sglang", extraSglangArgs, "--speculative-num-draft-tokens", e.target.value)
                        )
                      }
                    />
                  </div>
                  {parsedFlags.sglangSpecAlg !== "NGRAM" ? (
                    <div className="flex flex-col gap-1.5">
                      <FieldLabel htmlFor="sglang-spec-draft" label="Draft Model (org/repo)" />
                      <Input
                        id="sglang-spec-draft"
                        type="text"
                        placeholder="Optional for NEXTN"
                        className="font-mono text-xs"
                        value={parsedFlags.sglangSpecDraft}
                        onChange={(e) =>
                          onUpdateEngineExtraArgs(
                            "sglang",
                            updateExtraValueFlag(
                              "sglang",
                              extraSglangArgs,
                              "--speculative-draft-model-path",
                              e.target.value
                            )
                          )
                        }
                      />
                    </div>
                  ) : null}
                </>
              ) : null}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="sglang-disable-radix"
                title="Disable Radix Cache"
                flag="--disable-radix-cache"
                checked={parsedFlags.sglangDisableRadix}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraBoolFlag("sglang", extraSglangArgs, "--disable-radix-cache", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="sglang-disable-cudagraph"
                title="Disable CUDA Graph"
                flag="--disable-decode-cuda-graph --disable-prefill-cuda-graph"
                checked={parsedFlags.sglangDisableCudaGraph}
                onCheckedChange={(checked) => {
                  let next = updateExtraBoolFlag("sglang", extraSglangArgs, "--disable-cuda-graph", false);
                  next = updateExtraBoolFlag("sglang", next, "--disable-decode-cuda-graph", checked);
                  next = updateExtraBoolFlag("sglang", next, "--disable-prefill-cuda-graph", checked);
                  onUpdateEngineExtraArgs("sglang", next);
                }}
              />
              <FlagSwitchCard
                id="sglang-trust-remote"
                title="Trust Remote Code"
                flag="--trust-remote-code"
                checked={parsedFlags.sglangTrustRemote}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "sglang",
                    updateExtraBoolFlag("sglang", extraSglangArgs, "--trust-remote-code", checked)
                  )
                }
              />
            </div>
          </div>
        ) : parsedFlags.engine === "polystrata" ? (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <FlagSelect
                id="poly-kv"
                label="KV Cache Quantization (--kv)"
                value={parsedFlags.polyKv}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Model Default)" },
                  { value: "fp16", label: "fp16" },
                  { value: "q8_0", label: "q8_0" },
                  { value: "q4_0", label: "q4_0" },
                  { value: "nvfp4", label: "nvfp4 (Blackwell/SM80+)" },
                  { value: "int8", label: "int8" },
                  { value: "int8k", label: "int8k" },
                  { value: "fp8", label: "fp8" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraValueFlag("polystrata", extraPolystrataArgs, "--kv", val)
                  )
                }
              />

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="poly-ram-experts" label="RAM Expert Budget MiB (--ram-experts-mib)" />
                <Input
                  id="poly-ram-experts"
                  type="number"
                  min={-1}
                  max={262144}
                  step={512}
                  placeholder="Auto"
                  className="font-mono text-xs"
                  value={parsedFlags.polyRamExpertsMib}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "polystrata",
                      updateExtraValueFlag("polystrata", extraPolystrataArgs, "--ram-experts-mib", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="poly-vram-reserve" label="VRAM Reserve MiB (--vram-reserve-mib)" />
                <Input
                  id="poly-vram-reserve"
                  type="number"
                  min={0}
                  max={32768}
                  step={128}
                  placeholder="Auto"
                  className="font-mono text-xs"
                  value={parsedFlags.polyVramReserveMib}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "polystrata",
                      updateExtraValueFlag("polystrata", extraPolystrataArgs, "--vram-reserve-mib", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="poly-threads" label="CPU Threads (--threads)" />
                <Input
                  id="poly-threads"
                  type="number"
                  min={1}
                  max={64}
                  step={1}
                  placeholder="Auto (Physical Cores)"
                  className="font-mono text-xs"
                  value={parsedFlags.polyThreads}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "polystrata",
                      updateExtraValueFlag("polystrata", extraPolystrataArgs, "--threads", e.target.value)
                    )
                  }
                />
              </div>

              <FlagSelect
                id="poly-dmtp-weights"
                label="DMTP Draft Weights (--dmtp-weights)"
                value={parsedFlags.polyDmtpWeights}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto (Default)" },
                  { value: "auto", label: "auto" },
                  { value: "nvfp4", label: "nvfp4" },
                  { value: "q8", label: "q8" },
                  { value: "bf16", label: "bf16" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraValueFlag("polystrata", extraPolystrataArgs, "--dmtp-weights", val)
                  )
                }
              />
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <FlagSwitchCard
                id="poly-basinkv"
                title="Basin KV Compression"
                flag="--basinkv"
                checked={parsedFlags.polyBasinKv}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--basinkv", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-cold-lut"
                title="Cold Expert LUT Cache"
                flag="--cold-lut"
                checked={parsedFlags.polyColdLut}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--cold-lut", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-vram-pool"
                title="Pre-allocate VRAM Pool"
                flag="--vram-pool"
                checked={parsedFlags.polyVramPool}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--vram-pool", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-cold-prefetch"
                title="Cold Expert Prefetch"
                flag="--cold-expert-prefetch"
                checked={parsedFlags.polyColdPrefetch}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--cold-expert-prefetch", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-draft-head-q4"
                title="Q4 Draft LM Head"
                flag="--draft-head-q4"
                checked={parsedFlags.polyDraftHeadQ4}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--draft-head-q4", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-no-draft"
                title="Disable Speculative Draft"
                flag="--no-draft"
                checked={parsedFlags.polyNoDraft}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-draft", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-no-graphs"
                title="Disable CUDA Graphs"
                flag="--no-graphs"
                checked={parsedFlags.polyNoGraphs}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-graphs", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-no-gpu-experts"
                title="CPU-Only Routed Experts"
                flag="--no-gpu-experts"
                checked={parsedFlags.polyNoGpuExperts}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--no-gpu-experts", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="poly-lock-experts"
                title="Lock Resident Experts (mlock)"
                flag="--lock-experts"
                checked={parsedFlags.polyLockExperts}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "polystrata",
                    updateExtraBoolFlag("polystrata", extraPolystrataArgs, "--lock-experts", checked)
                  )
                }
              />
            </div>
          </div>
        ) : (
          <div className="flex flex-col gap-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              <NumericFlagInput
                id="llama-ngl"
                label="GPU Layers (--n-gpu-layers / -ngl)"
                value={parsedFlags.llamaGpuLayers}
                fallback={999}
                min={0}
                max={999}
                roundInt
                onCommit={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--n-gpu-layers", val)
                  )
                }
              />

              <FlagSelect
                id="llama-fa"
                label="FlashAttention (--flash-attn)"
                value={parsedFlags.llamaFlashAttn}
                options={[
                  { value: "on", label: "on" },
                  { value: "auto", label: "auto" },
                  { value: "off", label: "off" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--flash-attn", val)
                  )
                }
              />

              <FlagSelect
                id="llama-ctk"
                label="K Cache Quantization (--cache-type-k)"
                value={parsedFlags.llamaCacheK}
                options={[
                  { value: "q8_0", label: "q8_0" },
                  { value: "f8_e4m3", label: "f8_e4m3 (FP8)" },
                  { value: "f16", label: "f16" },
                  { value: "bf16", label: "bf16" },
                  { value: "q5_1", label: "q5_1" },
                  { value: "q5_0", label: "q5_0" },
                  { value: "q4_0", label: "q4_0" },
                  { value: "q4_1", label: "q4_1" },
                  { value: "iq4_nl", label: "iq4_nl" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-type-k", val)
                  )
                }
              />

              <FlagSelect
                id="llama-ctv"
                label="V Cache Quantization (--cache-type-v)"
                value={parsedFlags.llamaCacheV}
                options={[
                  { value: "q8_0", label: "q8_0" },
                  { value: "f8_e4m3", label: "f8_e4m3 (FP8)" },
                  { value: "f16", label: "f16" },
                  { value: "bf16", label: "bf16" },
                  { value: "q5_1", label: "q5_1" },
                  { value: "q5_0", label: "q5_0" },
                  { value: "q4_0", label: "q4_0" },
                  { value: "q4_1", label: "q4_1" },
                  { value: "iq4_nl", label: "iq4_nl" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-type-v", val)
                  )
                }
              />

              <FlagSelect
                id="llama-reasoning"
                label="Reasoning Format (--reasoning-format)"
                value={parsedFlags.llamaReasoningFmt}
                options={[
                  { value: "auto", label: "auto" },
                  { value: "deepseek", label: "deepseek" },
                  { value: "none", label: "none" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--reasoning-format", val)
                  )
                }
              />

              <FlagSelect
                id="llama-reasoning-mode"
                label="Reasoning Mode (--reasoning)"
                value={parsedFlags.llamaReasoning}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Auto / Default" },
                  { value: "on", label: "on" },
                  { value: "off", label: "off" },
                  { value: "auto", label: "auto" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--reasoning", val)
                  )
                }
              />

              <FlagSelect
                id="llama-reasoning-effort"
                label="Reasoning Effort (--reasoning-effort)"
                value={parsedFlags.llamaReasoningEffort}
                emptySentinel={SENTINEL_AUTO}
                options={[
                  { value: SENTINEL_AUTO, label: "Template Default" },
                  { value: "minimal", label: "minimal" },
                  { value: "low", label: "low" },
                  { value: "medium", label: "medium" },
                  { value: "high", label: "high" },
                  { value: "xhigh", label: "xhigh" },
                  { value: "max", label: "max" },
                ]}
                onChange={(val) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--reasoning-effort", val)
                  )
                }
              />

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-reasoning-budget" label="Reasoning Budget (--reasoning-budget)" />
                <Input
                  id="llama-reasoning-budget"
                  type="number"
                  min={-1}
                  max={32768}
                  step={1}
                  placeholder="-1 (Unlimited)"
                  className="font-mono text-xs"
                  value={parsedFlags.llamaReasoningBudget}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "llama_cpp",
                      updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--reasoning-budget", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-presence-penalty" label="Presence Penalty (--presence-penalty)" />
                <Input
                  id="llama-presence-penalty"
                  type="number"
                  min={-2}
                  max={2}
                  step={0.1}
                  placeholder="0.0 (Off)"
                  className="font-mono text-xs"
                  value={parsedFlags.llamaPresencePenalty}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "llama_cpp",
                      updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--presence-penalty", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-batch-size" label="Batch Size (--batch-size / -b)" />
                <Input
                  id="llama-batch-size"
                  type="number"
                  min={128}
                  max={16384}
                  step={128}
                  placeholder="Default (2048)"
                  className="font-mono text-xs"
                  value={parsedFlags.llamaBatchSize}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "llama_cpp",
                      updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--batch-size", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-ubatch-size" label="Micro-Batch Size (--ubatch-size / -ub)" />
                <ActionTooltip
                  content="512 maximizes prefill speed; try 64 if >128K recall degrades on repetitive data (CUDA FlashAttention FP16 accumulator, llama.cpp#35562)."
                  wrap
                >
                  <Input
                    id="llama-ubatch-size"
                    type="number"
                    min={64}
                    max={8192}
                    step={64}
                    placeholder="Default (512)"
                    className="font-mono text-xs"
                    value={parsedFlags.llamaUbatchSize}
                    onChange={(e) =>
                      onUpdateEngineExtraArgs(
                        "llama_cpp",
                        updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--ubatch-size", e.target.value)
                      )
                    }
                  />
                </ActionTooltip>
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-image-max-tokens" label="Image Max Tokens (--image-max-tokens)" />
                <Input
                  id="llama-image-max-tokens"
                  type="number"
                  min={64}
                  max={16384}
                  step={64}
                  placeholder="Default (4096)"
                  className="font-mono text-xs"
                  value={parsedFlags.llamaImageMaxTokens}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "llama_cpp",
                      updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--image-max-tokens", e.target.value)
                    )
                  }
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-cache-ram" label="RAM Prompt Cache MiB (--cache-ram / -cram)" />
                <ActionTooltip
                  content="Host RAM prompt cache size in MiB (-1 unlimited, 0 off). Suggested: T4 free ~2048-4096, L4 ~16384, A100 ~32768, H100/G4 ~65536."
                  wrap
                >
                  <Input
                    id="llama-cache-ram"
                    type="number"
                    min={-1}
                    max={262144}
                    step={1024}
                    placeholder="Default (8192)"
                    className="font-mono text-xs"
                    value={parsedFlags.llamaCacheRam}
                    onChange={(e) =>
                      onUpdateEngineExtraArgs(
                        "llama_cpp",
                        updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--cache-ram", e.target.value)
                      )
                    }
                  />
                </ActionTooltip>
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-n-cpu-moe" label="CPU MoE Layers (--n-cpu-moe / -ncmoe)" />
                <Input
                  id="llama-n-cpu-moe"
                  type="number"
                  min={0}
                  max={256}
                  step={1}
                  placeholder="Off"
                  className="font-mono text-xs"
                  value={parsedFlags.llamaNCpuMoe}
                  onChange={(e) => {
                    let next = updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--n-cpu-moe", e.target.value);
                    if (e.target.value.trim() !== "") {
                      next = updateExtraBoolFlag("llama_cpp", next, "--cpu-moe", false);
                    }
                    onUpdateEngineExtraArgs("llama_cpp", next);
                  }}
                />
              </div>

              <div className="flex flex-col gap-1.5">
                <FieldLabel htmlFor="llama-moe-cache-mib" label="MoE VRAM Cache MiB (--moe-cache-mib)" />
                <Input
                  id="llama-moe-cache-mib"
                  type="number"
                  min={0}
                  max={65536}
                  step={256}
                  placeholder="Auto"
                  className="font-mono text-xs"
                  value={parsedFlags.llamaMoeCacheMib}
                  onChange={(e) =>
                    onUpdateEngineExtraArgs(
                      "llama_cpp",
                      updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--moe-cache-mib", e.target.value)
                    )
                  }
                />
              </div>

              <FlagSelect
                id="llama-spec-type"
                label="Speculative Type (--spec-type)"
                value={parsedFlags.llamaSpecType}
                emptySentinel={SENTINEL_NONE}
                options={[
                  { value: SENTINEL_NONE, label: "None" },
                  { value: "draft-mtp", label: "draft-mtp" },
                  { value: "draft-simple", label: "draft-simple" },
                  { value: "draft-eagle3", label: "draft-eagle3" },
                  { value: "draft-dflash", label: "draft-dflash" },
                  { value: "draft-dspark", label: "draft-dspark" },
                  { value: "draft-dflash2", label: "draft-dflash2" },
                  { value: "draft-lilicorr", label: "draft-lilicorr" },
                  { value: "ngram-simple", label: "ngram-simple" },
                  { value: "ngram-map-k", label: "ngram-map-k" },
                  { value: "ngram-mod", label: "ngram-mod" },
                  { value: "ngram-cache", label: "ngram-cache" },
                ]}
                onChange={(val) => {
                  let next = updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--spec-type", val);
                  if (!val || val === "none") {
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-n-max", "");
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-ngl", "");
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-hf", "");
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-hf-file", "");
                  } else if (val.startsWith("ngram-")) {
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-ngl", "");
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-hf", "");
                    next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-hf-file", "");
                  }
                  onUpdateEngineExtraArgs("llama_cpp", next);
                }}
              />

              {parsedFlags.llamaSpecType && parsedFlags.llamaSpecType !== "none" ? (
                <>
                  <div className="flex flex-col gap-1.5">
                    <FieldLabel htmlFor="llama-spec-max" label="Max Draft Tokens (--spec-draft-n-max)" />
                    <Input
                      id="llama-spec-max"
                      type="number"
                      min={1}
                      max={64}
                      step={1}
                      placeholder="Auto"
                      className="font-mono text-xs"
                      value={parsedFlags.llamaSpecMax}
                      onChange={(e) =>
                        onUpdateEngineExtraArgs(
                          "llama_cpp",
                          updateExtraValueFlag("llama_cpp", extraLlamaArgs, "--spec-draft-n-max", e.target.value)
                        )
                      }
                    />
                  </div>
                  {parsedFlags.llamaSpecType.startsWith("draft-") ? (
                    <>
                      <div className="flex flex-col gap-1.5">
                        <FieldLabel htmlFor="llama-spec-draft-ngl" label="Draft GPU Layers (--spec-draft-ngl)" />
                        <Input
                          id="llama-spec-draft-ngl"
                          type="number"
                          min={0}
                          max={999}
                          step={1}
                          placeholder="Default (99)"
                          className="font-mono text-xs"
                          value={parsedFlags.llamaSpecDraftNgl}
                          onChange={(e) =>
                            onUpdateEngineExtraArgs(
                              "llama_cpp",
                              updateExtraValueFlag(
                                "llama_cpp",
                                extraLlamaArgs,
                                "--spec-draft-ngl",
                                e.target.value
                              )
                            )
                          }
                        />
                      </div>
                      <div className="flex flex-col gap-1.5">
                        <FieldLabel htmlFor="llama-spec-draft-hf" label="Draft HF Repo (--spec-draft-hf)" />
                        <Input
                          id="llama-spec-draft-hf"
                          type="text"
                          placeholder="Optional org/repo"
                          className="font-mono text-xs"
                          value={parsedFlags.llamaSpecDraftHf}
                          onChange={(e) => {
                            let next = updateExtraValueFlag(
                              "llama_cpp",
                              extraLlamaArgs,
                              "--spec-draft-hf",
                              e.target.value
                            );
                            if (!e.target.value.trim()) {
                              next = updateExtraValueFlag("llama_cpp", next, "--spec-draft-hf-file", "");
                            }
                            onUpdateEngineExtraArgs("llama_cpp", next);
                          }}
                        />
                      </div>
                      <div className="flex flex-col gap-1.5">
                        <FieldLabel htmlFor="llama-spec-draft-file" label="Draft GGUF File (--spec-draft-hf-file)" />
                        <Input
                          id="llama-spec-draft-file"
                          type="text"
                          placeholder="e.g. dflash/dflash-...-NVFP4.gguf"
                          className="font-mono text-xs"
                          disabled={!parsedFlags.llamaSpecDraftHf.trim()}
                          value={parsedFlags.llamaSpecDraftFile}
                          onChange={(e) =>
                            onUpdateEngineExtraArgs(
                              "llama_cpp",
                              updateExtraValueFlag(
                                "llama_cpp",
                                extraLlamaArgs,
                                "--spec-draft-hf-file",
                                e.target.value
                              )
                            )
                          }
                        />
                      </div>
                    </>
                  ) : null}
                </>
              ) : null}
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
              <FlagSwitchCard
                id="llama-kv-unified"
                title="Unified KV Pool"
                flag="--kv-unified"
                checked={parsedFlags.llamaKvUnified}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--kv-unified", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="llama-jinja"
                title="Jinja Templates"
                flag="--jinja"
                checked={parsedFlags.llamaJinja}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--jinja", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="llama-cpu-moe"
                title="All MoE Experts on CPU"
                flag="--cpu-moe"
                checked={parsedFlags.llamaCpuMoe}
                onCheckedChange={(checked) => {
                  let next = updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--cpu-moe", checked);
                  if (checked) {
                    next = updateExtraValueFlag("llama_cpp", next, "--n-cpu-moe", "");
                  }
                  onUpdateEngineExtraArgs("llama_cpp", next);
                }}
              />
              <FlagSwitchCard
                id="llama-moe-cache-fit"
                title="Auto-Fit MoE Cache"
                flag="--moe-cache-fit"
                checked={parsedFlags.llamaMoeCacheFit}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--moe-cache-fit", checked)
                  )
                }
              />
              <FlagSwitchCard
                id="llama-no-reasoning-preserve"
                title="Drop Prior Reasoning"
                flag="--no-reasoning-preserve"
                checked={parsedFlags.llamaNoReasoningPreserve}
                onCheckedChange={(checked) =>
                  onUpdateEngineExtraArgs(
                    "llama_cpp",
                    updateExtraBoolFlag("llama_cpp", extraLlamaArgs, "--no-reasoning-preserve", checked)
                  )
                }
              />
            </div>
            {enableVision && parsedFlags.llamaSpecType === "draft-dflash2" ? (
              <Alert variant="warning" role="alert" className="px-3 py-2 text-xs">
                <div className="flex items-start gap-2">
                  <AlertTriangle className="size-4 mt-0.5 shrink-0 text-warning" />
                  <span>
                    Combining Vision (<code className="font-mono">--mmproj</code>) with{" "}
                    <code className="font-mono">draft-dflash2</code> can trigger CUDA illegal memory access on large
                    unified KV pools (&gt;=256K / <code className="font-mono">--parallel &gt;= 3</code>,{" "}
                    <code className="font-mono">llama.cpp#35476</code>). Prefer text-only with DFlash-2, disable
                    DFlash-2 for Vision, or keep <code className="font-mono">--parallel &lt;= 2</code>.
                  </span>
                </div>
              </Alert>
            ) : null}
          </div>
        )}
      </div>

      <Separator />

      {/* Full Launch Command Editor */}
      <div className="flex flex-col gap-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-start gap-2">
            <Terminal className="size-4 mt-0.5 shrink-0 text-muted-foreground" />
            <div>
              <div className="text-xs font-semibold text-foreground">Full Launch Command Editor</div>
              <p className="text-[11px] text-muted-foreground">
                Executed as a strict <code className="font-mono">argv</code> array with no shell. Shell operators, quotes, escapes, and unknown flags are blocked.
              </p>
            </div>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <ActionTooltip content="Copy the full launch command to clipboard">
              <Button
                type="button"
                size="sm"
                variant="outline"
                disabled={!launchCommandText.trim()}
                onClick={() => void handleCopyCommand()}
              >
                {copiedCmd ? <Check className="size-3.5 text-success" /> : <Copy className="size-3.5" />}
                {copiedCmd ? "Copied" : "Copy"}
              </Button>
            </ActionTooltip>
            <ActionTooltip
              content="Check this command against the server's strict allowlist (blocks shell operators and unknown flags) and sync UI fields"
              wrap
            >
              <Button
                type="button"
                size="sm"
                variant="secondary"
                disabled={commandValidating || !launchCommandText.trim()}
                onClick={onValidateCommand}
              >
                {commandValidating ? (
                  <Loader2 className="size-3.5 animate-spin" />
                ) : (
                  <ShieldCheck className="size-3.5" />
                )}
                Validate Command
              </Button>
            </ActionTooltip>
            <ActionTooltip content="Discard manual edits and regenerate the launch command from the structured fields above">
              <Button type="button" size="sm" variant="ghost" onClick={onResetCommand}>
                <RotateCcw className="size-3.5" />
                Reset to Generated
              </Button>
            </ActionTooltip>
          </div>
        </div>

        <textarea
          aria-label="Full launch command"
          rows={4}
          spellCheck={false}
          value={launchCommandText}
          onChange={(e) => onChangeLaunchCommand(e.target.value)}
          className="w-full resize-none rounded-lg border border-zinc-800 bg-zinc-950 p-3.5 font-mono text-xs leading-relaxed text-zinc-100 placeholder:text-zinc-500 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        />

        {commandStatus === "valid" ? (
          <Alert variant="success" role="status" className="px-3 py-2 sm:flex-row">
            <div className="flex items-center gap-2">
              <ShieldCheck className="size-4 shrink-0 text-success" />
              <span>Validated: safe allowlisted arguments only (no shell execution)</span>
            </div>
          </Alert>
        ) : commandStatus === "invalid" && commandError ? (
          <Alert variant="danger" className="px-3 py-2 sm:flex-row sm:items-start">
            <div className="flex items-start gap-2">
              <ShieldAlert className="size-4 shrink-0 mt-0.5 text-danger" />
              <div className="flex flex-col gap-0.5">
                <div className="font-medium text-foreground">Command Rejected by Security Allowlist</div>
                <p className="font-mono text-[11px] leading-relaxed break-words text-danger">{commandError}</p>
              </div>
            </div>
          </Alert>
        ) : commandStatus === "unvalidated" ? (
          <Alert variant="warning" role="status" className="px-3 py-2 sm:flex-row">
            <div className="flex items-center gap-2">
              <AlertTriangle className="size-3.5 shrink-0 text-warning" />
              <span>Command edited. Click Validate Command to verify allowlisted flags before saving.</span>
            </div>
          </Alert>
        ) : null}

        {/* Collapsible Allowed Flags Reference Pill Table */}
        <div className="rounded-xl border border-border bg-muted/20">
          <ActionTooltip content="Show or hide the full list of allowlisted flags, value bounds, and blocked operators">
            <button
              type="button"
              aria-expanded={flagsRefOpen}
              onClick={onToggleFlagsRef}
              className="flex w-full items-center justify-between px-3.5 py-2.5 text-left text-xs font-medium text-foreground hover:bg-muted/35 transition-colors cursor-pointer rounded-xl focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
            >
              <span>
                Allowed Flags Reference ({engineDisplayShort}
                {engineSchema ? ` · ${engineSchema.flags.length} flags` : ""})
              </span>
              {flagsRefOpen ? (
                <ChevronUp className="size-3.5 text-muted-foreground" />
              ) : (
                <ChevronDown className="size-3.5 text-muted-foreground" />
              )}
            </button>
          </ActionTooltip>

          {flagsRefOpen ? (
            <div className="border-t border-border p-3.5 flex flex-col gap-3">
              {schemaLoading ? (
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Loader2 className="size-3.5 animate-spin" />
                  Loading allowlisted flags schema...
                </div>
              ) : schema && engineSchema ? (
                <>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {engineSchema.flags.map((spec) => (
                      <div
                        key={spec.flag}
                        className="rounded-lg border border-border bg-card px-3 py-2 flex flex-col gap-1"
                      >
                        <div className="flex flex-wrap items-center justify-between gap-1.5">
                          <div className="flex flex-wrap items-center gap-1">
                            <code className="font-mono text-[11px] font-semibold text-foreground">
                              {spec.flag}
                            </code>
                            {spec.aliases.map((al) => (
                              <code
                                key={al}
                                className="rounded bg-muted px-1 py-0.5 font-mono text-[10px] text-muted-foreground"
                              >
                                {al}
                              </code>
                            ))}
                          </div>
                          <div className="flex items-center gap-1">
                            {spec.managed ? (
                              <Badge variant="outline" className="text-[9px] px-1.5 py-0">
                                managed
                              </Badge>
                            ) : null}
                            <span className="rounded bg-muted px-1.5 py-0.5 font-mono text-[10px] text-muted-foreground">
                              {formatFlagConstraint(spec)}
                            </span>
                          </div>
                        </div>
                        <p className="text-[11px] text-muted-foreground leading-snug">{spec.description}</p>
                      </div>
                    ))}
                  </div>

                  <Separator />

                  <div className="flex flex-col gap-1.5 text-[11px] text-muted-foreground">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-medium text-foreground">Protected (auto-managed, always blocked):</span>
                      {schema.protected_flags.map((pf) => (
                        <code key={pf} className="rounded bg-danger-soft px-1.5 py-0.5 font-mono text-[10px] text-danger">
                          {pf}
                        </code>
                      ))}
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="font-medium text-foreground">Blocked operators &amp; escapes:</span>
                      <code className="font-mono text-[10px] text-muted-foreground">
                        {schema.forbidden_operators.join(" ")} \n \r \t \0
                      </code>
                    </div>
                  </div>
                </>
              ) : (
                <p className="text-xs text-muted-foreground">
                  Allowed flags reference unavailable right now.
                </p>
              )}
            </div>
          ) : null}
        </div>
      </div>
    </CardContent>
  );
}

export function AdvancedCommandEditor({
  engine,
  engineDisplayShort,
  extraVllmArgs,
  extraSglangArgs,
  extraLlamaArgs,
  extraPolystrataArgs = "",
  enableVision = false,
  onUpdateEngineExtraArgs,
  advancedOpen,
  onToggleAdvanced,
  flagsRefOpen,
  onToggleFlagsRef,
  schema,
  schemaLoading,
  commandDirty,
  commandStatus,
  commandError,
  commandValidating,
  launchCommandText,
  onChangeLaunchCommand,
  onValidateCommand,
  onResetCommand,
  onToast,
}: {
  engine: EngineId;
  engineDisplayShort: string;
  extraVllmArgs: string;
  extraSglangArgs: string;
  extraLlamaArgs: string;
  extraPolystrataArgs?: string;
  enableVision?: boolean;
  onUpdateEngineExtraArgs: (targetEngine: EngineId, nextRaw: string) => void;
  advancedOpen: boolean;
  onToggleAdvanced: () => void;
  flagsRefOpen: boolean;
  onToggleFlagsRef: () => void;
  schema: LaunchCommandSchema | null;
  schemaLoading: boolean;
  commandDirty: boolean;
  commandStatus: "idle" | "unvalidated" | "valid" | "invalid";
  commandError: string | null;
  commandValidating: boolean;
  launchCommandText: string;
  onChangeLaunchCommand: (next: string) => void;
  onValidateCommand: () => void;
  onResetCommand: () => void;
  onToast?: (msg: string, variant?: ToastVariant) => void;
}) {
  return (
    <Card>
      <CardHeader className="flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex flex-col gap-1 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <CardTitle className="flex items-center gap-2.5">
              <CardIcon icon={SlidersHorizontal} />
              Advanced Launch Command
            </CardTitle>
            <Badge
              variant={commandStatus === "invalid" ? "danger" : commandDirty ? "warning" : "outline"}
              className="text-[10px]"
            >
              {commandStatus === "invalid"
                ? "Validation Error"
                : commandDirty
                ? "Custom Command"
                : "Safe Allowlist"}
            </Badge>
          </div>
          <CardDescription className="pl-[38px]">Engine flags and the raw command. No shell.</CardDescription>
        </div>
        <ActionTooltip
          content={
            advancedOpen
              ? "Collapse advanced engine tuning and command editor"
              : "Open engine flags and safe full launch command editor"
          }
        >
          <Button
            type="button"
            size="sm"
            variant="secondary"
            className="self-start sm:self-auto shrink-0"
            onClick={onToggleAdvanced}
            aria-expanded={advancedOpen}
          >
            {advancedOpen ? <ChevronUp className="size-3.5" /> : <ChevronDown className="size-3.5" />}
            {advancedOpen ? "Hide Advanced" : "Configure"}
          </Button>
        </ActionTooltip>
      </CardHeader>

      {advancedOpen ? (
        <AdvancedCommandEditorBody
          engine={engine}
          engineDisplayShort={engineDisplayShort}
          extraVllmArgs={extraVllmArgs}
          extraSglangArgs={extraSglangArgs}
          extraLlamaArgs={extraLlamaArgs}
          extraPolystrataArgs={extraPolystrataArgs}
          enableVision={enableVision}
          onUpdateEngineExtraArgs={onUpdateEngineExtraArgs}
          flagsRefOpen={flagsRefOpen}
          onToggleFlagsRef={onToggleFlagsRef}
          schema={schema}
          schemaLoading={schemaLoading}
          commandStatus={commandStatus}
          commandError={commandError}
          commandValidating={commandValidating}
          launchCommandText={launchCommandText}
          onChangeLaunchCommand={onChangeLaunchCommand}
          onValidateCommand={onValidateCommand}
          onResetCommand={onResetCommand}
          onToast={onToast}
        />
      ) : null}
    </Card>
  );
}
