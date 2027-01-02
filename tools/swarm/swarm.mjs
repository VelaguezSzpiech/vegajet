// SPDX-License-Identifier: AGPL-3.0-only
// Lean Pi extension: live /effort toggle (max default, zero restart), quick local switches, and single swarm_run tool.
import { Type } from "typebox";
import { execFile } from "node:child_process";
import { homedir } from "node:os";
import { join } from "node:path";
import { promisify } from "node:util";

const run = promisify(execFile);
const EFFORTS = ["max", "high", "medium", "low", "off"];
const LOCAL_PROVIDERS = new Set(["vegajet-hy41", "vegajet-qwen4", "nano-local", "vegajet-ds41-iq1m", "swarm-router"]);

export default function install(pi) {
  let effort = (process.env.SWARM_EFFORT || "max").toLowerCase();
  if (!EFFORTS.includes(effort)) effort = "max";

  pi.registerCommand("effort", {
    description: "Set live reasoning effort (max|high|medium|low|off) across local models with zero restart",
    handler: async (args, ctx) => {
      const next = args.trim().toLowerCase();
      if (!next) {
        ctx.ui.notify(`Current live effort: ${effort} (options: ${EFFORTS.join("|")})`, "info");
        return;
      }
      if (!EFFORTS.includes(next)) {
        ctx.ui.notify(`Invalid effort '${next}'. Choose: ${EFFORTS.join("|")}`, "warning");
        return;
      }
      effort = next;
      process.env.SWARM_EFFORT = next;
      process.env.NANO_EFFORT = next;
      ctx.ui.notify(`Live reasoning effort -> ${effort} (zero server restart)`, "info");
    },
  });

  pi.registerCommand("ds41", {
    description: "Switch to running DeepSeek V4.1 Flash IQ1_M (42f812a1, :8110, C=1)",
    handler: async (_args, ctx) => {
      try {
        if (!ctx.isIdle()) throw new Error("Use /ds41 between turns.");
        const model = ctx.modelRegistry.find("vegajet-ds41-iq1m", "ds41-iq1m");
        if (!model) throw new Error("vegajet-ds41-iq1m/ds41-iq1m not found in models.json");
        const r = await fetch("http://127.0.0.1:8110/health", { signal: AbortSignal.timeout(2500) });
        if (!r.ok) throw new Error("No healthy DeepSeek IQ1_M server on 127.0.0.1:8110");
        await pi.setModel(model);
        ctx.ui.notify(`DeepSeek V4.1 Flash IQ1_M (42f812a1) · C=1 · effort=${effort}`, "info");
      } catch (e) {
        ctx.ui.notify(e.message, "warning");
      }
    },
  });

  pi.on("before_provider_request", (event, ctx) => {
    const prov = ctx.model?.provider;
    if (!prov || !LOCAL_PROVIDERS.has(prov)) return;
    const req = { ...event.payload };
    delete req.service_tier;
    const wire = prov === "nano-local"
      ? (effort === "off" ? "none" : effort)
      : (prov === "vegajet-qwen4" ? (effort === "max" ? "xhigh" : effort) : effort);
    if (req.reasoning_effort == null) req.reasoning_effort = wire;
    return req;
  });

  pi.registerTool({
    name: "swarm_run",
    label: "Local Swarm (fanout / relay / escalate)",
    description: "Run local swarm primitive (fanout, clean-artifact relay, or escalate) on HY4.1, Nano, or Qwen4 in isolated workspaces.",
    parameters: Type.Object({
      action: Type.Union([Type.Literal("fanout"), Type.Literal("relay"), Type.Literal("escalate")]),
      task: Type.Optional(Type.String()),
      out: Type.String(),
      model: Type.Optional(Type.Union([Type.Literal("auto"), Type.Literal("hy41"), Type.Literal("nano"), Type.Literal("qwen4"), Type.Literal("ds41")])),
      effort: Type.Optional(Type.Union(["auto", ...EFFORTS].map(e => Type.Literal(e)))),
      workers: Type.Optional(Type.Integer({ minimum: 1, maximum: 16 })),
      legs: Type.Optional(Type.Integer({ minimum: 1, maximum: 10 })),
      context: Type.Optional(Type.String()),
      verify: Type.Optional(Type.String()),
      repo: Type.Optional(Type.String()),
      failures: Type.Optional(Type.String()),
    }),
    async execute(_id, p, signal, _update, ctx) {
      const args = [p.action, "--out", p.out, "--effort", p.effort || effort];
      if (p.action === "escalate") {
        if (!p.failures) throw new Error("escalate requires failures JSONL path");
        args.push("--failures", p.failures, "--to-model", p.model && p.model !== "auto" ? p.model : "hy41");
        if (p.workers) args.push("--workers", String(p.workers));
      } else {
        if (!p.task) throw new Error(`${p.action} requires task`);
        args.push("--task", p.task, "--model", p.model || "auto");
        if (p.context) args.push("--context",p.context);
        if (p.verify) args.push("--verify", p.verify);
        if (p.repo) args.push("--repo", p.repo);
        if (p.action === "fanout" && p.workers) args.push("--workers", String(p.workers));
        if (p.action === "relay" && p.legs) args.push("--legs", String(p.legs));
      }
      const swarmBin = process.env.VEGAJET_SWARM_BIN || join(homedir(), ".local", "bin", "swarm");
      const { stdout, stderr } = await run(swarmBin, args, {
        cwd: ctx.cwd, signal, maxBuffer: 4 << 20, env: { ...process.env, SWARM_EFFORT: p.effort || effort },
      });
      return { content: [{ type: "text", text: (stdout || stderr || "done").trim() }] };
    },
  });
}
