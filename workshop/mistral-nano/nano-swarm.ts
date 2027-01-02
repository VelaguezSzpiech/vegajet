import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdir } from "node:fs/promises";
import { homedir } from "node:os";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { existsSync } from "node:fs";
import { createHash } from "node:crypto";

const run = promisify(execFile);
const names = ["q8", "turbo", "fast", "fast-turbo", "fast-turbo-max", "swarm-stage", "swarm-stage-turbo",
  "swarm-turbo-max", "fast-concise", "fast-turbo-concise", "fast-turbo-max-concise", "swarm-concise",
  "swarm-turbo-concise", "swarm-stage-concise", "swarm-stage-turbo-concise", "swarm-turbo-max-concise"];
type Reply = {lane: number, text?: string, error?: string, truncated?: boolean};

// Pi exits 1 after streaming the visible prefix of a length-limited reply.
// Only this specific diagnostic can be accompanied by usable partial prose.
export function failedReply(lane: number, e: any): Reply {
  if (e.code === 1 && !e.signal && typeof e.stdout === "string" &&
      typeof e.stderr === "string" &&
      e.stderr.trim() === "Response was truncated: the model reached its output token limit.") {
    return {lane, text: e.stdout.trim(), truncated: true};
  }
  return {lane, error: String(e.stderr || e.code || "Nano failed").slice(-500)};
}

export function renderReply(r: Reply) {
  const label = "Lane " + r.lane + (r.truncated ? " (output limit reached)" : "");
  return label + "\n" + (r.text || r.error || (r.truncated ? "No visible text." : "Empty response"));
}

export default function(pi: ExtensionAPI) {
  const pinned = process.env.NANO_SWARM_PROFILE;
  const maximum = pinned?.startsWith("fast") ? 4 : 10;
  const here = dirname(fileURLToPath(import.meta.url));
  pi.registerTool({
    name: "nano_swarm",
    label: "Local Nano swarm",
    description: `Run independent local workers in parallel. Up to four on a Fast profile, ten on a swarm profile. ${pinned ? `Pinned to ${pinned}.` : 'Omit profile for the running legacy swarm.'} Reuse a lane for follow-ups. No tools or filesystem access.`,
    parameters: Type.Object({profile: Type.Optional(Type.Union(names.map(name => Type.Literal(name)))),
      effort: Type.Optional(Type.Union([Type.Literal("max"), Type.Literal("high"), Type.Literal("medium"), Type.Literal("low"), Type.Literal("off")])),
      tasks: Type.Array(Type.Object({
      lane: Type.Integer({ minimum: 1, maximum }),
      prompt: Type.String({ minLength: 1 })
    }), { minItems: 1, maxItems: maximum })}),
    executionMode: "sequential",
    async execute(_id, {tasks, profile, effort}, signal, _update, ctx) {
      if (pinned && profile && pinned !== profile) throw Error(`Nano profile pinned to ${pinned}`);
      let selected = pinned ?? profile;
      if (selected && !names.includes(selected)) throw Error("Invalid Nano profile");
      const fast = selected?.startsWith("fast") === true;
      const cap = fast ? 4 : 10;
      if (!tasks.length || tasks.length > cap) throw Error(`Provide 1 to ${cap} tasks; use nano-swarm for 5–10`);
      if (tasks.some(t => !Number.isInteger(t.lane) || t.lane < 1 || t.lane > cap)) throw Error(`Use lanes 1 to ${cap}`);
      if (new Set(tasks.map(t=>t.lane)).size !== tasks.length) throw Error("Duplicate Nano lane");
      if (!selected) {
        // Resolve once, not independently in each worker during a restart.
        const client = join(here, "nano-delegate");
        const {stdout} = await run(existsSync(client) ? client : join(here, "nano_delegate.py"), ["--status"], {signal});
        selected = JSON.parse(stdout).profile;
        if (selected !== "q8" && selected !== "turbo") throw Error("Select a Fast or staged profile explicitly");
      }
      const key = createHash("sha256").update(ctx.sessionManager.getSessionFile() ?? ctx.sessionManager.getSessionId()).digest("hex");
      const legacy = selected === "q8" || selected === "turbo";
      const variant = process.env.NANO_WORKER_WEIGHTS === "heretic" ? "-heretic" : "";
      const mode = legacy ? "nano-long" : `nano-${selected}${variant}`;
      const dir = join(process.env.HOME || homedir(), ".pi", mode, "workers", key);
      await mkdir(dir, {recursive:true, mode:0o700});
      const replies = await Promise.all(tasks.map(async ({lane,prompt}) => {
        try {
          const job = run(join(here, "pi-nano"),
            ["--long", "--session", join(dir, lane+".jsonl")],
            {cwd:ctx.cwd,signal,maxBuffer:4<<20,env:{...process.env,
              NANO_WORKER_PROFILE:selected, NANO_WORKERS:String(tasks.length),
              NANO_EFFORT:effort || process.env.NANO_EFFORT || process.env.SWARM_EFFORT || "max"}});
          // A full context is larger than Linux's argument limit.
          job.child.stdin?.on("error", () => {});
          job.child.stdin?.end(prompt);
          const {stdout} = await job;
          return {lane,text:stdout.trim()};
        } catch(e:any) {
          if(signal?.aborted) throw e;
          return failedReply(lane, e);
        }
      }));
      return {content:replies.map(r=>({type:"text" as const,text:renderReply(r)})),details:{replies}};
    }
  });
}
