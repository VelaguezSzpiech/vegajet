import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { execFile } from "node:child_process";
import { promisify } from "node:util";
import { mkdir } from "node:fs/promises";
import { homedir } from "node:os";
import { join } from "node:path";
import { createHash } from "node:crypto";

const run = promisify(execFile);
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
  pi.registerTool({
    name: "nano_swarm",
    label: "Local Nano swarm",
    description: "Run up to ten independent local workers (ten active on nano-swarm) in parallel. Reuse a lane number for a follow-up in this Pi session. No tools or filesystem access by the assistants.",
    parameters: Type.Object({tasks: Type.Array(Type.Object({
      lane: Type.Integer({ minimum: 1, maximum: 10 }),
      prompt: Type.String({ minLength: 1 })
    }), { minItems: 1, maxItems: 10 })}),
    executionMode: "sequential",
    async execute(_id, {tasks}, signal, _update, ctx) {
      if (new Set(tasks.map(t=>t.lane)).size !== tasks.length) throw Error("Duplicate Nano lane");
      const key = createHash("sha256").update(ctx.sessionManager.getSessionFile() ?? ctx.sessionManager.getSessionId()).digest("hex");
      const dir = join(homedir(), ".pi", "nano-long", "workers", key);
      await mkdir(dir, {recursive:true, mode:0o700});
      const replies = await Promise.all(tasks.map(async ({lane,prompt}) => {
        try {
          const job = run("/srv/dev-bulk/builds/m5n/pi-nano",
            ["--long", "--session", join(dir, lane+".jsonl")],
            {cwd:ctx.cwd,signal,maxBuffer:4<<20});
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
