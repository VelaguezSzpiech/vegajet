// SPDX-License-Identifier: AGPL-3.0-only
// Pi client only. Never starts a server, claims a lease or sends a prompt.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { homedir } from "node:os";

const provider = "vegajet-hy41";
const id = "hy4.1-flash";
const endpoint = "http://127.0.0.1:8100";
const context = 1048576;
const efforts = ["max", "high", "medium", "low", "off"];

export function requireProfile(model) {
  if (!model || model.provider !== provider || model.id !== id ||
      model.baseUrl !== endpoint + "/v1" || model.api !== "openai-completions" ||
      model.contextWindow !== context || model.maxTokens < 16384 || model.maxTokens > 32768) {
    throw new Error("Check the local HY4.1 provider, native context and output limit in Pi.");
  }
}

export function localProfile() {
  const agentDir = process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi", "agent");
  const config = JSON.parse(readFileSync(join(agentDir, "models.json"), "utf8"));
  const p = config.providers?.[provider];
  const matches = p?.models?.filter(m => m.id === id);
  if (matches?.length !== 1) throw new Error("Expected one HY4.1 provider entry.");
  const m = matches[0];
  const model = { baseUrl: p.baseUrl, api: p.api, ...m, provider };
  requireProfile(model);
  if (model.samplingParams?.temperature !== 0 ||
      !model.compat?.supportsUsageInStreaming || model.compat?.maxTokensField !== "max_tokens")
    throw new Error("HY4.1 sampling or protocol configuration changed.");
  return model;
}

export function checkBackend(health, models, now = Number(process.hrtime.bigint())) {
  const rows = models?.data;
  if (!Array.isArray(rows) || rows.length !== 1 || rows[0]?.id !== id ||
      rows[0].context_length !== context || rows[0].max_model_len !== context ||
      health?.status !== "ok" || health.model !== id || health.weights !== "stock" ||
      health.context !== context || health.active_slots !== 1 || health.parked_slots !== 0)
    throw new Error("Expected a healthy stock HY4.1 endpoint with one native 1048576-token session.");
  const t = health.temperature;
  if (!Array.isArray(t) || t.length !== 5 || !t.every(Number.isSafeInteger) ||
      !(t[0] > 0 && t[0] < 75 && t[1] > 0 && t[1] < 95 && t[2] > 0 && t[2] < 133 &&
        t[3] === 0 && t[4] > 0 && t[4] <= now && now - t[4] <= 750000000))
    throw new Error("HY4.1 is paused or has no fresh valid temperature frame. Try after cooldown.");
}

async function get(path) {
  let response;
  try {
    response = await fetch(endpoint + path, { redirect: "error", signal: AbortSignal.timeout(2500) });
  } catch {
    throw new Error("No ready local HY4.1 server on 127.0.0.1:8100. No GPU job started.");
  }
  if (!response.ok) throw new Error("HY4.1 is unavailable, HTTP " + response.status);
  return response.json();
}

export async function ready() {
  const models = await get("/v1/models");
  const health = await get("/health");
  checkBackend(health, models);
}

export default function install(pi) {
  pi.registerCommand("hy41", {
    description: "Switch to the running stock HY4.1 Flash server, native 1M context",
    handler: async (args, ctx) => {
      try {
        if (args.trim() || !ctx.isIdle()) throw new Error("Use /hy41 without arguments between turns.");
        const model = ctx.modelRegistry.find(provider, id);
        requireProfile(model);
        await ready();
        if (!ctx.isIdle() || !await pi.setModel(model)) throw new Error("Pi could not select the local HY4.1 model.");
        const eff = (process.env.SWARM_EFFORT || "max").toLowerCase();
        ctx.ui.notify(`HY4.1 Flash · stock · 1048576 context · effort=${eff}`, "info");
      } catch (e) {
        ctx.ui.notify(e.message, "warning");
      }
    },
  });
  pi.on("before_provider_request", (event, ctx) => {
    if (ctx.model?.provider !== provider || event.payload?.model !== id) return;
    // The global Codex fast extension can add a provider-specific field.
    const request = { ...event.payload };
    delete request.service_tier;
    if (request.temperature == null) request.temperature = 0;
    if (process.env.SWARM_EFFORT && request.reasoning_effort == null) {
      request.reasoning_effort = process.env.SWARM_EFFORT.toLowerCase();
    }
    return request;
  });
}
