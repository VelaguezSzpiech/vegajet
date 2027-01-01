// Pi drops assistant turns containing only reasoning from its OpenAI
// transcript. Preserve the empty visible turn when the session proves it
// existed. Never send private thinking or invent a missing answer.
function sameUser(a, b) {
  function text(m) {
    if (m?.role !== "user") return;
    if (typeof m.content === "string") return m.content;
    if (Array.isArray(m.content) &&
        m.content.every(x => x?.type === "text" && typeof x.text === "string")) {
      return m.content.map(x => x.text).join("");
    }
  }
  const expected = text(a);
  return expected !== undefined && expected === text(b);
}

export function restoreEmptyTurns(messages, branch) {
  const history = branch.filter(e => e.type === "message").map(e => e.message)
    .filter(m => m.role === "user" || m.role === "assistant");
  const result = [];
  let i = history.length - 1;
  for (let j = messages.length - 1; j >= 0; --j) {
    const m = messages[j];
    if (m.role === "user" || m.role === "assistant") {
      if (m.role === "user" && messages[j+1]?.role === "user") {
        const reply = history[i];
        if (reply?.role !== "assistant" || reply.stopReason !== "length" ||
            reply.model !== "mistral-5-nano" || reply.provider !== "nano-local" ||
            !Array.isArray(reply.content) || !reply.content.length ||
            !reply.content.every(x => x?.type === "thinking") ||
            !sameUser(m, history[i-1]) || !sameUser(messages[j+1], history[i+1])) return messages;
        result.push({role: "assistant", content: ""});
        --i;
      }
      if (history[i--]?.role !== m.role) return messages;
    }
    result.push(m);
  }
  return result.reverse();
}

// Pi estimates tokens from text length. The local server clamps this ceiling
// to the actual Tekken count and available positions on every request.
export default function(pi) {
  const profile = process.env.NANO_COMPLETION_PROFILE;
  const fast = ["fast", "fast-turbo", "fast-turbo-max"].includes(profile);
  const staged = ["swarm-stage", "swarm-stage-turbo", "swarm-turbo-max"].includes(profile);
  if (fast || staged) {
    // Register before Pi selects the model. No per-HOME models.json is required.
    const contextWindow = Number(process.env.NANO_CONTEXT_WINDOW);
    if (!Number.isInteger(contextWindow) || (fast ? contextWindow < 262144 || contextWindow > 1048576 : contextWindow !== 250880))
      throw Error("Invalid Nano context window");
    pi.registerProvider("nano-local", {
      baseUrl: "http://127.0.0.1:8137/v1", api: "openai-completions", apiKey: "local",
      models: [{id: "mistral-5-nano", name: "Nano " + profile, reasoning: false,
        input: ["text"], contextWindow, maxTokens: 16384,
        cost: {input:0, output:0, cacheRead:0, cacheWrite:0},
        compat: {supportsDeveloperRole:false, supportsStore:false, supportsReasoningEffort:false}}]
    });
  }
  pi.on("before_provider_request", (event, ctx) => {
    const p = event.payload;
    if (p?.model === "mistral-5-nano") {
      if (profile) p.nano_profile = profile;
      if (fast || staged) {
        p.nano_weights = process.env.NANO_COMPLETION_WEIGHTS || "original";
        const scale = process.env.NANO_COMPLETION_SCALE;
        if (scale && scale !== "-") p.concise_scale = Number(scale);
        else delete p.concise_scale;
      }
      if (process.env.NANO_PI_MODE === "nano-swarm") return p; // retain short-session budgets
      if (p.messages?.some((m, i) => m.role === "user" && p.messages[i+1]?.role === "user")) {
        p.messages = restoreEmptyTurns(p.messages, ctx.sessionManager.getBranch());
      }
      delete p.max_tokens;
      const effortRaw = (p.reasoning_effort || process.env.NANO_EFFORT || process.env.SWARM_EFFORT || "max").toLowerCase();
      p.reasoning_effort = ["off", "none", "no_think", "minimal"].includes(effortRaw) ? "none" : (effortRaw === "xhigh" ? "max" : effortRaw);
      p.max_completion_tokens = Math.max(16384, Number(p.max_completion_tokens || 16384));
      return p;
    }
  });
}
