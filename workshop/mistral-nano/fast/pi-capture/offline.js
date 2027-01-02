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
  if (profile === "fast" || profile === "fast-turbo") {
    // Register before Pi selects the model. No per-HOME models.json is required.
    const contextWindow = Number(process.env.NANO_CONTEXT_WINDOW);
    if (!Number.isInteger(contextWindow) || contextWindow < 262144 || contextWindow > 1048576)
      throw Error("Invalid Nano context window");
    pi.registerProvider("nano-local", {
      baseUrl: "http://127.0.0.1:1/v1", api: "openai-completions", apiKey: "local",
      models: [{id: "mistral-5-nano", name: `Nano ${profile}`, reasoning: false,
        input: ["text"], contextWindow, maxTokens: 4096,
        cost: {input:0, output:0, cacheRead:0, cacheWrite:0},
        compat: {supportsDeveloperRole:false, supportsStore:false, supportsReasoningEffort:false}}]
    });
  }
  pi.on("before_provider_request", (event, ctx) => {
    const p = event.payload;
    if (p?.model === "mistral-5-nano") {
      if (profile) p.nano_profile = profile;
      if (process.env.NANO_PI_MODE === "nano-swarm") return p; // retain short-session budgets
      if (p.messages?.some((m, i) => m.role === "user" && p.messages[i+1]?.role === "user")) {
        p.messages = restoreEmptyTurns(p.messages, ctx.sessionManager.getBranch());
      }
      delete p.max_tokens;
      p.reasoning_effort = "low";
      p.max_completion_tokens = 4096;
      return p;
    }
  });
}
