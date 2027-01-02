// Pi drops assistant turns containing only reasoning from its OpenAI
// transcript. Preserve the empty visible turn when the session proves it
// existed. Never send private thinking or invent a missing answer.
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
            !Array.isArray(reply.content) || !reply.content.length ||
            !reply.content.every(x => x.type === "thinking")) return messages;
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
  pi.on("before_provider_request", (event, ctx) => {
    const p = event.payload;
    if (p?.model === "mistral-5-nano") {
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
