// Enable OpenAI Codex fast/priority service tier for gpt-* / openai-codex models (or when PI_CODEX_FAST=1)
export default function (pi) {
  pi.on("before_provider_request", (event) => {
    if (event.payload && typeof event.payload === "object") {
      const m = String(event.payload.model || "");
      if (process.env.PI_CODEX_FAST === "1" || m.startsWith("gpt-")) {
        event.payload.service_tier = "priority";
        return event.payload;
      }
    }
  });
}
