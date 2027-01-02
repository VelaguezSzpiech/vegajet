// Pi estimates tokens from text length. The local server clamps this ceiling
// to the actual Tekken count and available positions on every request.
export default function(pi) {
  pi.on("before_provider_request", event => {
    const p = event.payload;
    if (p?.model === "mistral-5-nano") {
      delete p.max_tokens;
      p.max_completion_tokens = 4096;
      return p;
    }
  });
}
