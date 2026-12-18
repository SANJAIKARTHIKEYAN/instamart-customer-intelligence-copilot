"use strict";
(() => {
  const panel = document.getElementById("policy");
  const buttons = [...panel.querySelectorAll("button")];
  const answer = document.getElementById("answer");
  const citation = document.getElementById("citation");
  const topic = document.getElementById("topic");
  const output = document.getElementById("evidence");
  let pending = false;

  async function ask(button) {
    if (pending) return;
    pending = true;
    buttons.forEach(item => {
      item.setAttribute("aria-pressed", String(item === button));
      item.setAttribute("aria-disabled", "true");
    });
    topic.textContent = button.textContent;
    answer.textContent = "Checking the synthetic policies…";
    citation.textContent = "";
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), 10000);
    try {
      const response = await fetch("/api/v1/policy", {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({question_id: button.value}),
        signal: controller.signal
      });
      if (response.status === 429) {
        answer.textContent = "Policy requests are limited. Wait a minute and select the question again.";
        return;
      }
      if (!response.ok) throw Error();
      const data = await response.json();
      const fallback = data.mode === "local" && ["timeout","unavailable"].includes(data.fallback);
      if ((!fallback && data.mode !== panel.dataset.mode) || typeof data.answer !== "string") throw Error();
      if (data.status === "supported" && data.sources.length === 1) {
        const source = data.sources[0];
        citation.textContent = "Source [" + source.id + "] · " + source.document;
      } else if (data.status !== "unsupported" || data.sources.length) {
        throw Error();
      }
      answer.textContent = (fallback ? "Local fallback (provider " + data.fallback + "). " : "") + data.answer;
    } catch {
      answer.textContent = "Policy lookup unavailable. Select a question to try again.";
    } finally {
      clearTimeout(timer);
      pending = false;
      buttons.forEach(item => item.removeAttribute("aria-disabled"));
      if (panel.contains(document.activeElement) && window.matchMedia("(max-width: 820px)").matches) {
        output.focus();
      }
    }
  }
  buttons.forEach(button => button.addEventListener("click", () => ask(button)));
})();
