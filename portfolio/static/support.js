"use strict";
(() => {
  const routes = {
    security_team: "Security team", premium_desk: "Premium desk",
    support_queue: "Support queue", human_review: "Human review"
  };
  const actions = {issued:"Simulated refund", escalated:"Simulated escalation", denied:"Request denied"};
  const money = new Intl.NumberFormat("en-IN", {style:"currency", currency:"INR"});
  for (const panel of document.querySelectorAll(".exercise")) {
    const kind = panel.dataset.kind;
    const output = panel.querySelector(".outcome");
    const buttons = [...panel.querySelectorAll("button")];
    let busy = false;
    async function run(button) {
      if (busy) return;
      busy = true;
      for (const item of buttons) {
        item.setAttribute("aria-pressed", String(item === button));
        item.setAttribute("aria-disabled", "true");
      }
      output.textContent = "Checking the synthetic case…";
      const timer = new AbortController();
      const stop = setTimeout(() => timer.abort(), 6000);
      try {
        const response = await fetch("/api/v1/" + kind, {
          method:"POST", headers:{"Content-Type":"application/json"},
          body:JSON.stringify({fixture:button.value}), signal:timer.signal
        });
        if (response.status === 429) {
          output.textContent = "Demo busy. Try again in a minute.";
          return;
        }
        if (!response.ok) throw Error();
        const result = await response.json();
        if (!result.simulation || result.mode !== panel.dataset.mode) throw Error();
        if (result.status === "handoff") {
          output.textContent = "Human review required. Provider response timed out or could not be verified. No action recorded.";
        } else if (kind === "triage") {
          output.textContent = result.category + " · " + routes[result.route] + " · " + result.priority + " priority";
        } else {
          const amount = result.amount_paise ? " · " + money.format(result.amount_paise / 100) : "";
          const note = result.repeat ? " Already recorded. No duplicate." : result.recorded ? " Recorded locally." : "";
          output.textContent = actions[result.status] + amount + ". " + result.reason + note;
        }
      } catch {
        output.textContent = "Result unavailable. Check the local service. Repeating a simulation cannot add a second action.";
      } finally {
        clearTimeout(stop);
        busy = false;
        buttons.forEach(item => item.removeAttribute("aria-disabled"));
      }
    }
    buttons.forEach(button => button.addEventListener("click", () => run(button)));
  }
})();
