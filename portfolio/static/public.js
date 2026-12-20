"use strict";
(() => {
  const $ = (key) => document.getElementById(key);
  let still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  function motion() {
    document.body.classList.toggle("still", still);
    const btn = $("pause");
    btn.textContent = still ? "▶" : "Ⅱ";
    btn.title = still ? "Enable motion" : "Pause motion";
    btn.setAttribute("aria-label", btn.title);
  }
  motion();
  $("pause").onclick = () => {
    still = !still;
    motion();
  };
  function enhance(id) {
    const source = $(id),
      btn = document.createElement("button"),
      drawer = document.createElement("div"),
      list = document.createElement("div");
    const label = document.querySelector('label[for="' + id + '"]');
    btn.id = id + "-button";
    btn.className = "trigger";
    label.htmlFor = btn.id;
    label.id = id + "-label";
    btn.setAttribute("aria-labelledby", label.id + " " + btn.id);
    drawer.id = id + "-choices";
    drawer.className = "drawer";
    drawer.append(list);
    btn.setAttribute("aria-controls", drawer.id);
    const wrap = document.createElement("div");
    wrap.className = "picker";
    function position() {
      const r = btn.getBoundingClientRect(),
        below = window.innerHeight - r.bottom - 32,
        above = r.top - 32;
      const up = below < Math.min(268, list.scrollHeight) && above > below;
      drawer.classList.toggle("above", up);
      list.style.setProperty(
        "--room",
        Math.max(64, Math.min(270, up ? above : below)) + "px",
      );
    }
    function toggle(on) {
      wrap.classList.toggle("active", on);
      if (on) position();
      btn.setAttribute("aria-expanded", String(on));
      drawer.classList.toggle("open", on);
      drawer.inert = !on;
    }
    function update() {
      btn.textContent = source.options[source.selectedIndex].text;
      Array.from(list.children).forEach((b, i) =>
        b.setAttribute("aria-current", String(i === source.selectedIndex)),
      );
    }
    Array.from(source.options).forEach((opt, i) => {
      const b = document.createElement("button");
      b.textContent = opt.text;
      b.onclick = () => {
        source.selectedIndex = i;
        source.dispatchEvent(new Event("change"));
        update();
        toggle(false);
        btn.focus({ preventScroll: true });
      };
      list.append(b);
    });
    btn.onclick = () => toggle(drawer.inert);
    btn.onkeydown = (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        toggle(true);
        list.children[source.selectedIndex].focus();
      }
    };
    drawer.onkeydown = (e) => {
      let delta = { ArrowDown: 1, ArrowUp: -1 }[e.key];
      if (delta) {
        e.preventDefault();
        const a = Array.from(list.children);
        a[(a.indexOf(e.target) + delta + a.length) % a.length].focus();
      }
    };
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && !drawer.inert) {
        toggle(false);
        btn.focus();
      }
    });
    for (const ev of ["click", "focusin"])
      document.addEventListener(ev, (e) => {
        if (!drawer.contains(e.target) && !btn.contains(e.target))
          toggle(false);
      });
    source.after(wrap);
    wrap.append(btn, drawer);
    window.addEventListener("resize", () => {
      if (!drawer.inert) position();
    });
    window.addEventListener(
      "scroll",
      () => {
        if (!drawer.inert) position();
      },
      { passive: true },
    );
    source.hidden = true;
    update();
    toggle(false);
  }
  // Only issue same-origin requests for the server's allowlisted demo fixtures.
  const responses = new Map();
  async function post(endpoint, body) {
    const key = endpoint + JSON.stringify(body);
    if (!responses.has(key)) {
      const pending = fetch("/api/v1/" + endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(15000),
      })
        .then((response) => {
          if (!response.ok) throw new Error(String(response.status));
          return response.json();
        })
        .catch((error) => {
          responses.delete(key);
          throw error;
        });
      responses.set(key, pending);
    }
    return responses.get(key);
  }
  function text(tag, value) {
    const node = document.createElement(tag);
    node.textContent = value;
    return node;
  }
  function failed(node, error, retry) {
    const button = text("button", "Retry");
    button.onclick = retry;
    node.replaceChildren(
      text(
        "p",
        error.message === "429"
          ? "Demo limit reached. Retry in one minute."
          : "Result unavailable. Please try again.",
      ),
      button,
    );
  }
  const percent = (n) => (100 * n).toFixed(1) + "%";
  async function score(box) {
    box.textContent = "Calculating lapse risk…";
    try {
      const data = await post("predict", { preset: box.dataset.preset });
      const n = data.lapse_probability;
      if (
        !Number.isFinite(n) ||
        n < 0 ||
        n > 1 ||
        ![0, 1].includes(data.predicted_lapsed)
      )
        throw Error();
      const track = document.createElement("progress");
      track.max = 1;
      track.value = n;
      track.setAttribute("aria-label", "Lapse risk");
      const row = text("div", "");
      row.className = "row";
      row.append(
        text(
          "b",
          data.predicted_lapsed
            ? "More likely to lapse"
            : "More likely to return",
        ),
        text("span", percent(1 - n) + " return chance"),
      );
      box.replaceChildren(
        text("strong", percent(n)),
        text("span", " lapse risk"),
        track,
        row,
      );
    } catch (error) {
      failed(box, error, () => score(box));
    }
  }
  let started = false;
  window.loadComparison = () => {
    if (started || $("comparison").hidden) return;
    started = true;
    document.querySelectorAll("[data-preset]").forEach(score);
  };
  const routes = {
    security_team: [
      "Security team",
      "Suspected fraud takes priority over Premium status.",
    ],
    premium_desk: [
      "Premium desk",
      "This delivery issue goes to the priority team because the shopper is Premium.",
    ],
    support_queue: [
      "Support queue",
      "Standard billing and account issues go to general support.",
    ],
    human_review: [
      "Human review",
      "The system could not safely classify this request.",
    ],
  };
  function setupPicker(kind) {
    const input = $(kind),
      result = $(kind + "-answer");
    let serial = 0;
    async function show() {
      const seq = ++serial;
      result.textContent = "Loading…";
      try {
        const data = await post(
          kind,
          kind === "policy"
            ? { question_id: input.value }
            : { fixture: input.value },
        );
        if (seq !== serial) return;
        if (kind === "policy") {
          if (data.status === "unsupported") {
            result.replaceChildren(
              text("b", "No supporting policy"),
              text("p", data.answer),
              text("span", "Ask a support agent before relying on an answer."),
            );
          } else {
            const source = data.sources[0];
            result.replaceChildren(
              text("b", data.answer),
              text("p", "Source · " + source.document + " · " + source.id),
            );
          }
        } else {
          const [name, reason] = routes[data.route];
          const explanation =
            data.route === "support_queue"
              ? data.category === "billing"
                ? "A possible duplicate charge needs a billing review by general support."
                : "Sign-in problems go to general support for account access help."
              : reason;
          result.replaceChildren(
            text("b", name),
            text("p", explanation),
            text(
              "small",
              (data.category || "Review") +
                " · " +
                data.priority.toLowerCase() +
                " priority",
            ),
          );
        }
      } catch (error) {
        if (seq === serial) failed(result, error, show);
      }
    }
    input.addEventListener("change", show);
    enhance(kind);
    return show;
  }
  const lookups = ["policy", "triage"].map(setupPicker);
  function startSupport() {
    if (location.hash === "#support")
      lookups.splice(0).forEach((show) => show());
  }
  $("open-support").onclick = () => {
    location.hash = "support";
  };
  $("open-intelligence").onclick = () => {
    location.hash = "compare";
  };
  window.addEventListener("hashchange", startSupport);
  startSupport();
})();
