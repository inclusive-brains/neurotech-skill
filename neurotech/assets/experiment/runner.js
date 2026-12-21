// Plays design.json, one screen after the other, and sends a marker when a screen appears.
// Nothing is decided here: the order of trials was drawn when the experiment was created.
(async function () {
  const params = new URLSearchParams(location.search);
  const fast = Math.max(1, Number(params.get("fast")) || 1);   // ?fast=20 plays it 20 times faster, for testing
  const design = await (await fetch("design.json", { cache: "no-store" })).json();
  document.title = design.title;
  const status = document.getElementById("status");
  const kept = [];            // every marker, also kept here in case no recorder is listening
  let recorder = true;        // false once a marker could not be delivered

  function post(path, body) {
    return fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), keepalive: true })
      .then((r) => { if (!r.ok) throw new Error(r.status); })
      .catch(() => { recorder = false; status.textContent = "No recorder: markers are kept in the page only."; });
  }

  function mark(label, extra) {
    const marker = Object.assign({ label: label, t_page_ms: performance.now() }, extra || {});
    if (document.visibilityState !== "visible") marker.hidden = true;   // the page was not in front: its timing means nothing
    if (!document.fullscreenElement) marker.windowed = true;            // other windows and notifications could be seen
    kept.push(marker);
    post("/marker", marker);
  }

  // The screen's refresh rate, counted over a second: the marker's precision is one frame
  const frames = await new Promise((resolve) => {
    let count = 0;
    const start = performance.now();
    (function tick(now) { count += 1; if (now - start < 1000) requestAnimationFrame(tick); else resolve(count - 1); })(start);
  });
  // A page that is not in front is drawn once a second or less: that is not the screen's rate
  await post("/session", { design: design.paradigm, seed: design.seed, refresh_hz: frames >= 20 ? frames : null, fast: fast, user_agent: navigator.userAgent,
                           screen: [screen.width, screen.height] });

  let finished = false;
  const jsPsych = initJsPsych({
    on_finish: () => finish("finished"),
  });

  function finish(outcome) {
    if (finished) return;
    finished = true;
    mark("experiment_" + outcome);
    const behaviour = jsPsych.data.get().filter({ scored: true });
    post("/data", { outcome: outcome, behaviour_csv: behaviour.csv(), all_json: jsPsych.data.get().json(), markers: kept }).then(() => {
      const done = "<p>" + (outcome === "finished" ? "Done. Thank you." : "Stopped.") + "</p>";
      document.body.innerHTML = done + (recorder ? "<p>The recording was saved. You can close this page.</p>"
        : "<p>No recorder was running: <a id='save' href='#'>download the markers and answers</a>.</p>");
      const link = document.getElementById("save");
      if (link) {
        link.href = URL.createObjectURL(new Blob([JSON.stringify({ design: design.paradigm, seed: design.seed, markers: kept,
          data: JSON.parse(jsPsych.data.get().json()) })], { type: "application/json" }));
        link.download = design.paradigm + "_markers.json";
      }
    });
  }

  function tone() {
    try {
      const audio = new (window.AudioContext || window.webkitAudioContext)();
      const osc = audio.createOscillator(), gain = audio.createGain();
      osc.frequency.value = 660; gain.gain.value = 0.2;
      osc.connect(gain); gain.connect(audio.destination);
      osc.start(); osc.stop(audio.currentTime + 0.6);
    } catch (e) { /* no audio: the next screen still appears */ }
  }

  let current = null;   // the screen being shown, for the key listener
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !finished) {
      jsPsych.abortExperiment("");
      finish("stopped");
    } else if (current && current.keys.includes(event.key) && !current.answered) {
      current.answered = true;
      mark("response", { step: current.index, key: event.key });
    }
  });

  const timeline = [{
    type: jsPsychHtmlButtonResponse,
    stimulus: "<h2>" + design.title + "</h2><p>You can stop at any moment with the <b>Esc</b> key.</p>" +
              "<p>The page will go full screen. Sit comfortably, and start when you are ready.</p>",
    choices: ["Begin"],
  }];
  if (fast === 1) timeline.push({ type: jsPsychFullscreen, fullscreen_mode: true, message: "<p>Full screen</p>", button_label: "Continue" });

  design.steps.forEach((step, index) => {
    if (step.kind === "message") {
      timeline.push({
        type: jsPsychHtmlButtonResponse, stimulus: step.html, choices: [step.button || "Continue"],
        trial_duration: fast > 1 ? 150 : null,
        on_load: () => mark("message", { step: index }),
      });
      return;
    }
    const scored = step.correct_key !== undefined;
    timeline.push({
      type: jsPsychHtmlKeyboardResponse,
      stimulus: step.html || "",
      choices: step.keys.length ? step.keys : "NO_KEYS",
      trial_duration: step.ms / fast,
      response_ends_trial: false,
      data: { step: index, kind: step.kind, marker: step.marker, scored: scored, correct_key: step.correct_key || null,
              trial_number: step.trial || null, level: step.level || null },
      on_load: () => {
        current = { index: index, keys: step.keys, answered: false };
        // Two animation frames: the marker leaves when the browser has drawn the screen, not when it was asked to.
        // A page that is not in front gets no frames: the marker leaves at once, flagged
        if (step.marker && document.visibilityState !== "visible") mark(step.marker, { step: index });
        else if (step.marker) requestAnimationFrame(() => requestAnimationFrame(() => mark(step.marker, { step: index })));
      },
      on_finish: (data) => {
        current = null;
        if (scored) data.correct = (data.response || null) === (step.correct_key || null);
        if (step.answers === "previous" && data.response !== null) {
          // An answer given after the stimulus left the screen belongs to that stimulus: most answers come then
          const before = jsPsych.data.get().filter({ step: index - 1 }).values()[0];
          if (before && before.scored && before.response === null) {
            before.response = data.response;
            before.rt = design.steps[index - 1].ms / fast + data.rt;
            before.correct = before.response === (before.correct_key || null);
          }
        }
        if (step.tone_at_end) tone();
      },
    });
  });

  jsPsych.run(timeline);
})();
