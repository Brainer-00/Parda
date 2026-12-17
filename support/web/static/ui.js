() => {
  // Decorate persistent native labels without mirroring state or sending events.
  // Observe only added/removed nodes; do not re-run on every camera frame.
  function decorate() {
    document.querySelectorAll(".parda-switch label").forEach(label => {
      const input = label.querySelector('input[type="checkbox"]');
      if (!input) return;
      input.setAttribute("role", "switch");
      if (!label.querySelector(".parda-switch-track")) {
        const track = document.createElement("span");
        track.className = "parda-switch-track";
        track.setAttribute("aria-hidden", "true");
        const thumb = document.createElement("span");
        thumb.className = "parda-switch-thumb";
        track.appendChild(thumb);
        label.appendChild(track);
      }
      if (!label.querySelector(".parda-row-icon")) {
        const icon = document.createElement("span");
        icon.className = "parda-row-icon";
        icon.setAttribute("aria-hidden", "true");
        label.insertBefore(icon, label.firstChild);
      }
      label.classList.add("parda-enhanced");
    });
  }
  let scheduled = false;
  const observer = new MutationObserver(records => {
    const relevant = records.some(record => Array.from(record.addedNodes).some(node =>
      node.nodeType === 1 && (node.matches(".parda-switch, .parda-switch label") ||
      node.querySelector(".parda-switch label") ||
      (node.matches('input[type="checkbox"]') && node.closest(".parda-switch")))));
    if (relevant && !scheduled) {
      scheduled = true;
      requestAnimationFrame(() => { scheduled = false; decorate(); });
    }
  });
  observer.observe(document.body, {childList: true, subtree: true});
  decorate();
  // Task activity remains visible in the rail while browsing other modes.
  async function refreshTask() {
    const target = document.getElementById("parda-task-status");
    if (target) {
      try {
        const response = await fetch("/parda/task", {cache:"no-store"});
        if (response.ok) {
          const task = await response.json();
          target.textContent = task ? task.section + (task.cancelling ? " · stopping…" : " · " + task.stage) : "";
          const stop = document.getElementById("parda-stop-active");
          if (stop) stop.hidden = !task;
        }
      } catch { /* no stale success claims */ target.textContent = ""; }
    }
    setTimeout(refreshTask, 700);
  }
  refreshTask();
}
