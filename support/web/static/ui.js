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
}