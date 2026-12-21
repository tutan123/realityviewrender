(() => {
  const bar = document.getElementById("paper-progress");
  const top = document.querySelector(".paper-top");
  const links = [...document.querySelectorAll(".paper-nav a[href^='#']")];
  const zones = links.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  function update() {
    const h = document.documentElement.scrollHeight - innerHeight;
    if (bar) bar.style.width = (h > 0 ? Math.min(100, Math.max(0, scrollY / h * 100)) : 0) + "%";
    if (top) top.classList.toggle("show", scrollY > 1000);
    let active = "";
    for (const z of zones) if (z.getBoundingClientRect().top <= 140) active = "#" + z.id;
    for (const a of links) a.classList.toggle("active", a.getAttribute("href") === active);
  }
  addEventListener("scroll", update, { passive: true });
  addEventListener("resize", update);
  // Clicking a source anchor copies the citation to the clipboard when permitted.
  for (const a of document.querySelectorAll(".anchor[data-cite]")) {
    a.title = "点击复制出处：" + a.dataset.cite;
    a.addEventListener("click", async (event) => {
      event.preventDefault();
      try { await navigator.clipboard.writeText(a.dataset.cite); a.classList.add("copied"); a.textContent = "已复制 " + a.dataset.cite; }
      catch (_) { /* file:// clipboard may be blocked; title still exposes the citation */ }
    });
  }
  update();
})();
