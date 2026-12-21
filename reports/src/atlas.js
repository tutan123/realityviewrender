(() => {
  const progress = document.getElementById("progress");
  const toTop = document.querySelector(".totop");
  const links = [...document.querySelectorAll(".topnav a[href^='#']")];
  const zones = links.map(a => document.querySelector(a.getAttribute("href"))).filter(Boolean);
  const versions = [...document.querySelectorAll(".version[id]")];
  const chips = [...document.querySelectorAll(".era-links a")];

  function onScroll() {
    const max = document.documentElement.scrollHeight - innerHeight;
    const ratio = max > 0 ? Math.min(1, Math.max(0, scrollY / max)) : 0;
    if (progress) progress.style.width = (ratio * 100).toFixed(2) + "%";
    if (toTop) toTop.classList.toggle("show", scrollY > 900);
    let active = "";
    for (const zone of zones) {
      if (zone.getBoundingClientRect().top <= 135) active = "#" + zone.id;
    }
    for (const a of links) a.classList.toggle("active", a.getAttribute("href") === active);
    let seen = "";
    for (const v of versions) {
      if (v.getBoundingClientRect().top <= 160) seen = "#" + v.id;
    }
    for (const c of chips) {
      const on = c.getAttribute("href") === seen;
      c.style.background = on ? "var(--ink)" : "";
      c.style.color = on ? "var(--mint)" : "";
    }
  }
  addEventListener("scroll", onScroll, { passive: true });
  addEventListener("resize", onScroll);

  // Only one clip makes sound/plays at a time. Muting is left to the reader.
  const clips = [...document.querySelectorAll("video")];
  for (const clip of clips) {
    clip.addEventListener("play", () => {
      for (const other of clips) if (other !== clip) other.pause();
    });
  }
  if (matchMedia("(prefers-reduced-motion: reduce)").matches) {
    for (const clip of clips) clip.removeAttribute("autoplay");
  }
  onScroll();
})();
