(() => {
  const bar = document.getElementById('ts-progress');
  const links = [...document.querySelectorAll('.ts-nav a[href^="#"]')];
  const sections = links.map(a => document.querySelector(a.getAttribute('href'))).filter(Boolean);
  const tick = () => {
    const h = document.documentElement;
    const max = h.scrollHeight - h.clientHeight;
    bar.style.width = max > 0 ? Math.min(100, (h.scrollTop / max) * 100) + '%' : '0%';
  };
  addEventListener('scroll', tick, {passive:true}); tick();
  if ('IntersectionObserver' in window) {
    const io = new IntersectionObserver(entries => {
      const visible = entries.filter(e => e.isIntersecting).sort((a,b) => a.boundingClientRect.top - b.boundingClientRect.top);
      if (!visible.length) return;
      const id = '#' + visible[0].target.id;
      links.forEach(a => a.classList.toggle('active', a.getAttribute('href') === id));
    }, {rootMargin:'-18% 0px -70% 0px', threshold:0});
    sections.forEach(s => io.observe(s));
  }
  document.addEventListener('click', async (ev) => {
    const a = ev.target.closest('.anchor');
    if (!a) return;
    try { await navigator.clipboard.writeText(a.dataset.cite || ''); } catch (_) {}
  });
})();
