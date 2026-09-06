/**
 * UI Interaction & Micro-Interactions Controller for Epilepsy CDSS Workstation
 * Theme: Modern Cool Slate & Bento Diagnostic Workstation
 * Standards: Subtle Spotlight Tracking, Smooth Number Counters, Zero Fake Gimmicks
 */

(function () {
  "use strict";

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initApp);
  } else {
    initApp();
  }

  function initApp() {
    initPreloader(() => {
      initEntranceMotion();
      initNumberCounters();
      initSpotlightHover();
    });
  }

  /* --------------------------------------------------------------------------
     1. Quick Preloader Sequence
     -------------------------------------------------------------------------- */
  function initPreloader(callback) {
    const preloader = document.getElementById("app-preloader");
    const barEl = document.getElementById("preloader-bar");
    const seen = sessionStorage.getItem("epilepsy_cdss_preloader_seen");

    if (seen || !preloader || prefersReducedMotion) {
      if (preloader) preloader.style.display = "none";
      if (callback) callback();
      return;
    }

    let p = 0;
    const interval = setInterval(() => {
      p += 25;
      if (barEl) barEl.style.width = p + "%";
      if (p >= 100) {
        clearInterval(interval);
        sessionStorage.setItem("epilepsy_cdss_preloader_seen", "true");
        preloader.style.opacity = "0";
        preloader.style.transition = "opacity 0.2s ease";
        setTimeout(() => {
          preloader.style.display = "none";
          if (callback) callback();
        }, 200);
      }
    }, 40);
  }

  /* --------------------------------------------------------------------------
     2. Entrance Animations
     -------------------------------------------------------------------------- */
  function initEntranceMotion() {
    if (prefersReducedMotion || typeof gsap === "undefined") return;

    gsap.from(".page-header", {
      y: 8,
      opacity: 0,
      duration: 0.3,
      ease: "power2.out"
    });

    gsap.from(".bento-card, .stat-editorial-box, .table-card", {
      y: 12,
      opacity: 0,
      duration: 0.35,
      stagger: 0.05,
      ease: "power2.out"
    });
  }

  /* --------------------------------------------------------------------------
     3. Smooth Number Counters
     -------------------------------------------------------------------------- */
  function initNumberCounters() {
    const counterElements = document.querySelectorAll("[data-counter-target]");
    if (!counterElements.length) return;

    counterElements.forEach((el) => {
      const targetStr = el.getAttribute("data-counter-target");
      if (!targetStr) return;
      const target = parseFloat(targetStr.replace(/,/g, ""));
      if (isNaN(target)) return;

      const suffix = el.getAttribute("data-counter-suffix") || "";
      const prefix = el.getAttribute("data-counter-prefix") || "";
      const isFloat = targetStr.includes(".");

      if (prefersReducedMotion) {
        el.textContent = `${prefix}${target.toLocaleString()}${suffix}`;
        return;
      }

      let current = 0;
      const duration = 800; // ms
      const steps = 30;
      const increment = target / steps;
      const stepTime = duration / steps;

      const timer = setInterval(() => {
        current += increment;
        if (current >= target) {
          current = target;
          clearInterval(timer);
        }
        const displayVal = isFloat
          ? current.toFixed(1)
          : Math.round(current).toLocaleString();
        el.textContent = `${prefix}${displayVal}${suffix}`;
      }, stepTime);
    });
  }

  /* --------------------------------------------------------------------------
     4. Spotlight Radial Hover Tracking
     -------------------------------------------------------------------------- */
  function initSpotlightHover() {
    if (prefersReducedMotion) return;
    const cards = document.querySelectorAll(".bento-card, .stat-editorial-box");
    if (!cards.length) return;

    cards.forEach((card) => {
      card.addEventListener("mousemove", (e) => {
        const rect = card.getBoundingClientRect();
        const x = e.clientX - rect.left;
        const y = e.clientY - rect.top;
        card.style.setProperty("--mouse-x", `${x}px`);
        card.style.setProperty("--mouse-y", `${y}px`);
      });
    });
  }
})();
