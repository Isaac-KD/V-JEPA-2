(() => {
  const BASE = window.VIDEO_BASE ?? (document.currentScript ? new URL("./", document.currentScript.src).href : "");
  const VIDEOS = [
    {
      id: "1_as_published",
      sectionLabel: "1",
      title: "V-JEPA 2 ignores the hit",
      video: "videos/1_as_published.mp4",
      thumb: "thumbs/1_as_published.jpg",
    },
    {
      id: "2_our_loss",
      sectionLabel: "2",
      title: "Loss on moving patches",
      video: "videos/2_our_loss.mp4",
      thumb: "thumbs/2_our_loss.jpg",
    },
    {
      id: "3_before_and_after",
      sectionLabel: "3",
      title: "Before & after fine-tuning",
      video: "videos/3_before_and_after.mp4",
      thumb: "thumbs/3_before_and_after.jpg",
    },
    {
      id: "3b_other_trainings",
      sectionLabel: "3b",
      title: "VideoMAE, all-retrained & LoRA",
      video: "videos/3b_other_trainings.mp4",
      thumb: "thumbs/3b_other_trainings.jpg",
    },
    {
      id: "4a_blue_ball",
      sectionLabel: "4a",
      title: "Unseen blue ball",
      video: "videos/4a_blue_ball.mp4",
      thumb: "thumbs/4a_blue_ball.jpg",
    },
    {
      id: "4b_block",
      sectionLabel: "4b",
      title: "Unseen green block",
      video: "videos/4b_block.mp4",
      thumb: "thumbs/4b_block.jpg",
    },
    {
      id: "5_real_films",
      sectionLabel: "5",
      title: "Real films (Physics 101)",
      video: "videos/5_real_films.mp4",
      thumb: "thumbs/5_real_films.jpg",
    },
  ];

  const grid = document.getElementById("video-grid");
  const modal = document.getElementById("modal");
  const modalVideo = document.getElementById("modal-video");
  const modalBadge = document.getElementById("modal-badge");
  const modalTitle = document.getElementById("modal-title");
  const prevBtn = document.getElementById("prev-btn");
  const nextBtn = document.getElementById("next-btn");
  const navCounter = document.getElementById("nav-counter");
  const speedBtns = Array.from(document.querySelectorAll(".speed-btn"));

  let currentIndex = -1;
  let currentSpeed = 1;
  let lastFocusedEl = null;

  VIDEOS.forEach((item, idx) => {
    const card = document.createElement("button");
    card.type = "button";
    card.className = "video-card";
    card.setAttribute("aria-label", `${item.sectionLabel} ${item.title}`);
    card.innerHTML = `
      <div class="card-header">
        <span class="section-pill">${item.sectionLabel}</span>
        <h2 class="card-title" title="${item.title}">${item.title}</h2>
      </div>
      <div class="card-thumb-wrap">
        <img class="card-thumb" src="${BASE}${item.thumb}" alt="${item.sectionLabel} ${item.title}" loading="lazy" />
        <div class="play-overlay" aria-hidden="true">
          <span class="play-btn">
            <svg width="18" height="18" viewBox="0 0 20 20" fill="currentColor">
              <path d="M5 3.5l12 6.5-12 6.5V3.5z" />
            </svg>
          </span>
        </div>
      </div>
    `;
    card.addEventListener("click", () => openModal(idx, card));
    grid.appendChild(card);
  });

  function updateModal(item) {
    modalBadge.textContent = item.sectionLabel;
    modalTitle.textContent = item.title;
    modalVideo.poster = `${BASE}${item.thumb}`;
    modalVideo.src = `${BASE}${item.video}`;
    modalVideo.playbackRate = currentSpeed;
    modalVideo.play().catch(() => {});
    navCounter.textContent = `${currentIndex + 1} / ${VIDEOS.length}`;
    if (window.location.hash !== `#${item.id}`) {
      history.replaceState(null, "", `#${item.id}`);
    }
  }

  function openModal(idx, triggerEl) {
    currentIndex = idx;
    if (triggerEl) lastFocusedEl = triggerEl;
    updateModal(VIDEOS[currentIndex]);
    modal.hidden = false;
    document.body.classList.add("modal-open");
    modal.querySelector(".modal-close").focus();
  }

  function closeModal() {
    if (modal.hidden) return;
    modal.hidden = true;
    document.body.classList.remove("modal-open");
    modalVideo.pause();
    modalVideo.removeAttribute("src");
    modalVideo.load();
    if (window.location.hash) {
      history.replaceState(null, "", window.location.pathname + window.location.search);
    }
    if (lastFocusedEl) {
      lastFocusedEl.focus();
      lastFocusedEl = null;
    }
  }

  function stepModal(delta) {
    if (modal.hidden) return;
    currentIndex = (currentIndex + delta + VIDEOS.length) % VIDEOS.length;
    updateModal(VIDEOS[currentIndex]);
  }

  modal.querySelectorAll("[data-close-modal]").forEach((el) => {
    el.addEventListener("click", closeModal);
  });

  prevBtn.addEventListener("click", () => stepModal(-1));
  nextBtn.addEventListener("click", () => stepModal(1));

  speedBtns.forEach((btn) => {
    btn.addEventListener("click", () => {
      const rate = parseFloat(btn.dataset.speed);
      currentSpeed = rate;
      modalVideo.playbackRate = rate;
      speedBtns.forEach((b) => b.classList.toggle("is-active", b === btn));
    });
  });

  document.addEventListener("keydown", (e) => {
    if (modal.hidden) return;
    if (e.key === "Escape") {
      closeModal();
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      stepModal(-1);
    } else if (e.key === "ArrowRight") {
      e.preventDefault();
      stepModal(1);
    } else if (e.key === " " && document.activeElement !== modalVideo && e.target.tagName !== "BUTTON" && e.target.tagName !== "A") {
      e.preventDefault();
      if (modalVideo.paused) modalVideo.play().catch(() => {});
      else modalVideo.pause();
    }
  });

  function openFromHash() {
    const hashId = window.location.hash.replace(/^#/, "");
    if (!hashId) return;
    const idx = VIDEOS.findIndex((v) => v.id === hashId);
    if (idx !== -1) openModal(idx, null);
  }

  openFromHash();
  window.addEventListener("hashchange", openFromHash);
})();
