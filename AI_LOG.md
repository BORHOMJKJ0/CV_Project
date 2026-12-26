# AI Assistance Log

This file records AI coding-assistant use per task, as required by the course.
The final discussion is unaided; every accepted suggestion must be understood
and verified by a team member. Entries marked "Project team" belong to the
team listed below.

## Team

- عمر حسن برهم
- يمان غسان بسطاطي
- محمد منير محمد الكنفاني
- معاذ بشار زكريا
- محمد أحمد عاشور

## 2026-12-12 — Planning — full project plan

- Tool: OpenCode AI assistant
- Request/purpose: derive a full execution plan from the course brief, the
  supplied examples and the existing engineering specification.
- Files affected: `../Cv/output/AR-Word-Search-Full-Project-Plan.md` (planning
  document outside the runtime repository).
- Accepted: structure, schedule, work packages, test matrix, risk register.
- Rejected: none at planning time.
- Verification: team read-through and Day-1 assumption confirmation pending.
- Member: Project team

## 2026-12-12 — Foundations, T1–T3 scaffold, T4/T5 integration

- Tool: OpenCode AI assistant
- Request/purpose: scaffold the professional Python package and implement the
  first working English straight-line pipeline: shared types/config, source,
  preprocessing, grid detection, template bank, reader, search, tracking and AR
  rendering.
- Files affected: `ar_wordsearch/`, `tools/`, `tests/`, `assets/en/bank.npz`,
  `README.md`, `requirements.txt`.
- Accepted: module boundaries, typed configuration, conservative tolerant-search
  gates, synthetic verification approach.
- Rejected: per-sample hardcoded coordinates/answers; using the supplied
  solution images as templates; any ML/OCR dependency.
- Verification performed during development:
  - `python -m unittest discover -s tests -v` (all tests green).
  - Both supplied stills read at 100% cell accuracy and produce the eight oracle
    paths with `ROBOT` absent.
  - Synthetic moving-paper sequence reaches `TRACK`, survives motion, loses the
    sheet on a blank scene, and reacquires the second example.
- Pending independent verification by a team member.
- Member: Project team

## 2026-12-12 — Optional T6 and B2 implementation

- Tool: OpenCode AI assistant
- Request/purpose: implement the optional make-up NumPy modules and the B2
  free-path search/benchmark while keeping the runtime independent of OpenCV in
  those modules.
- Files affected: `makeup/`, `tests/test_makeup.py`, `bench/makeup.py`,
  `search/trie.py`, `search/free.py`, `tests/test_free.py`, `bench/free.py`.
- Accepted: union-find components, normalized DLT/RANSAC, block-wise NCC,
  trie-pruned backtracking.
- Rejected: importing OpenCV inside any `makeup/` module; capping B2 paths.
- Verification:
  - `tests/test_makeup.py` (13 tests) and `tests/test_free.py` pass.
  - T6 comparison: RANSAC inlier recovery 1.0, median residual ~0.32 px,
    NCC max error ~4e-7, morphology/partition equality.
  - B2 16×16 / 10-word search median ~0.31 ms, p95 ~0.49 ms.
- Pending independent verification by a team member.
- Member: Project team

## 2026-12-13 — B1 Arabic, extras, evidence recorder

- Tool: OpenCode AI assistant
- Request/purpose: implement the remaining optional B1 Arabic pipeline, the five
  recommended extras, and the full run-evidence recorder.
- Files affected: `reader/arabic.py`, `tools/generate_arabic_bank.py`,
  `assets/ar/arabic_atlas.npz`, `extras/*.py`, `evidence.py`, `app.py`,
  `grid/*`, `reader/*`, `tracking/*`, `render/hud.py`, tests and fixtures.
- Accepted: isolated Arabic glyph atlas, body/dot split with full-template
  tie-break, One Euro/Tenengrad/forward-backward/autocorrelation/chamfer
  modules, per-frame `run.json`.
- Rejected: importing Pillow at runtime; using the supplied English solutions as
  Arabic training data; claiming physical tilt/occlusion measurements from
  synthetic data.
- Verification:
  - `tests/test_arabic.py` (5 tests) passes; an Arabic 8x8 board reads four
    target words and rejects an absent word.
  - `tests/test_extras.py` (6 tests) passes.
  - `python -m bench.arabic`: English top-1 1.000, Arabic top-1 ~0.991 on atlas
    glyphs.
  - Full offline acceptance (26/26) covers mirror, HUD stress, Arabic, sheet
    replacement, frame-gap reset, all extras and the synthetic state machine.
  - The Arabic task labels use connected Presentation-Forms-B glyphs; the grid
    remains isolated as required by B1.
- Pending independent verification by a team member; physical Arabic print and
  camera tests remain.
- Member: Project team

## 2026-12-14 — Desktop control center UI

- Tool: OpenCode AI assistant. DeepSeek V4.1 Flash 1017 subagent used for the
  user-guide draft and for aligning control labels in the guide.
- Request/purpose: add a full desktop interface for configuring and launching the
  solver: word entry/import/export, English/Arabic and straight/B2 modes, webcam
  or Android-phone connection with preview, live logs and evidence access.
- Files affected: `ar_wordsearch/ui.py`, `ar_wordsearch/__main__.py`,
  `tests/test_ui.py`, `docs/UI_GUIDE.md`, `README.md`, `.gitignore`.
- Accepted: standard-library Tkinter control center; the solver stays a child
  process with a preserved OpenCV video window; per-user persistent settings;
  phone probing reuses `phone_setup.py`; adaptive page scrolling; validation
  reuses `words.py`; UTF-8 unbuffered child output.
- Design pass: Bahnschrift display type with Segoe UI body and Consolas data,
  authored Canvas line icons, live session-readiness dots, a Phone → Wi-Fi →
  OpenCV signal diagram for the phone preview, state-coloured phone status,
  a pulsing running-state indicator, and a balanced two-column workspace.
- Rejected at that time: browser/Electron front end and extra runtime
  dependencies, reading the printable word list from the sheet, and any change to
  the CV pipeline. The browser front end was later adopted in the Three.js entry
  below; the CV pipeline remains unchanged.
- Verification:
  - `python -m unittest discover -s tests -v`: 116 tests pass, including eight
    new UI command/validation tests.
  - DPI-aware UI captures reviewed at 1380×860 and 1280×720 (scroll fallback).
  - End-to-end control-center launch on `tests/fixtures/inputs` with
    `--no-display` exited normally and returned the engine to READY.
- Pending independent team verification and a physical phone/camera session.
- Member: Project team

## 2026-12-14 — Three.js control center (replaces the Tkinter front end)

- Tool: OpenCode AI assistant.
- Request/purpose: replace the desktop Tkinter interface with a browser control
  center built on Three.js, retaining the solver and its OpenCV window.
- Files affected: `ar_wordsearch/webui.py`, `ar_wordsearch/web/index.html`,
  `ar_wordsearch/web/style.css`, `ar_wordsearch/web/app.js`,
  `ar_wordsearch/web/stage.js`, `ar_wordsearch/web/favicon.svg`,
  `ar_wordsearch/web/vendor/three.module.js`, `ar_wordsearch/webui.py`,
  `ar_wordsearch/controller.py`, `ar_wordsearch/ui.py`,
  `ar_wordsearch/ui_tk.py`, `ar_wordsearch/__main__.py`, `tests/test_webui.py`,
  `docs/UI_GUIDE.md`, `DESIGN.md`, `README.md`, `pyproject.toml`.
- Accepted: loopback HTTP/SSE bridge with no Python web framework; vendored
  Three.js r160 for an offline 3D board stage; standard-library HTTP server;
  live process status and logs; same word validation and command builder as the
  solver CLI; browser-only interface with a legacy `tk_main` fallback.
- Rejected: Electron, a Node build pipeline, external CDNs at runtime, uploading
  the sheet to a server, and any recognition/search logic in JavaScript.
- Verification:
  - `python -m unittest discover -s tests -v`: 136 tests pass in the final
    suite, including the web-bridge/static-route tests, orientation/camera
    rotation, overlay-alignment and restart/shutdown tests.
  - Playwright captures at 1440×900, 1280×800 and 1000×700; workspace, word
    library, source, console, Arabic, invalid-list, free-path and running states
    reviewed; no page errors in the browser console.
  - End-to-end UI run on `tests/fixtures/inputs` launched the child solver,
    streamed its command/start/exit lines over SSE, and returned to READY.
  - No physical phone or camera test was claimed from these synthetic checks.
- Member: Project team

## 2026-12-14 — Camera rotation control and stronger board orientation

- Tool: OpenCode AI assistant.
- Request/purpose: fix an upside-down/rotated phone stream and make board reading
  reliable for vertical, horizontal, inverted and arbitrary rotations.
- Files affected: `ar_wordsearch/config.py`, `ar_wordsearch/source.py`,
  `ar_wordsearch/controller.py`, `ar_wordsearch/__main__.py`,
  `ar_wordsearch/webui.py`, `ar_wordsearch/web/index.html`,
  `ar_wordsearch/web/style.css`, `ar_wordsearch/web/app.js`,
  `ar_wordsearch/reader/orientation.py`, `ar_wordsearch/render/pose.py`,
  `ar_wordsearch/tracking/session.py`, `tests/test_orientation_rotation.py`,
  `tests/test_stills.py`, `tests/test_source.py`, `docs/UI_GUIDE.md`,
  `DESIGN.md`, `README.md`.
- Accepted: clockwise `--rotate 0|90|180|270` applied to every frame before
  mirroring; the UI exposes the same setting under Source & phone and sends it
  to the probe preview; orientation ranking now breaks exact-word ties with
  conservative tolerant support and mean read confidence; the final declared
  results still use the conservative search path. Rotated grids now carry
  corner identities in the rotated corner order and the tracking pose refit no
  longer re-anchors the quad to the image top-left; this fixes the overlay lines
  rotating away from the correct cells after orientation resolution during
  TRACK.
- Rejected: automatic rotation guessing from the frame alone (ambiguous without
  a reference), and changing the solver to trust unvalidated tolerant matches.
- Verification:
  - `python -m unittest discover -s tests -v`: 134 tests pass, including
    rotated frame/source/probe tests, all four quarter-turns, arbitrary 33°
    still rotation, rectangular-board orientation, tolerant-support tie-break,
    and a live rotated-board TRACK test that verifies the display pose stays
    aligned with the orientation grid instead of re-anchoring the overlay.
  - Verified locally against the MJPEG test stream with 90°/270° rotation and
    mirroring, and checked the UI command preview includes `--rotate 180`.
- Member: Project team

## 2026-12-14 — Reliable stop/shutdown, live settings updates, overlay alignment

- Tool: OpenCode AI assistant.
- Request/purpose: fix Stop/Quit not finishing, make mode/language/settings
  changes apply while the solver is live, and fix wrong AR overlay matching on
  rotated boards.
- Files affected: `ar_wordsearch/webui.py`, `ar_wordsearch/web/app.js`,
  `ar_wordsearch/web/index.html`, `ar_wordsearch/web/style.css`,
  `ar_wordsearch/reader/orientation.py`, `ar_wordsearch/render/pose.py`,
  `tests/test_orientation_rotation.py`, `tests/test_webui.py`,
  `docs/UI_GUIDE.md`, `README.md`.
- Root causes fixed:
  - Stop solver called `/api/stop` as GET (no payload), so the endpoint returned
    404; it now sends POST. Stop also applies `STOPPING` before awaiting so a
    fast `STOPPED` SSE event can no longer be overwritten by the late response.
  - On rotated boards, `rotate_grid` kept unrotated corner identities and
    `quad_to_G` re-anchored the tracked quad to the image top-left, rotating the
    overlay layer after `TRACK`; corners now roll with the rotation and the pose
    refit preserves board-corner order.
  - Added `/api/restart` with generation-guarded solver replacement; changing
    mode/language/rotation/mirror/source/options/valid words while RUNNING
    restarts the child with a debounce; invalid settings leave the old run alive.
  - Added `/api/shutdown` + **Quit server** header button; SSE streams leave
    cleanly with a terminating chunk; Windows port reuse is disabled so a stale
    server cannot shadow a new one; shutdown stops the child solver before exit.
- Verification:
  - `python -m unittest discover -s tests -v`: 136 tests pass, including new
    restart/stop tests and rotated live-tracking overlay alignment tests.
  - Playwright live test on a long video source: mode change Straight → Free
    restarted the solver (PID changed, log command included `--mode free`), Stop
    reached STOPPED, Quit server showed the stopped screen, closed the port and
    terminated the running child solver.
- Member: Project team

## 2026-12-20 — Phase 0: verification-report fixes (F01–F18)

- Tool: OpenCode AI assistant
- Request/purpose: implement Phase 0 of the fix plan for the independent
  verification report: reapply the 18 baseline fixes, restore maintained tests
  and offline dev tools, and add regression coverage.
- Files affected: `ar_wordsearch/words.py`, `ar_wordsearch/source.py`,
  `ar_wordsearch/phone_setup.py`, `ar_wordsearch/tracking/visibility.py`,
  `ar_wordsearch/tracking/session.py`, `ar_wordsearch/tracking/flow.py`,
  `ar_wordsearch/render/layer.py`, `makeup/homography.py`, `makeup/warp.py`,
  `makeup/morphology.py`, `makeup/ncc.py`, `makeup/answers.md`, `README.md`,
  restored `tests/` (including new `tests/test_verification_regressions.py`),
  `tools/`, and `requirements-dev.txt`.
- Accepted: typed UTF-8 word-list errors; uint16→uint8 image scaling with
  unsupported-depth rejection; terminal capture errors surfacing when no unread
  frame remains; timeout-preserving FFmpeg open paths; GIF/WebP image
  classification; direct-reference raw-dark occlusion check; previous-quad
  stability gating with READ→LOCK reset and configured stabilize frames;
  configured visibility gating before READ; frame-space warp of the visibility
  mask in feature seeding; supersampled stroke geometry scaling; RANSAC shape/
  parameter validation and all-triple degeneracy checks; connectivity 4/8
  validation; per-neighbour border contributions and dtype-preserving warp
  output; corrected SSD=120 example and documented constant-template NCC
  exception; restored test/tool/development documentation.
- Rejected: importing Pillow into runtime modules, changing recognition/search
  thresholds, or claiming the later unresolved findings (O01–O09, Phase 1+)
  were fixed in this phase.
- Verification:
  - `python -m unittest discover -s tests -v`: 128 tests pass, including 30 new
    verification-regression tests covering F01–F17 and CLI exit behavior.
  - Examples remain read exactly by the restored still/search tests.
- Pending independent team verification; unresolved verification-report items
  O01–O09 and limits L01–L06 remain for later phases.
- Member: Project team

## 2026-12-20 — Phase 1: sheet identity, content-aware hold, occlusion correctness

- Tool: OpenCode AI assistant
- Request/purpose: implement Phase 1 of the verification fix plan: O01
  same-pose sheet replacement detection, O02 content-aware motion hold, and the
  T4/T5 occlusion correctness gaps found in the previous audit.
- Files affected: `ar_wordsearch/tracking/identity.py`,
  `ar_wordsearch/tracking/visibility.py`, `ar_wordsearch/tracking/vote.py`,
  `ar_wordsearch/tracking/flow.py`, `ar_wordsearch/tracking/session.py`,
  `ar_wordsearch/hold.py`, `ar_wordsearch/app.py`,
  `ar_wordsearch/render/project.py`, `ar_wordsearch/render/composite.py`,
  `ar_wordsearch/render/hud.py`, `ar_wordsearch/config.py`,
  `ar_wordsearch/types.py`, `README.md`, and new
  `tests/test_phase1_regressions.py`.
- Accepted:
  - Identity: per-cell foreground ink-mask comparison with ±1 px shift
    tolerance (XOR/union fraction) replacing white-paper-diluted 12×12 means;
    first suspicion sets `overlay_suppressed` and hides projected strokes/HUD
    chips, two confirmations purge session, increment epoch, mark
    `sheet_replaced`, clear results/layer, and permit reacquisition.
  - Visibility: glyph-confined residual components are no longer kept as
    occluders; dark/blob and thin-pen components are retained; bright/uniform
    lost-ink regions spanning multiple cells are masked; `occlusion_diff_bright`
    is used; raw-dark support requires normalized/ink disagreement so smooth
    shadows are not misclassified; stateful `VisibilityState` clears hidden
    cells only after configured clean frames.
  - Hold: high-pass printed-content verification, max held-frame lifetime,
    epoch tracking, and immediate clear on suspicion/replacement flags.
  - Occlusion voting/lifecycle: `vote.commit` accepts per-observation hidden
    masks; READ captures a clean reference from the first fully clear
    observation and rotates it to the final orientation at commit without
    overwriting it with an occluded frame; never commits above
    `max_unknown_fraction`; persistent unclear sheets restart stabilization;
    replenishment excludes hidden features; projection fills hidden cells and
    dilates the mask in frame space without mutating the layer cache.
- Rejected: using the raw-dark threshold alone (it misclassified smooth
  shadows), mutating the cached layer, or importing any learned/ML component.
- Verification:
  - `python -m unittest discover -s tests -v`: 141 tests pass, including 13 new
    Phase 1 regression tests covering O01/O02, 10/20/25% occluders, bright
    hand/pen, lighting/shadow/blur negatives, live 25% hand tracking and
    recovery, hidden-cell voting, unknown-cell commit rejection, clean
    reference preservation, projection masking and visibility-aware replenish.
- Pending independent team verification and physical camera checks; unresolved
  remaining items from the verification report are O03–O09 and limits L01–L06.
- Member: Project team

## 2026-12-20 — Phase 2: grid validity, count boundaries, Arabic quality, atlas inventory

- Tool: OpenCode AI assistant
- Request/purpose: implement Phase 2 of the verification fix plan covering
  O03 (dot lattice accepted as grid), O04 (17×17 count aliasing), O05 (Arabic
  recognition/dot extraction) and O06 (221 vs 224 Arabic atlas variants).
- Files affected: `ar_wordsearch/reader/plausibility.py` (new),
  `ar_wordsearch/grid/geometry.py`, `ar_wordsearch/grid/profiles.py`,
  `ar_wordsearch/grid/detect.py`, `ar_wordsearch/reader/arabic.py`,
  `ar_wordsearch/tracking/session.py`, `ar_wordsearch/config.py`,
  `tools/generate_arabic_bank.py`, `assets/ar/arabic_atlas.npz`, `README.md`,
  and new `tests/test_phase2_regressions.py`.
- Accepted:
  - O03: board-level letter-plausibility gate using reader glyph geometry
    (height ratio, ink ratio), valid-read fraction and mean confidence, without
    consulting the query list; applied to stills (returns SEARCH with a
    message) and live commits/TRACK entry. Genuine boards including blur,
    low-contrast, all-O/repetitive and all-absent-word cases remain accepted.
  - O04: wider diagnostic count probe (4–32) rejects a dominant unsupported
    count before selecting 8–16 candidates; 7×7 and 17×17 return NoGrid while
    8×8–16×16 and rectangular cases still pass.
  - O05: inner-frame edge-line fitting in `_refine_proposal` removes corner
    skew/frame residue that distorted border cells; Arabic `split_parts`
    keeps glyph strokes touching inset borders, rejects only true frame strips,
    uses scale-adaptive dot area/aspect thresholds; `identify` uses configured
    body weight and dot-signature penalty; uncertain dot signatures remain
    invalid. Clean independent Arial sheet now reads 100/100 cells and solves
    5/5 injected words; multi-font/scale/blur held-out corpus overall ≥95%.
  - O06: Arabic atlas generator centers glyph ink on a roomy canvas and records
    per-letter counts; regenerated `assets/ar/arabic_atlas.npz` with 8 variants
    for all 28 letters (224 total). Re-extraction of stored templates recovers
    224/224 at key sizes.
- Rejected: consulting the requested word list in the plausibility gate, tuning
  thresholds to a single sheet only, or relaxing dot-signature uncertainty to
  force a guess.
- Verification:
  - `python -m unittest discover -s tests`: 150 tests pass, including 9 new
    Phase 2 regression tests (dot-lattice still/live rejection, genuine-board
    variants, unsupported/supported grid counts, 224-variant inventory,
    template re-extraction, independent Arabic corpus/word solving, uncertain
    dot invalidation).
- Pending independent team verification and physical camera checks; unresolved
  remaining items from the verification report are O07–O09 and limits L01–L06.
- Member: Project team

## 2026-12-20 — Phase 3: configuration contract, B2 orientation, rotated evidence, fb flow

- Tool: OpenCode AI assistant
- Request/purpose: implement Phase 3 of the verification fix plan covering O07
  (unused configuration fields/behavior gaps), O08 (B2 orientation scored by
  straight search), O09 (live evidence not rotated with resolved orientation)
  and L05 (reverse forward-backward LK retention).
- Files affected: `ar_wordsearch/config.py`, `ar_wordsearch/grid/detect.py`,
  `ar_wordsearch/search/straight.py`, `ar_wordsearch/search/free.py`,
  `ar_wordsearch/search/tolerant.py`, `ar_wordsearch/reader/orientation.py`,
  `ar_wordsearch/tracking/session.py`, `ar_wordsearch/extras/fb.py`,
  `README.md`, and new `tests/test_phase3_regressions.py`.
- Accepted:
  - O07: wired `GridConfig.subpixel_enabled` to skip/run `refine_corners`;
    enforced `SearchConfig.min_word_length`/`max_word_length` in exact,
    free-path and tolerant APIs (including free-path existence) and
    `require_live_evidence` in tolerant evidence gating; removed dead
    TrackingConfig/RenderConfig fields after auditing every dataclass field.
  - O08: added trie-based `free_word_presence` (existence-only, prunes
    impossible words and stops when all found) and `mode` support in
    `evaluate_orientations`; Session passes `config.mode` for still and live
    commits, while final results still use `solve_free`.
  - O09: added `rotate_reads` matching `rotate_image`/`rotate_grid` for
    rectangular boards; Session remaps the recent live observations before
    `_solve` tolerant retry; tests verify rectangular k=1/2/3 mapping and a
    rotated DOUBTFUL recovery.
  - L05: reverse LK now uses a wider default reverse window (>=25 px),
    sanitises non-finite forward points and returns early when no valid
    forward tracks exist; a previously failing translated-texture case now
    retains all four points, and a 150-frame rotation/translation/noise
    sequence tracks 150/150 frames within corner-error tolerance.
- Rejected: wiring `free_mode` by enumerating all free paths four times for
  orientation scoring (uses existence predicate instead), or silently keeping
  unused public config fields.
- Verification:
  - `python -m unittest discover -s tests`: 161 tests pass, including 11 new
    Phase 3 tests (subpixel toggle, search limits, live-evidence toggle, dead
    field removal, free presence/pruning, free orientation scoring, rectangular
    read rotation, rotated tolerant recovery, Session evidence rotation,
    reverse-flow retention and 150-frame tracking).
- Pending independent team verification and physical camera checks; unresolved
  remaining limits from the verification report are L01–L04/L06 and physical
  surfaces.
- Member: Project team

## 2026-12-20 — Phase 4 & 5: limit handling, manual checklist, verification wrap-up

- Tool: OpenCode AI assistant
- Request/purpose: implement the remaining limit/decision items (L01–L06) and
  final verification/documentation deliverables.
- Files affected: `ar_wordsearch/config.py`, `ar_wordsearch/types.py`,
  `ar_wordsearch/search/free.py`, `ar_wordsearch/render/hud.py`, `README.md`,
  new `docs/MANUAL_VERIFICATION.md`, new `docs/VERIFICATION_STATUS.md`, and new
  `tests/test_phase4_phase5.py`.
- Accepted:
  - L04: added `SearchConfig.free_time_budget_ms` (bounded default 1000 ms,
    configurable; set 0 for unbounded exhaustive, no path cap) plus optional
    `time_budget_ms` and `cancel_check` on `solve_free`; cooperative abort
    returns explicit `Status.INCOMPLETE` for all queries with empty paths and
    reason, never `ABSENT` or partial paths. HUD marks incomplete chips with
    `…`. 4×4 all-A `AAAAA` still returns 6,712 exact paths; a pathological
    8×8 16-letter case terminates within the default budget as `INCOMPLETE`.
  - L02: verified live first-acquisition hand blocks `TRACK` until removed and
    clean reacquisition yields 8/8 words; documented single-still opaque-patch
    limitation.
  - L03: documented the 2% frame-area domain gate; regression confirms a
    ~120 px distant grid is safely rejected as `NoGrid`.
  - L01: documented blur/glare/smudge/font stress limits and honest
    doubtful/invalid behavior.
  - L05: kept the wider reverse-LK fix and added a 150-frame
    translation/rotation/noise regression.
  - L06: added `docs/MANUAL_VERIFICATION.md` covering physical camera/phone,
    printed-sheet limits, 10/20/25% occlusion, sheet swap/hold/reset, Arabic
    sheet, browser WebGL UI click flow, controls/evidence and sign-off.
  - Phase 5: added `docs/VERIFICATION_STATUS.md` mapping F01–F18, O01–O09 and
    L01–L06 to implementations/tests/remaining limits; updated README feature,
    limitation and test documentation (including 224-variant Arabic atlas and
    exhaustive-by-default B2 behavior).
- Rejected: adding any path cap to free-path search, claiming physical/browser
  verification from synthetic/headless tests, or silently returning ABSENT on
  a timeout.
- Verification:
  - `python -m unittest discover -s tests`: 167 tests pass, including 6 new
    Phase 4/5 tests (exhaustive free search, timeout INCOMPLETE, cancel/override,
    distant-grid rejection, initial-occlusion wait/recovery, documentation
    deliverables).
  - Headless 30-frame 1280×720 synthetic video benchmark smoke run exited 0
    and wrote `benchmark.json` plus `run.json` evidence; it is a pipeline
    smoke check, not a physical camera measurement.
- Pending before submission: execute `docs/MANUAL_VERIFICATION.md` on the
  presentation machine with a real printed sheet, camera/phone and browser;
  record measurements/screenshots there.
- Member: Project team

## 2026-12-20 — Recheck follow-up: bounded free orientation and reverse-LK retry

- Tool: OpenCode AI assistant
- Request/purpose: address the new blocker and remaining robustness finding in
  `CV_Project_Optimization_Recheck.pdf` for branch `optimzied@892c8fc`.
- Files affected: `ar_wordsearch/search/free.py`,
  `ar_wordsearch/reader/orientation.py`, `ar_wordsearch/extras/fb.py`,
  `tests/test_phase3_regressions.py`, `README.md`,
  `docs/VERIFICATION_STATUS.md`.
- Accepted:
  - Blocked exponential orientation existence search with necessary-condition
    adjacency-edge and same-letter component-size pruning; added cooperative
    `time_budget_ms` / `cancel_check` to `free_word_presence` with explicit
    `FreeSearchIncomplete` on budget/cancel (never silently empty).
  - `evaluate_orientations(mode="free")` now shares one overall free-mode
    deadline across all four orientations; timed-out candidates are marked
    `OrientationCandidate.incomplete`, ranked behind complete candidates, and
    produce ambiguous orientation with explicit `Status.INCOMPLETE` results.
  - Reverse LK in `extras/fb.py` retries points not accepted in the first
    reverse window with a second wider window; independent random-texture case
    now retains 4/4 points while wrong correspondences remain rejected.
- Rejected: returning an empty found-word set on timeout, or letting later
  orientations bypass the shared free-mode budget.
- Verification:
  - `python -m unittest discover -s tests`: 171 tests pass, including new
    disconnected-letter pruning/bounded-orientation, explicit presence-timeout,
    and independent random-texture reverse-LK regressions.
  - Recheck reproducer (8×8 X board, 4×4 A block, distant B, five repeated
    14-As+B queries): `free_word_presence` returns empty in ~0.001 s,
    `evaluate_orientations` finishes in ~0.01 s, and the actual headless
    `--mode free` CLI exits 0 in ~1.9 s.
- Member: Project team

## 2026-12-20 — Recognition stress improvements (L01 follow-up)

- Tool: OpenCode AI assistant
- Request/purpose: improve the remaining recognition stress results (blur and
  unfamiliar Comic Sans font) without weakening false-positive safeguards.
- Files affected: `ar_wordsearch/reader/glyph.py`,
  `ar_wordsearch/reader/match.py`, `ar_wordsearch/reader/board.py`,
  `ar_wordsearch/config.py`, `tests/test_phase4_phase5.py`, `README.md`,
  `docs/VERIFICATION_STATUS.md`.
- Accepted:
  - English glyph extraction keeps components that reach the inner cell inset
    boundary (e.g. descending Q tail); only true near-full-cell frame strips
    are rejected. Comic Sans stress improves from 98/100 to 100/100 cells
    while retaining 8/8 words.
  - Added low-confidence blurred-template fallback (`ReaderConfig.blur_fallback`,
    sigma 1.2) enabled only when the rectified board focus score is below
    `blur_fallback_focus` (150), so crisp unusual fonts are unaffected.
    Synthetic sigma-4 blur improves from 83 to 85 cells with 8/8 words
    (6 DOUBTFUL); clean/Blur3/Comic results do not regress.
- Rejected: expanding the English template bank with more fonts (slowed
  matching and slightly reduced blur accuracy), or changing thresholds for
  glare/smudge where information is destroyed.
- Verification:
  - `python -m unittest discover -s tests`: 172 tests pass, including the new
    descender/inset-boundary glyph regression.
  - Synthetic stress sweep: clean 100/100 (8/8), blur3 94/100 (8/8), blur4
    85/100 (8/8), Comic Sans 100/100 (8/8); glare 85/100 and smudge 97/100
    remain documented information-loss limits.
- Member: Project team

## 2026-12-20 — Fix live phone-stream crash in frame line refinement

- Tool: OpenCode AI assistant
- Request/purpose: diagnose and fix the solver exit code 1 traceback reported
  while running the control center against a rotated Android phone stream
  (`--source http://192.168.1.80:8080/video --rotate 90`).
- Root cause: `grid/geometry.py::refine_frame_lines` replaced the full-length
  boolean `keep` mask with a shorter `new_keep` mask (length of currently
  active samples) after outlier rejection. The next robust-fit iteration then
  indexed `pts[keep]` with mismatched sizes (`IndexError`, 14 vs 12 / 17 vs 10
  elements) whenever a frame side had outlier edge profiles.
- Files affected: `ar_wordsearch/grid/geometry.py`, `ar_wordsearch/grid/detect.py`,
  `tests/test_phase4_phase5.py`, `AI_LOG.md`.
- Accepted: expand `new_keep` to full sample length (`new_keep[keep] = ...`)
  before replacing `keep`; guard the optional line-refinement call in
  `detect_grid` so any geometry/cv2 failure safely falls back to the prior
  refined quad instead of terminating the solver. Added regression with an
  occluder crossing the frame side.
- Verification:
  - `python -m unittest discover -s tests`: 173 tests pass.
  - Existing example still tests, live-session tests and new outlier-profile
    refinement regression pass.
- Member: Project team

## 2026-12-20 — Fix live processing latency and tracking continuity

- Tool: OpenCode AI assistant
- Request/purpose: analyze the 2-minute phone recording and fix the live
  processing issues (6.12 fps, 1312 ms final-READ spike, 37–40 source-frame
  gap, immediate TRACK→LOST, one-frame overlay flashes) while preserving all
  recognition/orientation semantics.
- Root cause: the final READ frame synchronously ran four-way orientation
  evaluation (three extra full-board reads), re-thresholded/re-extracted glyphs
  for plausibility, and composited overlay layers over the full board. The next
  processed frame was ~1.4 s newer; LK then failed on the stale baseline and
  `max_gap_ms=1500` did not trigger. The temporary recorder also wrote
  pre-rotation dimensions, making the AVI unreadable.
- Files affected: `ar_wordsearch/tracking/session.py`,
  `ar_wordsearch/config.py`, `ar_wordsearch/app.py`,
  `ar_wordsearch/reader/templates.py`, `ar_wordsearch/reader/glyph.py`,
  `ar_wordsearch/reader/match.py`, `ar_wordsearch/reader/plausibility.py`,
  `ar_wordsearch/tracking/quality.py`, `ar_wordsearch/render/layer.py`,
  `ar_wordsearch/render/hud.py`, `tests/test_phase4_phase5.py`, `README.md`,
  `docs/VERIFICATION_STATUS.md`.
- Accepted:
  - Grouped vectorized `Bank.score`/`Bank.recognize`, one-pass shape-penalty
    reranking, bbox/statistics-based glyph extraction and normalization,
    batched focus score, metadata-based plausibility reuse, and ROI layer
    compositing. Desktop fixture: observe 111→50 ms, orientation 381→162 ms,
    layer 95→16 ms, plausibility ~50→~0 ms, sync final READ 694→304 ms.
  - `AppConfig.async_finalize` (enabled by `app.run` for live sources): final
    orientation/solve/layer work runs on a daemon worker while the main loop
    keeps tracking fresh frames; results/layer attach to the current tracked
    pose, pending work is discarded on reset/purge/epoch change, and worker
    errors surface on the main thread. HUD shows `solving letters`.
  - Recorder fixed in the temporary validation harness to use actual rotated
    frame dimensions, verify the resulting AVI is readable and report
    stage/frame-gap statistics; no unplayable AVI is accepted as evidence.
- Rejected: orientation fast-path heuristics that skip rotated candidates, or
  weakening tracking gates; all four orientations still compete by word count.
- Verification:
  - `python -m unittest discover -s tests`: 176 tests pass, including new
    focus-score equivalence, plausibility metadata equivalence and slow-worker
    async tracking regressions.
  - Synthetic MJPEG live stream (720×1280 after 90° rotation, 27 fps jitter +
    JPEG): 15 s run processed 149 frames at 9.91 fps, video readable (149
    frames), max source-frame gap 4, process_ms median 56.8 / p95 84.3 /
    max 171.6, 143/149 frames TRACK with zero post-lock losses, 9/9 EXACT,
    zero errors.
  - Physical phone endpoint was unreachable after the original recording, so
    a fresh physical 2-minute recording remains in
    `docs/MANUAL_VERIFICATION.md`.
- Member: Project team

## 2026-12-20 — Fix live re-reading after camera move (cyclic corner re-anchor)

- Tool: OpenCode AI assistant
- Request/purpose: user reported that after live reading/highlighting, moving
  the camera position stopped further reading.
- Root cause: `grid/geometry.order_quad` anchors the initial corner at the
  topmost pixel; a small camera roll can flip the winning top corner and shift
  the ordered quad cyclically by one, so the k=0 rectified board is 90° off
  after the next grid detection. Live `_step_read` voted/gated on k=0 before
  orientation resolution, so sideways reads failed the unknown/plausibility
  gates forever (`sheet unclear` / `waiting for clearer letters`).
- Files affected: `ar_wordsearch/tracking/session.py`,
  `tests/test_phase4_phase5.py`, `README.md`,
  `docs/VERIFICATION_STATUS.md`, `docs/MANUAL_VERIFICATION.md`.
- Accepted: resolve orientation once per live acquisition on the first READ
  frame (`_resolve_live_orientation`) using the existing four-way
  `evaluate_orientations`/`choose_orientation` word-count ranking; when k!=0,
  rotate the current tracked grid/pose/tracks/reference/visibility and hidden
  cell mask into the resolved orientation and vote in upright coordinates.
  Manual `_step_read` unit paths and still processing remain unchanged, and
  no orientation heuristic shortcut was added.
- Rejected: restricting grid detection to upright camera roll, disabling
  tracking/re-reading after motion, or skipping rotated orientation candidates.
- Verification:
  - `python -m unittest discover -s tests`: 177 tests pass, including the new
    0.4° camera-roll cyclic corner-reanchor live regression.
  - Synthetic live sheet tilts −15°…+15° (including ±0.3° anchor flip) and
    live 90°/180°/270° views all reached TRACK with 9/9 EXACT words.
  - Synthetic MJPEG live run (15 s, 27 fps jitter + JPEG): 148 frames at
    9.82 fps, readable 148-frame video, source-frame gap median 3 / max 7
    (one-time first READ orientation resolution), process ms median 61.0 /
    p95 89.0 / max 258.6, states TRACK 142/148, 9/9 EXACT, zero errors.
    Evidence: `evidence/synth_orient_fix_20261220_204303.avi` / `.json`.
- Member: Project team

## 2026-12-21 — Final reverification gap fixes

- Tool: OpenCode AI assistant
- Request/purpose: address the remaining gaps in
  `CV_Project_Reverification_Report.pdf` on `master@8ec7a3c` and retest the
  full suite.
- Files affected: `ar_wordsearch/extras/fb.py`,
  `ar_wordsearch/reader/board.py`, `ar_wordsearch/reader/glyph.py`,
  `ar_wordsearch/reader/arabic.py`, `ar_wordsearch/config.py`,
  `tests/test_phase3_regressions.py`, `tests/test_phase2_regressions.py`,
  `README.md`, `docs/VERIFICATION_STATUS.md`.
- Accepted:
  - Reverse flow uses multi-window/multi-pyramid retries for rejected points
    plus a strict 17x17 patch NCC/phase-residual fallback; reproduces 4/4 on
    random textures that previously retained 2-3/4, while wrong
    correspondences remain rejected.
  - Defocused English boards apply conservative unsharp masking
    (`blur_sharpen_sigma=1.5`, `blur_sharpen_amount=2.5`) before thresholding
    with tuned blurred-template fallback (`blur_fallback_sigma=0.8`); synthetic
    sigma-4 stress improves from 85 to 90/100 cells with 8/8 words (5
    DOUBTFUL), without changing clean/Comic/blur-3 behavior.
  - Arabic `split_parts` filters dots relative to body area (scale-invariant
    for small glyphs padded in larger cells) and `_normalize_binary` accepts
    1 px-wide alif strokes; 32 px glyph in 96 px cell 221→224/224, 16 px
    downsampled stress 210→212/224, clean sheets unchanged.
- Rejected: fabricating letters behind glare/smudge/opaque patches, silently
  changing distant-grid domain behavior, or overfitting Arabic to one resize
  recipe with duplicated templates.
- Verification:
  - `python -m unittest discover -s tests`: **181 tests pass**.
  - L05 hard texture probes: 0 failures over 854 forward-good random texture
    cases; added multi-scale and wrong-correspondence regressions.
  - Synthetic recognition sweep: clean 100/100, blur3 94/100, blur4 90/100
    (8/8 words, 5 DOUBTFUL), Comic Sans 100/100; glare/smudge remain
    documented information-loss limits.
- Member: Project team

## 2026-12-22 — Live T4 cache bug and throughput follow-up

- Tool: OpenCode AI assistant
- Request/purpose: user supplied a bug report screenshot about the T4 search
  cache being disabled in live mode, and asked to fix the slow live FPS before
  recording the demo video.
- Files affected: `ar_wordsearch/tracking/session.py`,
  `ar_wordsearch/tracking/visibility.py`, `tests/test_phase4_phase5.py`,
  `README.md`, `docs/VERIFICATION_STATUS.md`.
- Findings from screenshot: the existing `_solve` cache was only consulted
  when `evidence is None`; live READ always passes voting `evidence`, so the
  same letter board reran search on every call (three repeats produced three
  searches and zero cache hits). Live pipeline also recomputed fixed-reference
  visibility features every tracked frame and repeated four-way orientation
  evaluation during async finalization after live READ had already resolved it.
- Accepted:
  - `_solve` now always checks the cache keyed by board shape, recognized
    letters, query texts and mode; same letters return the cached tuple even
    with live evidence, changed letters run a new search and update the cache.
    Sessions expose `search_runs`/`search_cache_hits` for diagnostics.
  - `visibility.prepare_reference` builds a per-epoch `ReferenceModel`
    (normalized reference, ink mask, ink cell fractions, float reference)
    reused by `visibility.compare`; current-frame normalization/thresholding
    and occlusion logic are unchanged. Cell-fraction counting uses reshape
    fast path when dimensions divide evenly and matches the loop reference.
  - `_compute_finalization` reuses live-resolved orientation (`resolved_orientation=True`)
    and skips the duplicate four-way orientation search in the worker.
- Rejected: treating changed letters as cache hits, bypassing evidence gates in
  live voting, changing visibility/occlusion thresholds, or skipping the
  one-time live orientation resolution.
- Verification:
  - New regression `test_live_solves_for_same_letters_use_cache_even_with_evidence`:
    three calls with identical letters and evidence → one `solve_exact` call,
    two cache hits; changing one letter → second call/new cache entry.
  - New regression `test_visibility_reference_model_matches_full_recompute`:
    cached reference model output matches full recompute masks/hidden/fraction.
  - Saved live Arabic frame benchmark (60 steps, 3 runs):
    steady TRACK median 41.9–44.8 ms → 15.4–15.9 ms; visibility 39.6–44.2 ms →
    10.6–12.0 ms; results attach at frame 9 vs 18–23; lock-to-attach ~1.18–1.21 s
    vs ~1.89–1.97 s. Physical phone endpoint was offline, so this is headless
    compute evidence on the saved live frame, not a fresh camera measurement.
  - `python -m unittest discover -s tests`: **184 tests pass**.
- Member: Project team

## 2026-12-22 — Requirements review: LOCK freeze, printed cell lines, bench scripts

- Tool: Claude Code (Claude Opus 5.6)
- Request/purpose: review the project against the course brief, then fix the
  three gaps chosen from that review.
- Files affected: `ar_wordsearch/tracking/session.py`,
  `ar_wordsearch/tracking/identity.py`, `ar_wordsearch/grid/rules.py` (new),
  `ar_wordsearch/grid/profiles.py`, `ar_wordsearch/grid/detect.py`,
  `ar_wordsearch/reader/board.py`, `ar_wordsearch/reader/arabic.py`,
  `ar_wordsearch/reader/plausibility.py`, `ar_wordsearch/config.py`, `bench/`
  (restored), `tests/test_ruled_grids.py`, `tests/test_lock_recovery.py`,
  `README.md`.
- Findings: the lock reference was captured once, so a shadow present at that
  moment and gone later left the session in `LOCK` forever; sheets with printed
  cell lines were always rejected because the projection profile expects empty
  valleys between letters; the experiment scripts had been deleted in `9328b04`.
- Accepted:
  - Recapture the reference after 12 steady, sharp frames that disagree with it.
    Motion and defocus do not count, and one acceptable frame clears the count.
  - Detect cell lines as an evenly spaced comb per axis, take the count from it,
    and remove the lines before reading letters and comparing sheet identity.
  - Restore `bench/` unchanged from `9328b04^`.
- Rejected: raising the visibility threshold to hide the freeze; returning to
  `SEARCH` on a timeout, because detection itself can fail under a hard shadow;
  an extra "cell contains a word or number" test for ruled tables, because it
  did not separate them reliably.
- Verification: see the test modules above; synthetic sheets only. No printed
  sheet or camera was used, so live behaviour still needs a manual check.
- Member: Project team

## 2026-12-22 — Control center redesign: "Answer sheet" theme

- Tool: Claude Code (Claude Opus 5.6)
- Request/purpose: "improve the ui change the theme" for the browser control
  center. No colours or style were named, so the direction is the assistant's.
- Files affected: `ar_wordsearch/web/index.html`, `ar_wordsearch/web/style.css`,
  `ar_wordsearch/web/app.js`, `ar_wordsearch/web/stage.js`,
  `ar_wordsearch/web/favicon.svg`, `tests/test_web_theme.py` (new), `DESIGN.md`,
  `docs/UI_GUIDE.md`, `docs/MANUAL_VERIFICATION.md`, `README.md`. The Python
  server, the solver and the OpenCV window were not changed.
- Findings in the old page: a long evidence path made the page scroll sideways;
  the engine state appeared four times but Start was only on one page; pressing
  Stop was reported as a red failure; Arabic words were edited left to right; the
  board used different word colours from the AR window and drew lines through the
  letters; navigation buttons had no name below 1180 px; much of the text was
  10–12 px; the phone diagram stayed visible above the live preview.
- Accepted:
  - A light theme with green form ink, black for user choices, and the ten word
    colours of `RenderConfig.palette_rgb` in the same order. All colours are CSS
    custom properties, which `stage.js` also reads.
  - One run bar on every page with the state, the reason for a failure, and
    Start or Stop. The page reads the log to tell a user stop from a failure.
  - Word errors that name the line and the fix, a 5–10 slot counter, right to
    left Arabic editing, and links that jump to the field that needs attention.
  - A board that redraws only on change, so it does not compete with the solver.
  - Lasting messages when the server is closed or the connection drops, and an
    in-page confirmation for Quit server.
- Rejected: a dark theme, because the demo is projected in a lit room; a web
  font or CDN, because the page must work offline; a change to the exit states in
  `webui.py`, because the log already holds the answer.
- Verification:
  - 20 page states captured in Microsoft Edge at 1440, 1024 and 390 px: no
    sideways scrolling and no console errors, except from requests blocked on
    purpose to test the offline states.
  - 82 scripted browser checks pass, covering word validation, language and mode
    switches, rotation and mirror, phone test, start/stop/live restart, logs,
    reconnect, quit, focus order, contrast (lowest 5.18:1) and reduced motion.
  - Colours sampled from the solver's own overlay on `example_1.png` equal the
    page colours for all eight words on that sheet.
  - `python -m unittest discover -s tests`: **198 tests pass**.
  - The solver ran on video and fixture images without its window. No webcam,
    phone or projector was used, so those still need a manual check.
- Member: Project team
