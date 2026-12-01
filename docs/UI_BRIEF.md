# UI_BRIEF.md: how pages in this app look and behave

*Nick, 2026-11-30 / 12-01: "follow best practices for UI design, Roboflow and Edge Impulse for inspiration".
Reuse this brief for every page bite. Layout and behavior here; colors, buttons and edges get their own
overhaul later (Nick).*

## 1. Always show what the machine is doing
- **One job bar in the header of every page** (as Edge Impulse's job panel): a running job's name,
  progress and time left; the count of queued jobs; a click opens the list with each job's place in the queue.
  It updates by itself (every 2 s, live.js); no page needs a reload to show it.
- **Every button that starts work answers at once:** "Queued as job 187 · 3rd in line, after Train (42 %)"
  or "Started: job 187". Never a silent redirect.
- **Work on the page shows where it happens:** a row, a video, a frame says "queued", "running 40 %",
  "done" or "failed: <why>" next to the thing itself.

## 2. Empty and blocked states say what is missing and give the one fix
- An empty area names the missing step and holds the button for it: "Suggestions need playback
  copies. [Make playback copies (29 videos)]". Never an empty table, never a hidden section.
- A disabled control says why on hover and next to it ("needs playback copies", "a job is running").

## 3. Layout
- Work views (review, labeling, a video) use a **left sidebar** for tools and the item's details, and
  the rest of the window for the picture or video, never covered (D119). The sidebar folds to a strip.
- Sidebar in **sections with short uppercase titles** and space between them; the main action
  (Accept, Run, Export) is one primary button pinned at the bottom.
- Lists (frames, videos, jobs) are tables with a **filter row on top** (class, status) and a sort;
  the count of what is shown ("12 of 2142 frames").
- Pages flow in the pipeline's order (Classes → Ingest → OWL screen → Review boxes → SAM labeling →
  Review labels → Export; OWL_FLOW_SPEC.md), as Roboflow's Upload → Annotate → Generate → Train steps.

## 4. Words
- Fewest words (Nick: "too verbose, less text"): labels of one or two words, numbers over sentences,
  no explanatory sentences on screen; a tooltip at most.
- Keys show as key caps next to their action (Enter, X, Tab), not in prose.
- Numbers with units and totals ("3 of 29 videos · about 40 min left").

## 5. Checklist for a page bite
1. What runs in the background here, and where does the page show it (job bar + on the item)?
2. What does each button say right after it is pressed?
3. What does every empty or blocked state say, and which one button fixes it?
4. Does anything cover the picture? Can the sidebar fold?
5. Could any sentence be shorter?
