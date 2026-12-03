# Brag Plan: Field Drainage Using LiDAR

## What is this app?
An intelligent LiDAR-based agricultural surface drainage planning platform that turns raw `.LAS`/`.LAZ` point clouds and `.TIF` elevation rasters into optimal gravity-fed drainage trench routes, 3D terrain meshes, and engineering feasibility reports.

## The angle
Precision engineering meets Indian agriculture: instead of guessing where waterlogs on flat farmland, drop a LiDAR scan and get sub-meter bare-earth filtering, trapped water pockets, and exact cut-depth trench alignments in seconds.

## Hook (first 2-3 seconds)
"Flat farmland. Trapped monsoon water." → A dark-mode satellite field map snaps into view with glowing `#00E5FF` waterlogging pockets pulsing on the terrain.

## Key moments (the middle)
- **KPI Strip Reveal:** 4 crisp metric cards (`5.2 Acres`, `8.3% Waterlogging Risk`, `69 m Recommended Channels`, `2.43% Average Slope`) with `EPSG:32644 (Metric)` badge.
- **Interactive GIS Map & Flow:** Directional `#00E5FF` runoff paths and `#2ECC71` optimal drainage routes leading to field outlets, plus `#F59E0B` culvert/driveway detection.
- **3D Terrain Mesh & Trench Profile:** Isometric `#00E5FF`/`#2ECC71` 3D wireframe with rainfall flood plane simulation alongside the proposed ditch bed grade (`Max Cut: 0.42m`).

## Outro / punchline
"Drop .LAS, .LAZ, or .TIF. Export GeoJSON, GeoTIFF, or PDF." → **Field Drainage Using LiDAR** logo + emerald `#2ECC71` glow.

## User flow worth showing
1. **Entry:** Drop `.LAS` / `.TIF` or click **5-Ac Farm DEM / LiDAR** in the sidebar.
2. **Action:** WhiteboxTools + Roelens (2018) hydrological engine computes bare-earth DTM, depressions, and D8 flow accumulation.
3. **Result:** Optimal gravity drainage routes, 3D terrain mesh, and invert elevation profile ready for field execution.

## Tone
- Preset: `polished`
- Creative direction: High-precision geospatial SaaS product film
- Interpretation: Confident, crisp, dark-mode telemetry pacing with clean 0.4s-0.5s entrances and generous 1.5s+ holds so every metric and GIS label is effortless to read.

## Format: landscape — 1920x1080
## Duration: 20s

## Visual identity (from the project)
- Background: `#0B0D10` (canvas), `#14181F` (cards/surfaces), `#1C222B` (elevated controls)
- Accent: `#2ECC71` (Emerald Green), `#00E5FF` (Electric Cyan), `#F59E0B` (Amber)
- Text: `#F0F4F8` (primary), `#8B949E` (secondary)
- Display font: `Inter`
- Body font: `Inter` / `JetBrains Mono` (for GIS numbers & coordinates)
- Strongest visual element: The dark-mode GIS workspace with satellite/DTM overlay, glowing cyan waterlogging pockets, emerald optimal routes, and isometric 3D terrain wireframe.

## Share copy (draft)
Built Field Drainage Using LiDAR — drop a .LAS or .TIF scan and get bare-earth DTM filtering, waterlogging risk pockets, 3D terrain meshes, and optimal gravity drainage routes in EPSG:32644.

## Audio direction
- Role: sparse professional accents over a clean, modern electronic bed
- Music: `happy-beats-business-moves-vol-1-by-ende-dot-app.mp3`
- Music treatment: Gentle fade-in (0.5s), steady -14dB bed, clean fade-out at 18.5s–20.0s
- Music cue guidance: Align major scene reveals within 0.15s of downbeats
- Audio-reactive treatment: subtle; emerald/cyan card glow breathes gently with music energy
- SFX posture: sparse, motion-matched UI clicks and soft impact hits
- Audio-coupled moments:
  - Scene 1 hook: soft sub/impact hit on waterlogging pocket pulse
  - Scene 2 KPI cards: subtle UI click/pop as each metric card settles
  - Scene 3 3D & profile: clean whoosh on 3D mesh rotation
  - Scene 4 outro: crisp chime on final logo lock
- Restraint rule: No loud harsh glitches or over-dense SFX; keep the engineering feel clean.

## Storyboard

### Scene 1 — The Problem & Hook — 4s (0.0s – 4.0s)
Dark `#0B0D10` canvas. Headline slams in: **"Flat Farmland. Trapped Water."** (held 1.8s). Below it, a stylized satellite/DTM field grid fades in with glowing `#00E5FF` waterlogging pockets pulsing.
Sequential/interaction: yes — headline enters, then 3 waterlogging pockets pulse sequentially.
Audio intent: Intrigue + precision.
Audio-coupled idea: Soft impact hit on pocket reveal.
Music: `happy-beats-business-moves-vol-1-by-ende-dot-app.mp3`
Transition mood: clean → Scene 2

### Scene 2 — The LiDAR Engine & KPI Strip — 5s (4.0s – 9.0s)
Top status pill: `Simulated LiDAR • EPSG:32644 (Metric)`. The 4 KPI cards from `app.py` animate in cleanly:
1. `Field Area`: **5.2 Acres** (`2.10 ha • 1m Resolution`)
2. `Waterlogging Risk`: **8.3%** (`1 Priority Pocket • 267 m³ trapped`)
3. `Recommended Channels`: **69 m** (`4 Optimal Routes • 4 Field Outlets`)
4. `Average Field Slope`: **2.43%** (`Gentle Slope • Moderate Drainage`)
Sequential/interaction: yes — 4 KPI cards stagger in cleanly and hold for 2.5s.
Audio intent: Clarity & authority.
Audio-coupled idea: Subtle UI click per card.
Transition mood: clean → Scene 3

### Scene 3 — GIS Map & Optimal Routes — 5.5s (9.0s – 14.5s)
Interactive GIS Map Workspace mockup with `Satellite Imagery (Esri)` + DTM overlay, directional `#00E5FF` runoff arrows, `#2ECC71` optimal drainage channel line to the field outlet, and `#F59E0B` culvert detection badge. Floating HUD bar at top: `CRS: EPSG:32644` • `1.00 m/px` • `WhiteboxTools + Roelens (2018)`.
Sequential/interaction: yes — drainage route line draws from pit to outlet.
Audio intent: Momentum & engineering precision.
Audio-coupled idea: Subtle whoosh as route draws.
Transition mood: clean → Scene 4

### Scene 4 — 3D Terrain Mesh, Profile & Outro — 5.5s (14.5s – 20.0s)
Split view: Left shows **Proposed Channel Elevation Profile** (existing ground vs. dashed `#00E5FF` ditch bed, `Max Cut: 0.42m`). Right shows **3D Terrain Mesh** wireframe in `#00E5FF` & `#2ECC71`. At 17.5s, transitions to clean outro: **"Field Drainage Using LiDAR"** + `Drop .LAS / .LAZ / .TIF • Export PDF, GeoJSON, GeoTIFF`.
Sequential/interaction: yes — profile line draws, then outro locks.
Audio intent: Confident resolution.
Audio-coupled idea: Crisp chime on outro lock, music fades out.
Transition mood: clean → end

**Music mood for this video:** upbeat
**Audio summary:** Clean, modern electronic bed with subtle UI clicks and a crisp chime on the final product lock.
