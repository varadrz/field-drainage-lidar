# Hyperframes Composition Brief: Field Drainage Using LiDAR

## Objective
Create a 20-second, 1920×1080 (30fps) polished product launch video for **Field Drainage Using LiDAR**.

## Output
- Composition directory: `brag-output/composition/`
- Rendered video: `brag-output/brag.mp4`
- Format: landscape — 1920×1080 @ 30fps
- Duration: 20s

## Source Material
- Project root: `c:\Users\Varad D\.gemini\antigravity\scratch\field-drainage-lidar`
- Primary files read: `app.py`, `components/maps.py`, `components/charts.py`, `components/elevation_profile.py`
- Product name: **Field Drainage Using LiDAR**
- Tagline / strongest claim: Precision LiDAR-Based Agricultural Surface Drainage Planning (`WhiteboxTools + Roelens (2018)`)
- Key UI or visual moment to recreate:
  - 4-card KPI strip (`5.2 Acres`, `8.3% Waterlogging Risk`, `69 m Recommended Channels`, `2.43% Average Slope`)
  - Interactive GIS Map with `#00E5FF` waterlogging pockets & `#2ECC71` optimal drainage route
  - Proposed Channel Elevation Profile (`Max Cut: 0.42m`) + 3D Terrain Mesh wireframe

## Creative Direction
- Tone preset: `polished`
- Creative direction: High-precision geospatial SaaS product film
- Angle: Turn raw `.LAS`/`.LAZ`/`.TIF` elevation scans into exact gravity-fed drainage trenches in seconds.
- Avoid: Generic SaaS language, abstract filler, unreadable fast text.

## Visual Identity
- Background: `#0B0D10` (canvas), `#14181F` (cards), `#1C222B` (controls), `#232A35` (borders)
- Text: `#F0F4F8` (primary), `#8B949E` (secondary)
- Accent: `#2ECC71` (Emerald Green), `#00E5FF` (Electric Cyan), `#F59E0B` (Amber)
- Display font: `Inter`
- Body font: `Inter`, `JetBrains Mono` (for GIS numbers)

## Storyboard
1. **The Problem & Hook (0s–4s):** "Flat Farmland. Trapped Water." + dark satellite field grid with glowing `#00E5FF` waterlogging pockets.
2. **The LiDAR Engine & KPI Strip (4s–9s):** `Simulated LiDAR • EPSG:32644 (Metric)` badge + 4 KPI cards staggering in.
3. **GIS Map & Optimal Routes (9s–14.5s):** Floating HUD + animated `#2ECC71` drainage channel drawing from pit to outlet.
4. **3D Terrain Mesh, Profile & Outro (14.5s–20s):** Elevation profile + 3D wireframe → final lock **"Field Drainage Using LiDAR"**.

## Audio
- Music: `assets/music/happy-beats-business-moves-vol-1-by-ende-dot-app.mp3`
- SFX: Subtle UI clicks and impact chime from `assets/sfx/`
