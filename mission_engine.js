/**
 * mission_engine.js — NIDAR AirMouse Autonomous Indoor Mission Engine
 *
 * Ports the Python simulation stack from drone_work/sim/:
 *   - explore2d.py        : 0.1m/0.2m occupancy SLAM, 360-deg LiDAR, frontier_mask + wavefront
 *   - dijkstra_return.py  : 8-neighbor Dijkstra (sqrt(2) diagonals, corner guard) + LoS smoothing
 *   - maze_people_count_v2.py & count_test.py : pixelToWorld depth localization + 0.9m clustering
 *   - plan_to_3d.py       : 2D PNG floorplan rectangle extraction into 3D walls/obstacles
 *
 * Enforces NIDAR AirMouse Rulebook constraints:
 *   - GPS-denied indoor navigation entering & exiting through the same portal
 *   - Up to 6 survivors (humans / dummies) -> IMMEDIATE Dijkstra return once 6/6 confirmed
 *   - 30-minute (1800 s) total mission limit
 *   - Live 2D SLAM map + live onboard front optical camera AI detection (TF.js COCO-SSD or Local Python YOLO+YuNet)
 */

(function (global) {
  'use strict';

  const SQRT2 = Math.SQRT2;
  const LIDAR_N = 360;          // 1-degree angular spacing (matches explore2d.py LIDAR_N=360)
  const LIDAR_MAX_M = 4.2;      // 4.2 m indoor RPLIDAR range
  const WRES = 0.10;            // 10 cm world truth grid
  const MRES = 0.10;            // 10 cm SLAM occupancy grid (matches explore2d.py RES=0.1)
  const CLEAR_M = 0.31;         // safe wall clearance radius (fits >=1.0m NIDAR & plan20 doorways)
  const CRASH_M = 0.28;         // collision threshold
  const JOIN_M = 0.95;          // cluster radius for duplicate suppression (count_test JOIN)
  const MATCH_M = 1.00;         // ground-truth scoring radius
  const TARGET_SURVIVORS = 6;   // NIDAR rulebook: 6 survivors -> immediate return
  const MAX_MISSION_SEC = 1800; // 30 minutes

  // Deterministic PRNG for repeatable test-case placement
  function mulberry32(seed) {
    let a = (seed >>> 0) || 1;
    return function () {
      a |= 0;
      a = (a + 0x6D2B79F5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function dist2D(ax, az, bx, bz) {
    return Math.hypot(bx - ax, bz - az);
  }

  /**
   * 2D ray-segment intersection in meters.
   */
  function castRay2D(ox, oz, dx, dz, maxRange, walls) {
    let closest = maxRange;
    for (let i = 0; i < walls.length; i++) {
      const w = walls[i];
      const sx = w.x2 - w.x1;
      const sz = w.z2 - w.z1;
      const denom = dx * sz - dz * sx;
      if (Math.abs(denom) < 1e-7) continue;
      const qpx = w.x1 - ox;
      const qpz = w.z1 - oz;
      const t = (qpx * sz - qpz * sx) / denom;
      const u = (qpx * dz - qpz * dx) / denom;
      if (t > 0.02 && t < closest && u >= 0 && u <= 1) {
        closest = t;
      }
    }
    return closest;
  }

  /**
   * Converts a grayscale mask (Uint8Array 0/1, rows x cols) into merged axis-aligned rectangles.
   * Exact port of sim/plan_to_3d.py runs_to_rects().
   */
  function runsToRects(mask, rows, cols) {
    const rects = [];
    let active = new Map();
    for (let r = 0; r <= rows; r++) {
      const cur = new Map();
      if (r < rows) {
        let inRun = false;
        let cStart = 0;
        for (let c = 0; c <= cols; c++) {
          const val = c < cols ? mask[r * cols + c] : 0;
          if (val && !inRun) {
            inRun = true;
            cStart = c;
          } else if (!val && inRun) {
            inRun = false;
            const key = cStart + ',' + c;
            cur.set(key, [cStart, c]);
          }
        }
      }
      for (const [key, rStart] of active.entries()) {
        if (!cur.has(key)) {
          const [c0, c1] = key.split(',').map(Number);
          rects.push([rStart, r, c0, c1]);
          active.delete(key);
        }
      }
      for (const [key] of cur.entries()) {
        if (!active.has(key)) {
          active.set(key, r);
        }
      }
    }
    return rects;
  }

  /**
   * Exact chamfer distance transform (in grid cells) from occupied cells (occVal).
   * Fast O(rows*cols) two-pass Euclidean approximation, matching scipy edt closely.
   */
  function computeDistanceTransform(blockedFn, rows, cols, cellSize) {
    const INF = 1e6;
    const d = new Float32Array(rows * cols);
    for (let i = 0; i < rows * cols; i++) {
      d[i] = blockedFn(i) ? 0 : INF;
    }
    // Forward pass
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        if (d[idx] === 0) continue;
        let best = d[idx];
        if (r > 0) best = Math.min(best, d[(r - 1) * cols + c] + 1);
        if (c > 0) best = Math.min(best, d[r * cols + (c - 1)] + 1);
        if (r > 0 && c > 0) best = Math.min(best, d[(r - 1) * cols + (c - 1)] + SQRT2);
        if (r > 0 && c < cols - 1) best = Math.min(best, d[(r - 1) * cols + (c + 1)] + SQRT2);
        d[idx] = best;
      }
    }
    // Backward pass (keep units in grid cells during both passes)
    for (let r = rows - 1; r >= 0; r--) {
      for (let c = cols - 1; c >= 0; c--) {
        const idx = r * cols + c;
        let best = d[idx];
        if (r < rows - 1) best = Math.min(best, d[(r + 1) * cols + c] + 1);
        if (c < cols - 1) best = Math.min(best, d[r * cols + (c + 1)] + 1);
        if (r < rows - 1 && c < cols - 1) best = Math.min(best, d[(r + 1) * cols + (c + 1)] + SQRT2);
        if (r < rows - 1 && c > 0) best = Math.min(best, d[(r + 1) * cols + (c - 1)] + SQRT2);
        d[idx] = best;
      }
    }
    for (let i = 0; i < d.length; i++) {
      d[i] *= cellSize;
    }
    return d;
  }

  /**
   * Min-heap for Dijkstra shortest path.
   */
  class MinHeap {
    constructor() { this.a = []; }
    get size() { return this.a.length; }
    push(item) {
      const a = this.a;
      a.push(item);
      let i = a.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (a[p][0] <= a[i][0]) break;
        const tmp = a[p]; a[p] = a[i]; a[i] = tmp;
        i = p;
      }
    }
    pop() {
      const a = this.a;
      const top = a[0];
      const last = a.pop();
      if (a.length > 0) {
        a[0] = last;
        let i = 0;
        const n = a.length;
        while (true) {
          let l = 2 * i + 1, r = l + 1, sm = i;
          if (l < n && a[l][0] < a[sm][0]) sm = l;
          if (r < n && a[r][0] < a[sm][0]) sm = r;
          if (sm === i) break;
          const tmp = a[i]; a[i] = a[sm]; a[sm] = tmp;
          i = sm;
        }
      }
      return top;
    }
  }

  /**
   * Builds the official NIDAR 15 m x 15 m Rulebook Indoor Arena definition (in meters).
   * - Total outer footprint: 15.0 m x 15.0 m (-7.5..+7.5 in X, -7.5..+7.5 in Z)
   * - Wall height: 2.44 m (8 ft per rulebook)
   * - Corridors: >= 1.25 m (>= 1.0 m rulebook minimum)
   * - Rooms: 2.0 m to 2.5 m modular bays
   * - Single Entry/Exit portal at South wall (X = -5.5 m, Z = +7.5 m) with 2ft x 2ft (0.61 m) launch pad outside at Z = +8.8 m
   */
  function buildNidar15x15MazeDef() {
    const H = 7.5; // 15m / 2
    const wallH = 2.44; // 8 ft
    const thick = 0.16;
    const boxes = []; // { cx, cz, hx, hz, h, type:'wall'|'block' }

    const addWallSeg = (x1, z1, x2, z2, t = thick, h = wallH, type = 'wall') => {
      const cx = (x1 + x2) / 2;
      const cz = (z1 + z2) / 2;
      const hx = Math.abs(x2 - x1) / 2 + t / 2;
      const hz = Math.abs(z2 - z1) / 2 + t / 2;
      boxes.push({ cx, cz, hx, hz, h, type });
    };

    const addBlock = (cx, cz, w, d, h = 1.25) => {
      boxes.push({ cx, cz, hx: w / 2, hz: d / 2, h, type: 'block' });
    };

    // Outer perimeter (15m x 15m) with 1.8m Entry/Exit portal centered at X = -5.7, Z = +7.5
    addWallSeg(-H, -H, H, -H);           // North outer wall (Z = -7.5)
    addWallSeg(-H, -H, -H, H);           // West outer wall (X = -7.5)
    addWallSeg(H, -H, H, H);             // East outer wall (X = +7.5)
    addWallSeg(-H, H, -6.6, H);          // South outer left stub
    addWallSeg(-4.8, H, H, H);           // South outer right wall (leaves 1.8m portal at X=-6.6..-4.8)

    // Internal modular 2m+ rooms & >=1.25m corridors (every room reachable through doorways >=1.2m)
    // West wing rooms (Room A1/A2/A3)
    addWallSeg(-4.2, 7.5, -4.2, 4.2);    // Entrance corridor divider
    addWallSeg(-7.5, 2.5, -5.6, 2.5);    // Room W1 South wall (1.4m door on right)
    addWallSeg(-4.2, 2.5, -4.2, -1.8);   // West spine
    addWallSeg(-7.5, -2.5, -5.6, -2.5);  // Room W2 South wall
    addWallSeg(-4.2, -3.4, -4.2, -7.5);  // Room NW divider (1.6m door at Z=-1.8..-3.4)
    addWallSeg(-4.2, -4.5, -1.2, -4.5);  // North-West room South wall
    addWallSeg(-2.4, -7.5, -2.4, -5.9);  // NW inner doorway

    // Central spine & rooms (Rooms C1, C2, C3)
    addWallSeg(-2.4, 5.8, -2.4, 1.2);    // Central-West corridor divider
    addWallSeg(-2.4, 1.2, 0.2, 1.2);     // Central room South wall
    addWallSeg(1.6, 1.2, 3.2, 1.2);      // Central-East room South wall (1.4m door at X=0.2..1.6)
    addWallSeg(1.2, 1.2, 1.2, -2.8);     // Central partition
    addWallSeg(-2.4, -0.8, -2.4, -3.2);  // Central West wall
    addWallSeg(-2.4, -2.8, -0.2, -2.8);  // Central North wall (door X=-0.2..1.2)
    addWallSeg(1.2, -4.4, 1.2, -7.5);    // North-Central room wall
    addWallSeg(1.2, -4.5, 4.2, -4.5);    // North-East corridor wall

    // South-Central & East wing rooms (Rooms E1, E2, E3)
    addWallSeg(-0.5, 7.5, -0.5, 4.8);    // South-Central room West wall
    addWallSeg(-0.5, 3.4, 3.8, 3.4);     // South-East corridor divider
    addWallSeg(3.8, 7.5, 3.8, 5.0);      // SE room divider (door Z=3.4..5.0)
    addWallSeg(3.2, 3.4, 3.2, -0.4);     // East spine lower
    addWallSeg(5.4, 1.2, 7.5, 1.2);      // East-Mid room divider (door X=3.2..5.4 -> 2.2m)
    addWallSeg(3.2, -1.8, 3.2, -4.5);    // East spine upper (door Z=-0.4..-1.8)
    addWallSeg(5.2, -2.2, 7.5, -2.2);    // NE room divider

    // Disaster debris / collapsed columns (placed away from doorways)
    addBlock(-5.8, 0.2, 0.65, 0.65, 0.45);
    addBlock(-1.1, 5.4, 0.75, 0.75, 1.35);
    addBlock(2.2, -1.2, 0.70, 0.70, 1.40);
    addBlock(5.8, 5.4, 0.75, 0.75, 0.50);
    addBlock(-0.8, -6.0, 0.70, 0.70, 1.35);
    addBlock(5.6, -5.8, 0.75, 0.75, 0.50);

    return {
      name: 'NIDAR 15m × 15m Rulebook Arena',
      bounds: { xMin: -H, xMax: H, zMin: -H, zMax: H },
      arenaBounds: { xMin: -H, xMax: H, zMin: -H, zMax: H },
      entrance: { x: -5.7, z: H },
      start: { x: -5.7, z: H + 1.35 },
      wallH,
      boxes,
      presetSpots: [
        { x: -6.0, z: -0.6, pose: 'seated', kind: 'human', label: 'West Room 1' },
        { x: -5.9, z: -5.6, pose: 'laying_down', kind: 'dummy', label: 'NW Room 2' },
        { x: -0.6, z: -0.9, pose: 'standing', kind: 'human', label: 'Central Bay' },
        { x: 1.8, z: 5.5, pose: 'seated', kind: 'dummy', label: 'South Bay' },
        { x: 5.7, z: -0.5, pose: 'standing', kind: 'human', label: 'East Room' },
        { x: 5.5, z: -4.0, pose: 'laying_down', kind: 'dummy', label: 'NE Room' },
      ],
    };
  }

  /**
   * Parses a 2D maze PNG Image + optional JSON metadata (from layouts/ or user upload)
   * into the exact same wall/block boxes format used by MissionWorld.
   */
  async function parseMazeFromImage(imgUrl, metaJson = null, customWidthM = 15.0) {
    const img = await new Promise((resolve, reject) => {
      const im = new Image();
      im.crossOrigin = 'anonymous';
      im.onload = () => resolve(im);
      im.onerror = () => reject(new Error('Failed to load maze image: ' + imgUrl));
      im.src = imgUrl;
    });

    const canvas = document.createElement('canvas');
    // Preserve sharp wall/doorway edges on 2D floorplans (minimal downsampling)
    const maxDim = 480;
    const scaleDown = Math.min(1, maxDim / Math.max(img.width, img.height));
    const cw = Math.max(20, Math.round(img.width * scaleDown));
    const ch = Math.max(20, Math.round(img.height * scaleDown));
    canvas.width = cw;
    canvas.height = ch;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(img, 0, 0, cw, ch);
    const data = ctx.getImageData(0, 0, cw, ch).data;

    let x0, y1, pxPerM, aBounds, entrance, start, name;
    if (metaJson) {
      // Exact coordinate frame from layouts/plan20_same_*.json
      // Note: Python y_max..y_min maps to Three.js zMin..zMax (z = -y for top-down North=-Z, South=+Z)
      const S = metaJson.px_per_m * scaleDown;
      pxPerM = S;
      x0 = metaJson.x_min;
      const yMax = metaJson.y_max;
      const yMin = yMax - ch / S;
      // Convert Python Y (up) -> Three.js Z (South = +Z) so entrance at Python y=0 is at Z=+H/2
      const W = metaJson.room_size * 5;
      const H = metaJson.room_size * 4;
      y1 = yMax; // used below during flip
      aBounds = { xMin: 0, xMax: W, zMin: -H, zMax: 0 };
      entrance = { x: metaJson.entrance[0], z: -metaJson.entrance[1] };
      start = { x: metaJson.start[0], z: -metaJson.start[1] };
      name = `20-Room Maze (Seed ${metaJson.seed})`;

      const wallMask = new Uint8Array(cw * ch);
      const blockMask = new Uint8Array(cw * ch);
      for (let r = 0; r < ch; r++) {
        for (let c = 0; c < cw; c++) {
          const idx = (r * cw + c) * 4;
          const gray = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
          if (gray < 45) wallMask[r * cw + c] = 1;
          else if (gray < 150) blockMask[r * cw + c] = 1;
        }
      }

      const boxes = [];
      for (const [mask, h, type] of [[wallMask, 2.2, 'wall'], [blockMask, 1.2, 'block']]) {
        const rects = runsToRects(mask, ch, cw);
        for (const [r0, r1, c0, c1] of rects) {
          const xa = x0 + c0 / S;
          const xb = x0 + c1 / S;
          const ya = yMax - r1 / S;
          const yb = yMax - r0 / S;
          // Map (x, y) -> (x, z = -y)
          const za = -yb;
          const zb = -ya;
          boxes.push({
            cx: (xa + xb) / 2,
            cz: (za + zb) / 2,
            hx: Math.max(0.05, (xb - xa) / 2),
            hz: Math.max(0.05, (zb - za) / 2),
            h,
            type,
          });
        }
      }

      // Center around (0, 0) for nice Three.js camera framing
      const shiftX = -W / 2;
      const shiftZ = H / 2;
      for (const b of boxes) { b.cx += shiftX; b.cz += shiftZ; }
      entrance.x += shiftX; entrance.z += shiftZ;
      start.x += shiftX; start.z += shiftZ;
      aBounds.xMin += shiftX; aBounds.xMax += shiftX;
      aBounds.zMin += shiftZ; aBounds.zMax += shiftZ;

      return {
        name,
        bounds: {
          xMin: aBounds.xMin - 1.5,
          xMax: aBounds.xMax + 1.5,
          zMin: aBounds.zMin - 2.5,
          zMax: aBounds.zMax + 3.0,
        },
        arenaBounds: aBounds,
        entrance,
        start,
        wallH: 2.2,
        boxes,
        presetSpots: null,
      };
    }

    // Custom uploaded 2D maze PNG: black pixels (< 140) = walls
    const S = cw / customWidthM;
    const worldW = cw / S;
    const worldD = ch / S;
    const wallMask = new Uint8Array(cw * ch);
    for (let r = 0; r < ch; r++) {
      for (let c = 0; c < cw; c++) {
        const idx = (r * cw + c) * 4;
        const gray = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
        if (gray < 140) wallMask[r * cw + c] = 1;
      }
    }

    // Find an open gap along the bottom edge (last few rows) as the Entry/Exit portal
    let bestRunStart = -1, bestRunLen = 0, curStart = -1, curLen = 0;
    const probeRow = Math.max(0, ch - 4);
    for (let c = 0; c < cw; c++) {
      const blocked = wallMask[probeRow * cw + c] || wallMask[Math.max(0, probeRow - 3) * cw + c];
      if (!blocked) {
        if (curStart < 0) curStart = c;
        curLen++;
        if (curLen > bestRunLen) { bestRunLen = curLen; bestRunStart = curStart; }
      } else {
        curStart = -1; curLen = 0;
      }
    }
    const entCol = bestRunLen >= 4 ? (bestRunStart + bestRunLen / 2) : cw / 2;
    const entX = -worldW / 2 + entCol / S;
    const entZ = worldD / 2;

    const boxes = [];
    for (const [r0, r1, c0, c1] of runsToRects(wallMask, ch, cw)) {
      const xa = -worldW / 2 + c0 / S;
      const xb = -worldW / 2 + c1 / S;
      const za = -worldD / 2 + r0 / S;
      const zb = -worldD / 2 + r1 / S;
      boxes.push({
        cx: (xa + xb) / 2,
        cz: (za + zb) / 2,
        hx: Math.max(0.05, (xb - xa) / 2),
        hz: Math.max(0.05, (zb - za) / 2),
        h: 2.4,
        type: 'wall',
      });
    }

    return {
      name: 'Custom Uploaded 2D Maze',
      bounds: {
        xMin: -worldW / 2 - 1.5,
        xMax: worldW / 2 + 1.5,
        zMin: -worldD / 2 - 1.5,
        zMax: worldD / 2 + 2.8,
      },
      arenaBounds: {
        xMin: -worldW / 2,
        xMax: worldW / 2,
        zMin: -worldD / 2,
        zMax: worldD / 2,
      },
      entrance: { x: entX, z: entZ },
      start: { x: entX, z: entZ + 1.35 },
      wallH: 2.4,
      boxes,
      presetSpots: null,
    };
  }

  /**
   * MissionWorld: builds 2D occupancy grid, 2D wall segments for raycasting,
   * distance transform clearance, and spawns 6 survivors.
   */
  class MissionWorld {
    constructor(mazeDef) {
      this.def = mazeDef;
      this.bounds = mazeDef.bounds;
      this.arena = mazeDef.arenaBounds;
      this.x0 = this.bounds.xMin;
      this.z0 = this.bounds.zMin;
      this.cols = Math.ceil((this.bounds.xMax - this.bounds.xMin) / WRES);
      this.rows = Math.ceil((this.bounds.zMax - this.bounds.zMin) / WRES);
      this.occ = new Uint8Array(this.rows * this.cols);
      this.walls2D = [];

      // Rasterize boxes into 2D occupancy and 4-edge raycast segments
      for (const b of mazeDef.boxes) {
        const x1 = b.cx - b.hx, x2 = b.cx + b.hx;
        const z1 = b.cz - b.hz, z2 = b.cz + b.hz;
        this.walls2D.push({ x1, z1, x2, z2: z1 });
        this.walls2D.push({ x1: x2, z1, x2, z2 });
        this.walls2D.push({ x1: x2, z1: z2, x2: x1, z2 });
        this.walls2D.push({ x1, z1: z2, x2: x1, z2: z1 });

        const cMin = Math.max(0, Math.floor((x1 - this.x0) / WRES));
        const cMax = Math.min(this.cols - 1, Math.floor((x2 - this.x0) / WRES));
        const rMin = Math.max(0, Math.floor((z1 - this.z0) / WRES));
        const rMax = Math.min(this.rows - 1, Math.floor((z2 - this.z0) / WRES));
        for (let r = rMin; r <= rMax; r++) {
          for (let c = cMin; c <= cMax; c++) {
            this.occ[r * this.cols + c] = 1;
          }
        }
      }

      this.clearField = computeDistanceTransform((i) => this.occ[i] === 1, this.rows, this.cols, WRES);

      this.lidarAngles = new Float32Array(LIDAR_N);
      for (let i = 0; i < LIDAR_N; i++) {
        this.lidarAngles[i] = (i / LIDAR_N) * Math.PI * 2;
      }
    }

    clearance(x, z) {
      const c = Math.floor((x - this.x0) / WRES);
      const r = Math.floor((z - this.z0) / WRES);
      if (r < 0 || r >= this.rows || c < 0 || c >= this.cols) return 9.0;
      return this.clearField[r * this.cols + c];
    }

    scan(x, z) {
      const ranges = new Float32Array(LIDAR_N);
      const hits = new Uint8Array(LIDAR_N);
      for (let i = 0; i < LIDAR_N; i++) {
        const a = this.lidarAngles[i];
        const dx = Math.cos(a);
        const dz = Math.sin(a);
        const d = castRay2D(x, z, dx, dz, LIDAR_MAX_M, this.walls2D);
        ranges[i] = d;
        hits[i] = d < LIDAR_MAX_M - 0.03 ? 1 : 0;
      }
      return { ranges, hits };
    }

    hasLineOfSight(x1, z1, x2, z2) {
      const dx = x2 - x1;
      const dz = z2 - z1;
      const dist = Math.hypot(dx, dz);
      if (dist < 0.05) return true;
      const hitDist = castRay2D(x1, z1, dx / dist, dz / dist, dist, this.walls2D);
      return hitDist >= dist - 0.08;
    }

    /**
     * Generates 6 valid survivor spots inside the arena according to test-case mode.
     */
    generateSixSurvivors(mode = 'rulebook_6', seed = 101) {
      const poses = ['standing', 'seated', 'laying_down'];
      const kinds = ['human', 'dummy'];

      if (mode === 'rulebook_6' && this.def.presetSpots && this.def.presetSpots.length === TARGET_SURVIVORS) {
        return this.def.presetSpots.map((s, idx) => ({
          id: idx + 1,
          x: s.x,
          z: s.z,
          yaw: ((idx * 1.15) % (Math.PI * 2)),
          pose: s.pose,
          kind: s.kind,
          roomLabel: s.label,
          detected: false,
          detectedAtSec: null,
        }));
      }

      const rng = mulberry32(seed);
      const spots = [];
      const ent = this.def.entrance;
      const a = this.arena;

      // Build reachable free cells from entrance using BFS so we never place a survivor inside a sealed void
      const startC = Math.min(this.cols - 1, Math.max(0, Math.floor((ent.x - this.x0) / WRES)));
      const startR = Math.min(this.rows - 1, Math.max(0, Math.floor((ent.z - 0.8 - this.z0) / WRES)));
      const reachable = new Uint8Array(this.rows * this.cols);
      const q = [[startR, startC]];
      if (this.clearField[startR * this.cols + startC] >= 0.35) {
        reachable[startR * this.cols + startC] = 1;
      }
      let head = 0;
      const candidates = [];
      while (head < q.length) {
        const [r, c] = q[head++];
        const wx = this.x0 + (c + 0.5) * WRES;
        const wz = this.z0 + (r + 0.5) * WRES;
        const cl = this.clearField[r * this.cols + c];
        if (
          wx > a.xMin + 0.65 && wx < a.xMax - 0.65 &&
          wz > a.zMin + 0.65 && wz < a.zMax - 0.65 &&
          cl >= 0.58 &&
          dist2D(wx, wz, ent.x, ent.z) > 2.2
        ) {
          candidates.push({ x: wx, z: wz, distEnt: dist2D(wx, wz, ent.x, ent.z), cl });
        }
        for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const nr = r + dr, nc = c + dc;
          if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
          const nIdx = nr * this.cols + nc;
          if (reachable[nIdx] || this.clearField[nIdx] < 0.38) continue;
          reachable[nIdx] = 1;
          q.push([nr, nc]);
        }
      }

      let pool = candidates;
      if (mode === 'deep_rooms') {
        pool = candidates.slice().sort((p1, p2) => p2.distEnt - p1.distEnt).slice(0, Math.max(40, Math.floor(candidates.length * 0.45)));
      } else if (mode === 'corridors_corners') {
        pool = candidates.filter((p) => p.cl < 0.95);
        if (pool.length < 20) pool = candidates;
      }

      // Shuffle pool deterministically
      const shuffled = pool.slice();
      for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = shuffled[i]; shuffled[i] = shuffled[j]; shuffled[j] = tmp;
      }

      const minBetween = 2.4;
      for (const cand of shuffled) {
        if (spots.length >= TARGET_SURVIVORS) break;
        if (spots.some((s) => dist2D(cand.x, cand.z, s.x, s.z) < minBetween)) continue;
        const idx = spots.length;
        spots.push({
          id: idx + 1,
          x: cand.x,
          z: cand.z,
          yaw: rng() * Math.PI * 2,
          pose: poses[idx % poses.length],
          kind: kinds[idx % kinds.length],
          roomLabel: null,
          detected: false,
          detectedAtSec: null,
        });
      }

      // Relax spacing if maze is tight
      if (spots.length < TARGET_SURVIVORS) {
        for (const cand of shuffled) {
          if (spots.length >= TARGET_SURVIVORS) break;
          if (spots.some((s) => dist2D(cand.x, cand.z, s.x, s.z) < 1.3)) continue;
          const idx = spots.length;
          spots.push({
            id: idx + 1,
            x: cand.x,
            z: cand.z,
            yaw: rng() * Math.PI * 2,
            pose: poses[idx % poses.length],
            kind: kinds[idx % kinds.length],
            roomLabel: null,
            detected: false,
            detectedAtSec: null,
          });
        }
      }

      return spots;
    }
  }

  /**
   * SlamMap: 0.20 m occupancy grid built incrementally from 360-deg LiDAR scans.
   * Exact port of explore2d.py Map + trav_mask + frontier_mask + wavefront + dijkstra_return.py.
   */
  class SlamMap {
    constructor(world) {
      this.world = world;
      this.res = MRES;
      this.x0 = world.bounds.xMin;
      this.z0 = world.bounds.zMin;
      this.cols = Math.ceil((world.bounds.xMax - world.bounds.xMin) / this.res);
      this.rows = Math.ceil((world.bounds.zMax - world.bounds.zMin) / this.res);
      this.grid = new Uint8Array(this.rows * this.cols); // 0=unseen, 1=free, 2=wall
      this.camSeen = new Uint8Array(this.rows * this.cols); // 1=swept by front optical camera frustum
      this.arenaMask = new Uint8Array(this.rows * this.cols);
      this.truthFree = new Uint8Array(this.rows * this.cols);

      const a = world.arena;
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const [wx, wz] = this.xz(r, c);
          if (wx >= a.xMin && wx <= a.xMax && wz >= a.zMin && wz <= a.zMax) {
            this.arenaMask[r * this.cols + c] = 1;
            const wr = Math.floor((wz - world.z0) / WRES);
            const wc = Math.floor((wx - world.x0) / WRES);
            if (wr >= 0 && wr < world.rows && wc >= 0 && wc < world.cols) {
              if (world.occ[wr * world.cols + wc] === 0) {
                this.truthFree[r * this.cols + c] = 1;
              }
            }
          }
        }
      }
      this.truthFreeCount = this.truthFree.reduce((acc, v) => acc + v, 0) || 1;
    }

    cell(x, z) {
      return [
        Math.min(this.rows - 1, Math.max(0, Math.floor((z - this.z0) / this.res))),
        Math.min(this.cols - 1, Math.max(0, Math.floor((x - this.x0) / this.res))),
      ];
    }

    xz(r, c) {
      return [this.x0 + (c + 0.5) * this.res, this.z0 + (r + 0.5) * this.res];
    }

    update(x, z, scan) {
      const { ranges, hits } = scan;
      const step = 0.05;
      for (let i = 0; i < LIDAR_N; i++) {
        const ang = this.world.lidarAngles[i];
        const dx = Math.cos(ang);
        const dz = Math.sin(ang);
        const rng = ranges[i];
        for (let t = 0; t < rng - 0.08; t += step) {
          const px = x + dx * t;
          const pz = z + dz * t;
          const c = Math.floor((px - this.x0) / this.res);
          const r = Math.floor((pz - this.z0) / this.res);
          if (r >= 0 && r < this.rows && c >= 0 && c < this.cols) {
            const idx = r * this.cols + c;
            if (this.grid[idx] === 0) this.grid[idx] = 1;
          }
        }
        if (hits[i]) {
          const hx = x + dx * rng;
          const hz = z + dz * rng;
          const hc = Math.floor((hx - this.x0) / this.res);
          const hr = Math.floor((hz - this.z0) / this.res);
          if (hr >= 0 && hr < this.rows && hc >= 0 && hc < this.cols) {
            this.grid[hr * this.cols + hc] = 2;
          }
        }
      }
    }

    /**
     * Marks floor cells actually visible within the onboard nose camera's FOV cone (default 68 deg).
     * Prevents LiDAR-only hallway scans from marking closed rooms as visually inspected.
     */
    markCameraFov(x, z, yaw, fovRad = (68 * Math.PI) / 180, maxRange = 4.0) {
      const half = fovRad * 0.48;
      const rays = 25;
      const step = 0.08;
      for (let i = 0; i < rays; i++) {
        const a = -half + (i / (rays - 1)) * (half * 2);
        // Three.js yaw: forward = (sin(yaw), cos(yaw)); rotating by angle a around Y
        const ang = yaw + a;
        const dx = Math.sin(ang);
        const dz = Math.cos(ang);
        const hitDist = castRay2D(x, z, dx, dz, maxRange, this.world.walls2D);
        const lim = Math.min(maxRange, hitDist);
        for (let t = 0; t <= lim - 0.05; t += step) {
          const px = x + dx * t;
          const pz = z + dz * t;
          const c = Math.floor((px - this.x0) / this.res);
          const r = Math.floor((pz - this.z0) / this.res);
          if (r >= 0 && r < this.rows && c >= 0 && c < this.cols) {
            this.camSeen[r * this.cols + c] = 1;
          }
        }
      }
    }

    coverage() {
      let seen = 0;
      for (let i = 0; i < this.grid.length; i++) {
        if (this.truthFree[i] && this.grid[i] === 1) seen++;
      }
      return seen / this.truthFreeCount;
    }

    /**
     * Builds traversable occupancy mask at the given clearance.
     * If ensureCell lies inside the wall-clearance buffer (e.g. near a doorway frame),
     * opens the shortest free-space (grid !== 2) bridge from ensureCell to safe space so
     * the drone is never marooned with zero traversable neighbors.
     */
    travMask(ensureCell = null, minClearM = CLEAR_M) {
      const dt = computeDistanceTransform((i) => this.grid[i] === 2, this.rows, this.cols, this.res);
      const trav = new Uint8Array(this.rows * this.cols);
      for (let i = 0; i < trav.length; i++) {
        if (this.grid[i] === 1 && dt[i] >= minClearM) {
          trav[i] = 1;
        }
      }
      if (ensureCell) {
        const sIdx = ensureCell[0] * this.cols + ensureCell[1];
        trav[sIdx] = 1;
        // Check if ensureCell has an 8-connected cardinal/valid neighbor in trav
        let hasValidNbr = false;
        const sr = ensureCell[0], sc = ensureCell[1];
        for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
          const nr = sr + dr, nc = sc + dc;
          if (nr >= 0 && nr < this.rows && nc >= 0 && nc < this.cols && trav[nr * this.cols + nc]) {
            hasValidNbr = true;
            break;
          }
        }
        if (!hasValidNbr) {
          // BFS across non-wall cells (grid !== 2) to connect ensureCell to main trav component
          const prev = new Int32Array(this.rows * this.cols).fill(-1);
          const vis = new Uint8Array(this.rows * this.cols);
          const q = [sIdx];
          vis[sIdx] = 1;
          let head = 0;
          let bridgeIdx = -1;
          while (head < q.length && head < 400) {
            const cur = q[head++];
            if (cur !== sIdx && trav[cur]) {
              bridgeIdx = cur;
              break;
            }
            const r = Math.floor(cur / this.cols);
            const c = cur % this.cols;
            for (const [dr, dc] of [[-1, 0], [1, 0], [0, -1], [0, 1]]) {
              const nr = r + dr, nc = c + dc;
              if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
              const ni = nr * this.cols + nc;
              if (vis[ni] || this.grid[ni] === 2) continue;
              vis[ni] = 1;
              prev[ni] = cur;
              q.push(ni);
            }
          }
          if (bridgeIdx >= 0) {
            let p = bridgeIdx;
            while (p >= 0) {
              trav[p] = 1;
              if (p === sIdx) break;
              p = prev[p];
            }
          } else {
            // Emergency local bubble on non-wall neighbors
            for (let dr = -1; dr <= 1; dr++) {
              for (let dc = -1; dc <= 1; dc++) {
                const nr = sr + dr, nc = sc + dc;
                if (nr >= 0 && nr < this.rows && nc >= 0 && nc < this.cols) {
                  const ni = nr * this.cols + nc;
                  if (this.grid[ni] !== 2) trav[ni] = 1;
                }
              }
            }
          }
        }
      }
      return trav;
    }

    frontierMask(trav, minClusterSize = 3, searchRadius = 2) {
      const f = new Uint8Array(this.rows * this.cols);
      for (let r = 0; r < this.rows; r++) {
        for (let c = 0; c < this.cols; c++) {
          const idx = r * this.cols + c;
          if (!trav[idx] || !this.arenaMask[idx]) continue;
          let nearUnknown = false;
          for (let dr = -searchRadius; dr <= searchRadius && !nearUnknown; dr++) {
            for (let dc = -searchRadius; dc <= searchRadius; dc++) {
              const nr = r + dr, nc = c + dc;
              if (nr >= 0 && nr < this.rows && nc >= 0 && nc < this.cols) {
                if (this.grid[nr * this.cols + nc] === 0) {
                  nearUnknown = true;
                  break;
                }
              }
            }
          }
          if (nearUnknown) f[idx] = 1;
        }
      }
      if (minClusterSize <= 1) return f;
      const visited = new Uint8Array(f.length);
      const out = new Uint8Array(f.length);
      for (let i = 0; i < f.length; i++) {
        if (!f[i] || visited[i]) continue;
        const comp = [];
        const q = [i];
        visited[i] = 1;
        let h = 0;
        while (h < q.length) {
          const cur = q[h++];
          comp.push(cur);
          const cr = Math.floor(cur / this.cols);
          const cc = cur % this.cols;
          for (let dr = -1; dr <= 1; dr++) {
            for (let dc = -1; dc <= 1; dc++) {
              if (!dr && !dc) continue;
              const nr = cr + dr, nc = cc + dc;
              if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
              const ni = nr * this.cols + nc;
              if (f[ni] && !visited[ni]) {
                visited[ni] = 1;
                q.push(ni);
              }
            }
          }
        }
        if (comp.length >= minClusterSize) {
          for (const ci of comp) out[ci] = 1;
        }
      }
      return out;
    }

    /**
     * Traversable arena floor cells not yet inspected by the front camera (for visual sweep fallback).
     */
    uninspectedFreeMask(trav) {
      const m = new Uint8Array(this.rows * this.cols);
      for (let i = 0; i < m.length; i++) {
        if (trav[i] && this.arenaMask[i] && !this.camSeen[i]) {
          m[i] = 1;
        }
      }
      return m;
    }

    /**
     * Wavefront BFS to nearest target cell (explore2d.py).
     * Never stops immediately at startCell unless allowStart === true, preventing early abort
     * when the drone happens to sit on a frontier cell during periodic replanning.
     */
    wavefrontNearest(trav, startCell, targetsMask, allowStart = false) {
      const sIdx = startCell[0] * this.cols + startCell[1];
      if (allowStart && targetsMask[sIdx]) return [startCell];
      const prev = new Int32Array(this.rows * this.cols).fill(-1);
      const visited = new Uint8Array(this.rows * this.cols);
      visited[sIdx] = 1;
      const q = [sIdx];
      let head = 0;
      let hitIdx = -1;
      while (head < q.length) {
        const cur = q[head++];
        const r = Math.floor(cur / this.cols);
        const c = cur % this.cols;
        for (let dr = -1; dr <= 1; dr++) {
          for (let dc = -1; dc <= 1; dc++) {
            if (!dr && !dc) continue;
            const nr = r + dr, nc = c + dc;
            if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
            if (dr && dc && (!trav[(r + dr) * this.cols + c] || !trav[r * this.cols + (c + dc)])) continue;
            const ni = nr * this.cols + nc;
            if (!trav[ni] || visited[ni]) continue;
            visited[ni] = 1;
            prev[ni] = cur;
            if (targetsMask[ni] && (allowStart || ni !== sIdx)) {
              hitIdx = ni;
              break;
            }
            q.push(ni);
          }
          if (hitIdx >= 0) break;
        }
        if (hitIdx >= 0) break;
      }
      if (hitIdx < 0) return null;
      const cells = [];
      let cur = hitIdx;
      while (cur >= 0) {
        cells.push([Math.floor(cur / this.cols), cur % this.cols]);
        if (cur === sIdx) break;
        cur = prev[cur];
      }
      return cells.reverse();
    }

    /**
     * Progressive exploration planner:
     *   1. Nearest frontier cluster (>=3 cells) at safe clearance (0.31 m)
     *   2. Any frontier cell (>=1 cell, wider neighbor radius) at 0.31 m
     *   3. Progressive doorway-squeeze clearance relaxation (0.23 m -> 0.16 m) for narrow portals
     *   4. Visual blind-spot sweep (uninspectedFreeMask) so camera inspects rooms even after 99% LiDAR SLAM
     */
    planNextExploreRoute(x, z, foundCount = 0) {
      const srcCell = this.cell(x, z);
      const clearances = [CLEAR_M, 0.23, 0.16];
      const frontierPasses = [
        [3, 2],
        [1, 3],
      ];

      for (const clr of clearances) {
        const trav = this.travMask(srcCell, clr);
        for (const [minClust, rad] of frontierPasses) {
          const fMask = this.frontierMask(trav, minClust, rad);
          const cells = this.wavefrontNearest(trav, srcCell, fMask, false);
          if (cells && cells.length > 1) {
            const smoothed = this.smoothCells(trav, cells);
            if (smoothed && smoothed.length > 1) {
              return {
                mode: clr === CLEAR_M ? 'frontier' : 'doorway_squeeze',
                points: smoothed.slice(1).map(([r, c]) => {
                  const [wx, wz] = this.xz(r, c);
                  return { x: wx, z: wz };
                }),
              };
            }
          }
        }
      }

      // If < 6 survivors found, sweep uninspected floor pockets where front camera never looked
      if (foundCount < TARGET_SURVIVORS) {
        for (const clr of [CLEAR_M, 0.22]) {
          const trav = this.travMask(srcCell, clr);
          const unseenCam = this.uninspectedFreeMask(trav);
          const cells = this.wavefrontNearest(trav, srcCell, unseenCam, false);
          if (cells && cells.length > 1) {
            const smoothed = this.smoothCells(trav, cells);
            if (smoothed && smoothed.length > 1) {
              return {
                mode: 'visual_sweep',
                points: smoothed.slice(1).map(([r, c]) => {
                  const [wx, wz] = this.xz(r, c);
                  return { x: wx, z: wz };
                }),
              };
            }
          }
        }
      }

      return null;
    }

    /**
     * Progressive Dijkstra shortest-path return to Entry/Exit portal with clearance relaxation fallback.
     */
    planReturnRoute(x, z, targetX, targetZ) {
      const srcCell = this.cell(x, z);
      for (const clr of [CLEAR_M, 0.23, 0.14]) {
        const trav = this.travMask(srcCell, clr);
        const goalMask = this.goalBoxMask(targetX, targetZ, trav);
        const rawCells = this.dijkstra(trav, srcCell, goalMask);
        if (rawCells && rawCells.length > 0) {
          const smoothCells = this.smoothCells(trav, rawCells);
          return smoothCells.map(([r, c]) => {
            const [wx, wz] = this.xz(r, c);
            return { x: wx, z: wz };
          });
        }
      }
      return null;
    }

    /**
     * Exact 8-connected Dijkstra shortest-path planner on seen free floor (dijkstra_return.py).
     */
    dijkstra(trav, srcCell, targetsMask) {
      const sIdx = srcCell[0] * this.cols + srcCell[1];
      const best = new Float64Array(this.rows * this.cols).fill(Infinity);
      const prev = new Int32Array(this.rows * this.cols).fill(-1);
      best[sIdx] = 0;
      const heap = new MinHeap();
      heap.push([0, sIdx]);

      const nbrs = [
        [-1, 0, 1], [1, 0, 1], [0, -1, 1], [0, 1, 1],
        [-1, -1, SQRT2], [-1, 1, SQRT2], [1, -1, SQRT2], [1, 1, SQRT2],
      ];

      while (heap.size > 0) {
        const [d, cur] = heap.pop();
        if (d > best[cur]) continue;
        if (targetsMask[cur]) {
          const cells = [];
          let p = cur;
          while (p >= 0) {
            cells.push([Math.floor(p / this.cols), p % this.cols]);
            if (p === sIdx) break;
            p = prev[p];
          }
          return cells.reverse();
        }
        const r = Math.floor(cur / this.cols);
        const c = cur % this.cols;
        for (const [dr, dc, w] of nbrs) {
          const nr = r + dr, nc = c + dc;
          if (nr < 0 || nr >= this.rows || nc < 0 || nc >= this.cols) continue;
          const ni = nr * this.cols + nc;
          if (!trav[ni]) continue;
          if (dr && dc && (!trav[(r + dr) * this.cols + c] || !trav[r * this.cols + (c + dc)])) {
            continue; // prevent squeezing past diagonal corners
          }
          const nd = d + w;
          if (nd < best[ni]) {
            best[ni] = nd;
            prev[ni] = cur;
            heap.push([nd, ni]);
          }
        }
      }
      return null;
    }

    lineFree(trav, a, b) {
      const [r0, c0] = a;
      const [r1, c1] = b;
      const n = Math.max(1, Math.floor(Math.max(Math.abs(r1 - r0), Math.abs(c1 - c0)) * 2) + 1);
      for (let i = 0; i <= n; i++) {
        const t = i / n;
        const rf = r0 + (r1 - r0) * t;
        const cf = c0 + (c1 - c0) * t;
        for (const r of [Math.floor(rf), Math.ceil(rf)]) {
          for (const c of [Math.floor(cf), Math.ceil(cf)]) {
            if (r < 0 || r >= this.rows || c < 0 || c >= this.cols || !trav[r * this.cols + c]) {
              return false;
            }
          }
        }
      }
      return true;
    }

    /**
     * Shortcut staircase corners where seen free floor is completely clear (dijkstra_return.py).
     */
    smoothCells(trav, cells) {
      if (!cells || cells.length <= 2) return cells;
      const out = [cells[0]];
      let i = 0;
      while (i < cells.length - 1) {
        let j = cells.length - 1;
        while (j > i + 1 && !this.lineFree(trav, cells[i], cells[j])) {
          j--;
        }
        out.push(cells[j]);
        i = j;
      }
      return out;
    }

    goalBoxMask(targetX, targetZ, trav) {
      const [gr, gc] = this.cell(targetX, targetZ);
      const mask = new Uint8Array(this.rows * this.cols);
      for (let rad = 2; rad <= 6; rad += 2) {
        let count = 0;
        for (let dr = -rad; dr <= rad; dr++) {
          for (let dc = -rad; dc <= rad; dc++) {
            const nr = gr + dr, nc = gc + dc;
            if (nr >= 0 && nr < this.rows && nc >= 0 && nc < this.cols) {
              const idx = nr * this.cols + nc;
              if (trav[idx]) {
                mask[idx] = 1;
                count++;
              }
            }
          }
        }
        if (count > 0) break;
      }
      return mask;
    }
  }

  /**
   * Loop erasure on recorded drone trail (dijkstra_return.py loop_erase) for baseline comparison.
   */
  function loopErase(trail, k = 0.35) {
    const route = [];
    const index = new Map();
    for (const p of trail) {
      const key = `${Math.floor(p.x / k)},${Math.floor(p.z / k)}`;
      if (index.has(key)) {
        const cut = index.get(key);
        for (let i = cut + 1; i < route.length; i++) {
          const q = route[i];
          index.delete(`${Math.floor(q.x / k)},${Math.floor(q.z / k)}`);
        }
        route.length = cut + 1;
      } else {
        index.set(key, route.length);
        route.push(p);
      }
    }
    return route;
  }

  function pathLength(pts) {
    let s = 0;
    for (let i = 1; i < pts.length; i++) {
      s += dist2D(pts[i - 1].x, pts[i - 1].z, pts[i].x, pts[i].z);
    }
    return s;
  }

  /**
   * Builds an upgraded, realistic articulated 3D human/dummy model in Three.js (millimeters).
   * Poses: 'standing', 'seated', 'laying_down'.
   */
  function buildArticulatedSurvivor(THREE, spec) {
    const grp = new THREE.Group();
    const isHuman = spec.kind === 'human';

    const skinMat = new THREE.MeshStandardMaterial({
      color: isHuman ? 0xe8b896 : 0xd6cfc2,
      roughness: isHuman ? 0.55 : 0.72,
      metalness: 0.04,
    });
    const vestColors = [0xea580c, 0x0284c7, 0xdc2626, 0x16a34a, 0x9333ea, 0xca8a04];
    const jacketMat = new THREE.MeshStandardMaterial({
      color: vestColors[(spec.id - 1) % vestColors.length],
      roughness: 0.58,
      metalness: 0.05,
    });
    const pantsMat = new THREE.MeshStandardMaterial({
      color: isHuman ? 0x1e293b : 0x475569,
      roughness: 0.70,
    });
    const hairMat = new THREE.MeshStandardMaterial({
      color: isHuman ? 0x231f20 : 0x94a3b8,
      roughness: 0.80,
    });
    const bootMat = new THREE.MeshStandardMaterial({ color: 0x111827, roughness: 0.82 });
    const stripeMat = new THREE.MeshStandardMaterial({
      color: 0xfef08a,
      emissive: 0xfde047,
      emissiveIntensity: 0.18,
      roughness: 0.35,
    });

    // Articulated body rig (rigRoot oriented per pose)
    const rig = new THREE.Group();
    grp.add(rig);

    const makeLimb = (rTop, rBot, len, mat, x, y, z, rx = 0, ry = 0, rz = 0) => {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(rTop, rBot, len, 12), mat);
      m.position.set(x, y, z);
      m.rotation.set(rx, ry, rz);
      m.castShadow = true;
      return m;
    };

    // Head + neck + hair cap + face visor/features
    const headGrp = new THREE.Group();
    const head = new THREE.Mesh(new THREE.SphereGeometry(108, 16, 14), skinMat);
    head.scale.set(0.92, 1.08, 0.98);
    headGrp.add(head);
    const hair = new THREE.Mesh(new THREE.SphereGeometry(112, 14, 10, 0, Math.PI * 2, 0, Math.PI * 0.56), hairMat);
    hair.position.y = 14;
    headGrp.add(hair);
    // Subtle eyes & nose for YuNet/visual clarity
    const eyeGeo = new THREE.SphereGeometry(12, 8, 8);
    const eyeMat = new THREE.MeshBasicMaterial({ color: 0x1e293b });
    const eyeL = new THREE.Mesh(eyeGeo, eyeMat); eyeL.position.set(-34, 14, 96);
    const eyeR = new THREE.Mesh(eyeGeo, eyeMat); eyeR.position.set(34, 14, 96);
    headGrp.add(eyeL, eyeR);

    // Torso & reflective safety band
    const torso = new THREE.Mesh(new THREE.CylinderGeometry(165, 140, 490, 14), jacketMat);
    torso.scale.set(1.15, 1, 0.72);
    const safetyBand = new THREE.Mesh(new THREE.CylinderGeometry(170, 158, 70, 14), stripeMat);
    safetyBand.scale.set(1.16, 1, 0.73);
    safetyBand.position.y = 20;
    const neck = makeLimb(46, 52, 90, skinMat, 0, 275, 0);

    // Arms
    const armL = makeLimb(48, 36, 520, jacketMat, -220, -10, 15, -0.15, 0, 0.12);
    const armR = makeLimb(48, 36, 520, jacketMat, 220, -10, 15, -0.15, 0, -0.12);
    const handL = new THREE.Mesh(new THREE.SphereGeometry(38, 10, 10), skinMat);
    handL.position.set(-252, -265, 55);
    const handR = new THREE.Mesh(new THREE.SphereGeometry(38, 10, 10), skinMat);
    handR.position.set(252, -265, 55);

    if (spec.pose === 'standing') {
      rig.position.set(0, 1060, 0);
      torso.position.set(0, 0, 0);
      headGrp.position.set(0, 385, 0);
      rig.add(torso, safetyBand, neck, headGrp, armL, armR, handL, handR);
      // Legs straight down to Y = 0
      rig.add(makeLimb(72, 50, 760, pantsMat, -95, -620, 0));
      rig.add(makeLimb(72, 50, 760, pantsMat, 95, -620, 0));
      const bootL = new THREE.Mesh(new THREE.BoxGeometry(95, 75, 190), bootMat);
      bootL.position.set(-95, -1022, 35);
      const bootR = new THREE.Mesh(new THREE.BoxGeometry(95, 75, 190), bootMat);
      bootR.position.set(95, -1022, 35);
      rig.add(bootL, bootR);
    } else if (spec.pose === 'seated') {
      rig.position.set(0, 440, 0);
      torso.position.set(0, 0, 0);
      headGrp.position.set(0, 385, 15);
      armL.rotation.set(-0.65, 0, 0.14); armL.position.set(-215, 20, 95);
      armR.rotation.set(-0.65, 0, -0.14); armR.position.set(215, 20, 95);
      handL.position.set(-240, -140, 230);
      handR.position.set(240, -140, 230);
      rig.add(torso, safetyBand, neck, headGrp, armL, armR, handL, handR);
      // Thighs forward + calves bent
      rig.add(makeLimb(70, 58, 430, pantsMat, -95, -245, 190, Math.PI / 2 - 0.1, 0, 0));
      rig.add(makeLimb(70, 58, 430, pantsMat, 95, -245, 190, Math.PI / 2 - 0.1, 0, 0));
      rig.add(makeLimb(56, 44, 390, pantsMat, -95, -260, 415, 0.25, 0, 0));
      rig.add(makeLimb(56, 44, 390, pantsMat, 95, -260, 415, 0.25, 0, 0));
    } else {
      // laying_down (injured survivor pose)
      rig.position.set(0, 175, 0);
      rig.rotation.set(-Math.PI / 2, 0, 0);
      torso.position.set(0, 0, 0);
      headGrp.position.set(0, 385, 35);
      rig.add(torso, safetyBand, neck, headGrp, armL, armR, handL, handR);
      rig.add(makeLimb(70, 48, 740, pantsMat, -95, -600, 0));
      rig.add(makeLimb(70, 48, 740, pantsMat, 95, -600, 0));
    }

    // Status beacon ring on floor
    const beaconRing = new THREE.Mesh(
      new THREE.RingGeometry(310, 390, 28),
      new THREE.MeshBasicMaterial({ color: 0xf59e0b, side: THREE.DoubleSide })
    );
    beaconRing.rotation.x = -Math.PI / 2;
    beaconRing.position.y = 14;
    grp.add(beaconRing);

    grp.position.set(spec.x * 1000, 0, spec.z * 1000);
    grp.rotation.y = spec.yaw || 0;

    return { grp, rig, beaconRing, headGrp };
  }

  global.AirMouseMissionEngine = {
    TARGET_SURVIVORS,
    MAX_MISSION_SEC,
    JOIN_M,
    MATCH_M,
    CLEAR_M,
    CRASH_M,
    MRES,
    buildNidar15x15MazeDef,
    parseMazeFromImage,
    MissionWorld,
    SlamMap,
    loopErase,
    pathLength,
    buildArticulatedSurvivor,
    dist2D,
  };
})(window);
