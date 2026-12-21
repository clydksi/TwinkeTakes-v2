/*
 * TwinkleTakes: "Face fun" filters.
 * Finds faces in the camera picture (MediaPipe face detector, run on this device) and works out
 * where the Santa hat, beard, antlers and red nose stickers go. Nothing leaves the device.
 * The detector (about 14 MB, served from this site) only loads when someone picks a face filter.
 */
(function () {
  'use strict';

  var BASE = new URL('../vendor/mediapipe/', document.currentScript.src).href;

  // Which stickers each face filter puts on every face, in drawing order.
  var PACKS = [
    { id: 'off', name: 'None', items: [] },
    { id: 'santa', name: 'Santa', items: ['hat', 'beard'] },
    { id: 'reindeer', name: 'Reindeer', items: ['antlers', 'nose'] },
    { id: 'hat', name: 'Santa hat', items: ['hat'] }
  ];
  function packById(id) {
    for (var i = 0; i < PACKS.length; i++) if (PACKS[i].id === id) return PACKS[i];
    return PACKS[0];
  }

  var detector = null, loading = null, lastStamp = 0, lastRun = 0;
  var faces = [];          // smoothed faces, keypoints as 0..1 fractions of the picture
  var MAX_FACES = 6, EVERY_MS = 60, FORGET_MS = 400;

  function load() {
    if (detector) return Promise.resolve();
    if (loading) return loading;
    loading = import(BASE + 'vision_bundle.mjs').then(function (mp) {
      return mp.FilesetResolver.forVisionTasks(BASE + 'wasm').then(function (fileset) {
        function make(delegate) {
          return mp.FaceDetector.createFromOptions(fileset, {
            baseOptions: { modelAssetPath: BASE + 'blaze_face_short_range.tflite', delegate: delegate },
            runningMode: 'VIDEO',
            minDetectionConfidence: 0.5
          });
        }
        // The GPU is faster where it works; the CPU works everywhere.
        return make('GPU').catch(function () { return make('CPU'); });
      });
    }).then(function (d) { detector = d; }, function (err) { loading = null; throw err; });
    return loading;
  }

  function ready() { return !!detector; }

  // One face: [right eye, left eye, nose tip, mouth] as {x, y} fractions.
  function fromDetection(det) {
    var k = det.keypoints || [];
    if (k.length < 4) return null;
    return { pts: [0, 1, 2, 3].map(function (i) { return { x: k[i].x, y: k[i].y }; }) };
  }

  function centre(f) { return f.pts[2]; }

  // Look for faces in the picture (a canvas). Called every frame; runs the detector a few times a second.
  function track(source, now) {
    if (!detector || !source.width || !source.height) return faces;
    if (now - lastRun < EVERY_MS) return faces;
    lastRun = now;
    var stamp = Math.max(lastStamp + 1, Math.round(now));
    lastStamp = stamp;
    var found;
    try {
      found = (detector.detectForVideo(source, stamp).detections || []).map(fromDetection).filter(Boolean);
    } catch (e) {
      return faces;
    }
    found = found.slice(0, MAX_FACES);
    // Follow each face from one look to the next and ease it along, so stickers don't jitter.
    var next = found.map(function (f) {
      var best = null, bestD = 0.15;
      faces.forEach(function (o) {
        var dd = Math.hypot(centre(o).x - centre(f).x, centre(o).y - centre(f).y);
        if (dd < bestD) { bestD = dd; best = o; }
      });
      if (best) {
        best.taken = true;
        f.pts = f.pts.map(function (p, i) {
          var q = best.pts[i];
          return { x: q.x + (p.x - q.x) * 0.6, y: q.y + (p.y - q.y) * 0.6 };
        });
        f.seed = best.seed;
      } else {
        f.seed = 1 + Math.floor(Math.random() * 1000);
      }
      f.seen = now;
      return f;
    });
    // Keep a face that just slipped out of view for a moment, so stickers don't blink.
    faces.forEach(function (o) { if (!o.taken && now - o.seen < FORGET_MS) next.push(o); });
    faces = next.map(function (f) { f.taken = false; return f; });
    return faces;
  }

  function clear() { faces = []; lastRun = 0; }

  /*
   * Stickers for the faces, in strip coordinates.
   * img: the picture's size {w, h}; r: the photo slot; the picture is drawn into the slot like
   * booth.js drawCover does (cover, centred, nudged up). flip: mirror the faces left-right, for a
   * saved photo that isn't mirrored while the preview was.
   */
  function stickersFor(packId, img, r, flip, list) {
    var pack = packById(packId);
    if (!pack.items.length || !img.w || !img.h) return [];
    var s = Math.max(r.w / img.w, r.h / img.h);
    var ox = r.x + (r.w - img.w * s) / 2, oy = r.y + (r.h - img.h * s) * 0.4;
    function at(p) { return { x: ox + (flip ? 1 - p.x : p.x) * img.w * s, y: oy + p.y * img.h * s }; }
    var out = [];
    (list || faces).forEach(function (f) {
      var e1 = at(f.pts[0]), e2 = at(f.pts[1]), nose = at(f.pts[2]), mouth = at(f.pts[3]);
      if (e1.x > e2.x) { var t = e1; e1 = e2; e2 = t; } // e1 is the eye on the left of the picture
      var dx = e2.x - e1.x, dy = e2.y - e1.y, d = Math.hypot(dx, dy);
      if (d < 4) return;
      var a = Math.atan2(dy, dx);
      var up = { x: Math.sin(a), y: -Math.cos(a) };
      var mid = { x: (e1.x + e2.x) / 2, y: (e1.y + e2.y) / 2 };
      function from(p, k) { return { x: p.x + up.x * k, y: p.y + up.y * k }; }
      pack.items.forEach(function (type) {
        var sc, pos;
        // Sizes and offsets are in eye-distances (d); the numbers in sticker units match booth.js art.
        if (type === 'hat') { sc = d / 56; pos = from(mid, 1.05 * d + 38 * sc); }           // brim on the forehead
        else if (type === 'antlers') { sc = d / 62; pos = from(mid, 1.15 * d + 64 * sc); }   // bases on top of the head
        else if (type === 'nose') { sc = d / 130; pos = nose; }
        else if (type === 'beard') {
          sc = d / 62;
          var m = { x: nose.x + (mouth.x - nose.x) * 0.55, y: nose.y + (mouth.y - nose.y) * 0.55 };
          pos = from(m, -4 * sc);                                                           // moustache under the nose
        } else return;
        out.push({ type: type, x: pos.x, y: pos.y, s: sc, rot: a, seed: f.seed || 7, auto: true });
      });
    });
    return out;
  }

  window.CWBFaces = {
    PACKS: PACKS, packById: packById,
    load: load, ready: ready, track: track, clear: clear,
    faces: function () { return faces.slice(); },
    stickersFor: stickersFor
  };
})();
