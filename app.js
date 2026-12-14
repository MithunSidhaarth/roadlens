(function () {
  'use strict';
  var CLS = ['D00', 'D10', 'D20', 'D40'];
  var LABEL = { D00: 'Longitudinal crack', D10: 'Transverse crack', D20: 'Alligator crack', D40: 'Pothole' };
  var COLOR = { D00: '#7fb2ff', D10: '#6fd3a2', D20: '#f5b02e', D40: '#ff5a1f' };
  var WEIGHT = { D40: 3.0, D20: 2.2, D00: 1.2, D10: 1.2 };
  var SAMPLE = 'media/sample-drive.mp4';
  var FRAME_STEP = 0.34, CONF = 0.12, CLS_THR = 0.28, MERGE_M = 14;

  var model = null, map = null, routeLayer = null, markerLayer = null;
  var canvas = document.createElement('canvas');
  canvas.width = 256; canvas.height = 256;
  var ctx = canvas.getContext('2d', { willReadFrequently: true });

  // illustrative route for the bundled clip (RDD2022 publishes no coordinates)
  function sampleTrack(n) {
    var a = [12.93410, 77.62030], b = [12.93890, 77.62690], pts = [];
    for (var i = 0; i < n; i++) {
      var t = i / (n - 1), bow = Math.sin(t * Math.PI) * 0.00085;
      pts.push([a[0] + (b[0] - a[0]) * t + bow * 0.55, a[1] + (b[1] - a[1]) * t - bow * 0.30]);
    }
    return pts;
  }
  function haversine(p, q) {
    var R = 6371000, dLat = (q[0] - p[0]) * Math.PI / 180, dLon = (q[1] - p[1]) * Math.PI / 180;
    var la = p[0] * Math.PI / 180, lb = q[0] * Math.PI / 180;
    var h = Math.sin(dLat / 2) * Math.sin(dLat / 2) + Math.cos(la) * Math.cos(lb) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
    return 2 * R * Math.asin(Math.sqrt(h));
  }
  function trackLength(pts) { var s = 0; for (var i = 1; i < pts.length; i++) s += haversine(pts[i - 1], pts[i]); return s; }

  function frameToInput(video) {
    ctx.drawImage(video, 0, 0, 256, 256);
    var d = ctx.getImageData(0, 0, 256, 256).data;
    var n = 256 * 256, out = new Float32Array(3 * n);
    for (var i = 0; i < n; i++) {
      out[i] = (d[i * 4] / 255 - 0.45) / 0.25;
      out[n + i] = (d[i * 4 + 1] / 255 - 0.45) / 0.25;
      out[2 * n + i] = (d[i * 4 + 2] / 255 - 0.45) / 0.25;
    }
    return out;
  }

  function thumbFor(box) {
    var s = 256, pad = 8;
    var x = Math.max(0, box.x1 * s - pad), y = Math.max(0, box.y1 * s - pad);
    var w = Math.min(s - x, (box.x2 - box.x1) * s + 2 * pad), h = Math.min(s - y, (box.y2 - box.y1) * s + 2 * pad);
    if (w < 6 || h < 6) return '';
    var c = document.createElement('canvas'); c.width = 112; c.height = 68;
    var cc = c.getContext('2d');
    cc.drawImage(canvas, x, y, w, h, 0, 0, 112, 68);
    return c.toDataURL('image/jpeg', 0.62);
  }

  function seek(video, t) {
    return new Promise(function (res) {
      function on() { video.removeEventListener('seeked', on); res(); }
      video.addEventListener('seeked', on);
      video.currentTime = t;
    });
  }

  async function runClip(src, track, name) {
    show('stage-run');
    var video = document.getElementById('video');
    video.src = src;
    await new Promise(function (r) { video.onloadedmetadata = r; });
    var dur = Math.min(video.duration || 14, 60);
    var times = [];
    for (var t = 0.05; t < dur; t += FRAME_STEP) times.push(t);
    var perFrame = [];
    var uniqSeen = 0;
    var feed = document.getElementById('liveFeed'); feed.innerHTML = '';
    for (var i = 0; i < times.length; i++) {
      await seek(video, times[i]);
      var input = frameToInput(video);
      var f = RoadDet.forward(model, input);
      var dets = RoadDet.decode(f, model, CONF, CLS_THR);
      dets.slice(0,4).forEach(function(d){ d.thumb = thumbFor(d); });
      perFrame.push(dets);
      document.getElementById('progressBar').style.width = ((i + 1) / times.length * 100) + '%';
      document.getElementById('runStatus').textContent = (i + 1) + ' / ' + times.length + ' frames read';
      var total = perFrame.reduce(function (a, d) { return a + d.length; }, 0);
      document.getElementById('liveDets').textContent = total;
      if (dets.length) {
        var best = dets[0];
        var chip = document.createElement('span');
        chip.className = 'chip';
        chip.style.borderColor = COLOR[CLS[best.cls]];
        chip.textContent = CLS[best.cls] + ' ' + best.score.toFixed(2);
        feed.appendChild(chip);
        if (feed.children.length > 16) feed.removeChild(feed.firstChild);
      }
      if (i % 4 === 0) await new Promise(function (r) { setTimeout(r, 0); });
    }
    var uniq = mergeDetections(perFrame, track);
    document.getElementById('liveUniq').textContent = uniq.length;
    await new Promise(function (r) { setTimeout(r, 350); });
    renderResult(perFrame, uniq, track, name, times.length);
  }

  function mergeDetections(perFrame, track) {
    var out = [];
    perFrame.forEach(function (dets, fi) {
      var pos = track[Math.min(track.length - 1, Math.round(fi / Math.max(1, perFrame.length - 1) * (track.length - 1)))];
      dets.forEach(function (d) {
        var area = Math.max(0, (d.x2 - d.x1)) * Math.max(0, (d.y2 - d.y1));
        var found = null;
        for (var k = 0; k < out.length; k++) {
          var o = out[k];
          if (o.cls !== d.cls) continue;
          if (haversine(o.pos, pos) <= MERGE_M) { found = o; break; }
        }
        if (found) {
          found.hits++;
          if (d.score > found.score) { found.score = d.score; found.box = d; found.thumb = d.thumb; }
          found.area = Math.max(found.area, area);
        } else {
          out.push({ cls: d.cls, pos: pos, score: d.score, box: d, area: area, thumb: d.thumb, hits: 1, frame: fi });
        }
      });
    });
    return out;
  }

  function renderResult(perFrame, uniq, track, name, nFrames) {
    show('stage-result');
    var km = Math.max(0.05, trackLength(track) / 1000);
    var counts = { D00: 0, D10: 0, D20: 0, D40: 0 };
    var sev = 0;
    uniq.forEach(function (u) {
      counts[CLS[u.cls]]++;
      sev += WEIGHT[CLS[u.cls]] * (1 + Math.min(2.5, u.area * 9));
    });
    var perKm = uniq.length / km;
    var index = Math.round(100 * (1 - Math.exp(-(sev / km) / 45)));
    var meanConf = uniq.length ? uniq.reduce(function (s, u) { return s + u.score; }, 0) / uniq.length : 0;
    var weak = uniq.length === 0 || meanConf < 0.30;
    var notice = document.getElementById('notice');
    if (weak) {
      notice.hidden = false;
      document.getElementById('noticeBody').textContent = uniq.length === 0
        ? 'No defect passed the confidence threshold in ' + nFrames + ' frames. The clip may be too short, filmed too far from the road, or too dark. A longer clip at a steady speed gives the detector more to work with.'
        : 'The detector found ' + uniq.length + ' candidate defect' + (uniq.length > 1 ? 's' : '') + ' but the average confidence is only ' + meanConf.toFixed(2) + '. That is below the level where these are worth showing as findings, so they are listed below but not drawn on the map. Treat this clip as inconclusive.';
    } else {
      notice.hidden = true;
    }

    document.getElementById('routeName').textContent = name;
    document.getElementById('statUniq').textContent = uniq.length;
    document.getElementById('statKm').textContent = km.toFixed(2);
    document.getElementById('statRate').textContent = Math.round(perKm);
    document.getElementById('statFrames').textContent = nFrames;
    document.getElementById('scoreVal').textContent = weak ? '—' : index;
    var ring = document.getElementById('scoreRing');
    var deg = Math.round(index / 100 * 360);
    ring.style.background = weak ? 'var(--line)' : 'conic-gradient(' + (index > 55 ? '#ff5a1f' : index > 28 ? '#f5b02e' : '#6fd3a2') + ' ' + deg + 'deg, var(--line) ' + deg + 'deg)';
    document.getElementById('scoreLabel').textContent = weak ? 'Inconclusive' : index > 55 ? 'Heavy damage load' : index > 28 ? 'Moderate damage load' : 'Light damage load';
    var mapEl = document.getElementById('mAPval'); if (mapEl) mapEl.textContent = window.__MAP50 || '—';

    var bd = document.getElementById('breakdown'); bd.innerHTML = '';
    ['D40', 'D20', 'D00', 'D10'].forEach(function (k) {
      var row = document.createElement('div'); row.className = 'brow';
      row.innerHTML = '<span>' + LABEL[k] + '</span><span class="bar"><i style="background:' + COLOR[k] + '"></i></span><span class="mono">' + counts[k] + '</span>';
      bd.appendChild(row);
      requestAnimationFrame(function () {
        row.querySelector('i').style.width = (uniq.length ? counts[k] / uniq.length * 100 : 0) + '%';
      });
    });

    var list = document.getElementById('dets'); list.innerHTML = '';
    document.getElementById('listCount').textContent = uniq.length + ' found';
    uniq.slice().sort(function (a, b) { return b.score - a.score; }).forEach(function (u, i) {
      var el = document.createElement('div'); el.className = 'det';
      el.style.animationDelay = (i * 35) + 'ms';
      el.innerHTML = '<img class="thumb" src="' + (u.thumb || '') + '" alt=""><div class="meta"><b style="color:' + COLOR[CLS[u.cls]] + '">' + LABEL[CLS[u.cls]] + '</b><span>seen in ' + u.hits + ' frame' + (u.hits > 1 ? 's' : '') + '</span></div><span class="conf">' + u.score.toFixed(2) + '</span>';
      list.appendChild(el);
    });

    drawMap(weak ? [] : uniq, track);
    document.getElementById('stage-result').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function drawMap(uniq, track) {
    if (!map) {
      map = L.map('map', { zoomControl: false, attributionControl: true, scrollWheelZoom: true });
      L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
        attribution: '&copy; OpenStreetMap contributors', maxZoom: 19, className: 'basemap'
      }).addTo(map);
      L.control.zoom({ position: 'topright' }).addTo(map);
    }
    if (routeLayer) map.removeLayer(routeLayer);
    if (markerLayer) map.removeLayer(markerLayer);

    var segs = [];
    var nSeg = Math.max(4, Math.min(14, Math.round(track.length / 3)));
    for (var s = 0; s < nSeg; s++) {
      var a = Math.floor(s * (track.length - 1) / nSeg), b = Math.floor((s + 1) * (track.length - 1) / nSeg);
      var slice = track.slice(a, b + 1);
      var cnt = uniq.filter(function (u) {
        return haversine(u.pos, slice[0]) < 400 && slice.some(function (p) { return haversine(u.pos, p) < 60; });
      }).length;
      segs.push({ pts: slice, cnt: cnt });
    }
    routeLayer = L.layerGroup(segs.map(function (g) {
      var col = g.cnt === 0 ? '#3f6b52' : g.cnt < 3 ? '#f5b02e' : '#ff5a1f';
      return L.polyline(g.pts, { color: col, weight: g.cnt === 0 ? 5 : 8, opacity: .95, lineCap: 'round' });
    })).addTo(map);

    markerLayer = L.layerGroup(uniq.map(function (u) {
      var r = 5 + Math.min(7, Math.sqrt(Math.max(u.area, 0.002)) * 34);
      return L.circleMarker(u.pos, {
        radius: r, color: '#0b0c0b', weight: 1.5, fillColor: COLOR[CLS[u.cls]], fillOpacity: .95
      }).bindPopup('<b>' + LABEL[CLS[u.cls]] + '</b><br>confidence ' + u.score.toFixed(2) + '<br>seen in ' + u.hits + ' frame' + (u.hits > 1 ? 's' : ''));
    })).addTo(map);

    map.fitBounds(L.latLngBounds(track), { padding: [46, 46] });
    setTimeout(function () { map.invalidateSize(); }, 120);
  }

  function show(id) {
    ['stage-hero', 'stage-run', 'stage-result'].forEach(function (s) {
      var el = document.getElementById(s);
      if (el) el.hidden = (s !== id);
    });
    if (id === 'stage-hero') window.scrollTo({ top: 0, behavior: 'smooth' });
  }

  async function boot() {
    var res = await fetch('js/model.json');
    model = await res.json();
    var track = sampleTrack(43);
    document.getElementById('sampleBtn').addEventListener('click', function () {
      runClip(SAMPLE, track, 'Sample drive · RDD2022 India');
    });
    document.getElementById('againBtn').addEventListener('click', function () {
      var v = document.getElementById('video'); v.pause(); v.removeAttribute('src'); v.load();
      show('stage-hero');
    });
    var fi = document.getElementById('fileInput');
    fi.addEventListener('change', function (e) {
      var f = e.target.files && e.target.files[0]; if (!f) return;
      runClip(URL.createObjectURL(f), track, f.name.replace(/\.[^.]+$/, ''));
    });
    var dz = document.getElementById('dropzone');
    ['dragenter', 'dragover'].forEach(function (ev) { dz.addEventListener(ev, function (e) { e.preventDefault(); dz.classList.add('hot'); }); });
    ['dragleave', 'drop'].forEach(function (ev) { dz.addEventListener(ev, function (e) { e.preventDefault(); dz.classList.remove('hot'); }); });
    dz.addEventListener('drop', function (e) {
      var f = e.dataTransfer.files && e.dataTransfer.files[0]; if (!f) return;
      runClip(URL.createObjectURL(f), track, f.name.replace(/\.[^.]+$/, ''));
    });
  }
  document.addEventListener('DOMContentLoaded', boot);
})();
