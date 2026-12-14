// Tiny road-damage detector: forward pass in plain JS. Model exported from training.
(function (root) {
  function silu(x) { return x / (1 + Math.exp(-x)); }

  function dwconv(x, C, H, W, w, b, stride) {
    var OH = Math.floor((H + 2 - 3) / stride) + 1, OW = Math.floor((W + 2 - 3) / stride) + 1;
    var out = new Float32Array(C * OH * OW);
    for (var c = 0; c < C; c++) {
      var wb = c * 9, bv = b[c];
      for (var oy = 0; oy < OH; oy++) {
        for (var ox = 0; ox < OW; ox++) {
          var iy = oy * stride - 1, ix = ox * stride - 1, s = 0;
          for (var ky = 0; ky < 3; ky++) {
            var y = iy + ky; if (y < 0 || y >= H) continue;
            var row = y * W;
            for (var kx = 0; kx < 3; kx++) {
              var xx = ix + kx; if (xx < 0 || xx >= W) continue;
              s += x[c * H * W + row + xx] * w[wb + ky * 3 + kx];
            }
          }
          out[c * OH * OW + oy * OW + ox] = silu(s + bv);
        }
      }
    }
    return { d: out, C: C, H: OH, W: OW };
  }

  function pwconv(t, O, w, b) {
    var C = t.C, H = t.H, W = t.W, N = H * W;
    var out = new Float32Array(O * N);
    for (var o = 0; o < O; o++) {
      var ob = o * N, wb = o * C, bv = b[o];
      for (var n = 0; n < N; n++) out[ob + n] = bv;
      for (var c = 0; c < C; c++) {
        var wv = w[wb + c], cb = c * N;
        for (var n2 = 0; n2 < N; n2++) out[ob + n2] += t.d[cb + n2] * wv;
      }
    }
    return { d: out, C: O, H: H, W: W };
  }

  function siluInplace(t) {
    var d = t.d;
    for (var i = 0; i < d.length; i++) d[i] = silu(d[i]);
    return t;
  }

  function head(t, h) {
    var C = t.C, N = t.H * t.W, O = h.o;
    var out = new Float32Array(O * N);
    for (var o = 0; o < O; o++) {
      var ob = o * N, wb = o * C, bv = h.b[o];
      for (var n = 0; n < N; n++) out[ob + n] = bv;
      for (var c = 0; c < C; c++) {
        var wv = h.w[wb + c], cb = c * N;
        for (var n2 = 0; n2 < N; n2++) out[ob + n2] += t.d[cb + n2] * wv;
      }
    }
    return out;
  }

  function forward(model, input) {
    var t = { d: input, C: 3, H: model.input, W: model.input };
    for (var i = 0; i < model.layers.length; i++) {
      var L = model.layers[i];
      if (L.k === 'dw') t = dwconv(t.d, t.C, t.H, t.W, L.w, L.b, L.s);
      else { t = pwconv(t, L.c, L.w, L.b); siluInplace(t); }
    }
    return { obj: head(t, model.heads.obj), cls: head(t, model.heads.cls), reg: head(t, model.heads.reg), S: t.H };
  }

  // decode + nms -> [{x1,y1,x2,y2,score,cls}] in normalized coords
  function decode(f, model, conf, clsThr) {
    var S = f.S, A = model.A, NC = model.NC, dets = [];
    function sig(x) { return 1 / (1 + Math.exp(-x)); }
    for (var a = 0; a < A; a++) {
      var aw = model.anchors[a][0], ah = model.anchors[a][1];
      for (var j = 0; j < S; j++) {
        for (var i = 0; i < S; i++) {
          var idx = a * S * S + j * S + i;
          var o = sig(f.obj[idx]);
          if (o < conf) continue;
          var best = 0, bc = -1;
          for (var c = 0; c < NC; c++) {
            var v = sig(f.cls[(a * NC + c) * S * S + j * S + i]);
            if (v > best) { best = v; bc = c; }
          }
          if (best < clsThr) continue;
          var tx = f.reg[(a * 4 + 0) * S * S + j * S + i];
          var ty = f.reg[(a * 4 + 1) * S * S + j * S + i];
          var tw = f.reg[(a * 4 + 2) * S * S + j * S + i];
          var th = f.reg[(a * 4 + 3) * S * S + j * S + i];
          tw = Math.max(-4, Math.min(4, tw)); th = Math.max(-4, Math.min(4, th));
          var cx = (i + tx) / S, cy = (j + ty) / S;
          var w = Math.exp(tw) * aw / S, h = Math.exp(th) * ah / S;
          dets.push({ x1: cx - w / 2, y1: cy - h / 2, x2: cx + w / 2, y2: cy + h / 2,
                      score: o * best, cls: bc });
        }
      }
    }
    dets.sort(function (p, q) { return q.score - p.score; });
    var keep = [], used = new Uint8Array(dets.length);
    for (var k = 0; k < dets.length; k++) {
      if (used[k]) continue;
      keep.push(dets[k]);
      if (keep.length > 60) break;
      for (var m = k + 1; m < dets.length; m++) {
        if (used[m] || dets[m].cls !== dets[k].cls) continue;
        if (iou(dets[k], dets[m]) > 0.45) used[m] = 1;
      }
    }
    return keep;
  }

  function iou(a, b) {
    var x1 = Math.max(a.x1, b.x1), y1 = Math.max(a.y1, b.y1);
    var x2 = Math.min(a.x2, b.x2), y2 = Math.min(a.y2, b.y2);
    var iw = Math.max(0, x2 - x1), ih = Math.max(0, y2 - y1);
    var inter = iw * ih;
    var ua = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter;
    return inter / (ua + 1e-9);
  }

  root.RoadDet = { forward: forward, decode: decode, iou: iou };
})(typeof window !== 'undefined' ? window : globalThis);
