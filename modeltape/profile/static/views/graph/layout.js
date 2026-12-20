/* Recursive Sugiyama-style hierarchical DAG layout for collapsible .tape scopes */

import { fmtMs, precLabel } from '../format.js';

export function visibleNodesForScope(scope, ctx) {
  if (!scope) return [];
  const ids = ctx.includeBwd ? scope.node_ids : scope.fwd_node_ids;
  return ids.map((id) => ctx.nodesById.get(id)).filter(Boolean);
}

export function scopeHasVisibleContent(scopeId, ctx) {
  const s = ctx.scopesById.get(scopeId);
  if (!s) return false;
  if (visibleNodesForScope(s, ctx).length > 0) return true;
  return (s.child_scope_ids || []).some((cid) => scopeHasVisibleContent(cid, ctx));
}

export function countVisibleOps(scopeId, ctx) {
  const s = ctx.scopesById.get(scopeId);
  if (!s) return 0;
  let total = visibleNodesForScope(s, ctx).length;
  (s.child_scope_ids || []).forEach((cid) => {
    total += countVisibleOps(cid, ctx);
  });
  return total;
}

/* Map any raw SSA uid ('n12', 'in:tokens', 'out:ce_99') -> deepest currently VISIBLE box id */
function resolveVisibleId(uid, ctx) {
  if (uid.startsWith('in:') || uid.startsWith('out:')) return uid;
  const nd = ctx.nodesByUid.get(uid);
  if (!nd) return null;
  if (!ctx.includeBwd && nd.is_backward) return null;
  const parts = nd.scope_id.split('/');
  let cur = parts[0];
  for (let i = 1; i < parts.length; i++) {
    const next = `${cur}/${parts[i]}`;
    if (!ctx.expanded.has(cur)) return `scope:${cur}`;
    cur = next;
  }
  return ctx.expanded.has(cur) ? uid : `scope:${cur}`;
}

function layoutScopeChildren(scopeId, ctx) {
  const scope = ctx.scopesById.get(scopeId);
  const items = [];

  if (scopeId === ctx.rootId) {
    ctx.inputs.forEach((inp) => {
      items.push({
        id: inp.id,
        type: 'input',
        label: inp.name,
        sub: `${inp.dtype}[${inp.shape.join(',')}]`,
        w: Math.max(128, inp.name.length * 8 + 46),
        h: 42,
        data: inp,
      });
    });
  }

  if (scope) {
    (scope.child_scope_ids || []).forEach((cid) => {
      if (!scopeHasVisibleContent(cid, ctx)) return;
      const cs = ctx.scopesById.get(cid);
      const opCount = countVisibleOps(cid, ctx);
      const sub = `${opCount} ops · ${fmtMs(ctx.includeBwd ? cs.time_ms : cs.fwd_time_ms)}`;
      if (ctx.expanded.has(cid)) {
        const inner = layoutScopeChildren(cid, ctx);
        const headerH = 34;
        const pad = 16;
        items.push({
          id: `scope:${cid}`,
          scopeId: cid,
          type: 'scope_expanded',
          label: cs.label,
          sub,
          w: Math.max(210, inner.width + pad * 2),
          h: headerH + inner.height + pad * 2,
          headerH,
          pad,
          inner,
          data: cs,
        });
      } else {
        const badgeTxt = cs.has_recompute ? '@rc' : precLabel(cs.precision);
        const badgeW = Math.max(40, badgeTxt.length * 6.5 + 12);
        items.push({
          id: `scope:${cid}`,
          scopeId: cid,
          type: 'scope_collapsed',
          label: cs.label,
          sub,
          w: Math.max(216, cs.label.length * 8.2 + badgeW + 56),
          h: 56,
          data: cs,
        });
      }
    });

    visibleNodesForScope(scope, ctx).forEach((nd) => {
      const out0 = nd.outputs?.[0];
      const shapeTxt = out0 ? `${out0.elided ? 'elided→qcache ' : ''}${out0.dtype}[${out0.shape.join(',')}]` : nd.op;
      const topFusion = nd.fusions?.[0]?.tag || '';
      const extraW = topFusion ? Math.min(96, topFusion.length * 6.2 + 18) : 0;
      items.push({
        id: nd.uid,
        type: 'op',
        label: nd.label,
        sub: shapeTxt,
        w: Math.max(186, Math.min(296, Math.max(nd.label.length * 6.6 + extraW + 24, shapeTxt.length * 6.5 + 48))),
        h: topFusion ? 54 : 48,
        data: nd,
      });
    });
  }

  if (scopeId === ctx.rootId) {
    ctx.outputs.forEach((o) => {
      items.push({
        id: o.id,
        type: 'output',
        label: `Output: ${o.name}`,
        sub: `${o.dtype}[${o.shape.join(',')}]`,
        w: 152,
        h: 42,
        data: o,
      });
    });
  }

  if (!items.length) return { items: [], width: 160, height: 60 };

  const itemIds = new Set(items.map((it) => it.id));
  const preds = new Map(items.map((it) => [it.id, new Set()]));

  function mapToLocalSibling(rawUid) {
    if (itemIds.has(rawUid)) return rawUid;
    const nd = ctx.nodesByUid.get(rawUid);
    if (!nd || (!ctx.includeBwd && nd.is_backward)) return null;
    const parts = nd.scope_id.split('/');
    let cur = parts[0];
    for (let i = 1; i < parts.length; i++) {
      cur = `${cur}/${parts[i]}`;
      if (itemIds.has(`scope:${cur}`)) return `scope:${cur}`;
    }
    return itemIds.has(nd.uid) ? nd.uid : null;
  }

  ctx.allEdges.forEach((e) => {
    if (!ctx.includeBwd && e.is_backward) return;
    const a = mapToLocalSibling(e.src);
    const b = mapToLocalSibling(e.dst);
    if (a && b && a !== b) preds.get(b).add(a);
  });

  // Longest-path topological rank assignment (with cycle guard)
  const rank = new Map();
  const orderIdx = new Map(items.map((it, i) => [it.id, i]));
  items.forEach((it) => rank.set(it.id, it.type === 'input' ? 0 : 1));
  for (let pass = 0; pass < Math.min(items.length + 2, 48); pass++) {
    let changed = false;
    for (const it of items) {
      if (it.type === 'input') continue;
      let maxP = 0;
      for (const p of preds.get(it.id)) {
        if (orderIdx.get(p) < orderIdx.get(it.id)) {
          maxP = Math.max(maxP, (rank.get(p) ?? 0) + 1);
        }
      }
      if (it.type === 'output') {
        maxP = Math.max(maxP, Math.max(...[...rank.values()], 1));
      }
      if (maxP > (rank.get(it.id) ?? 0)) {
        rank.set(it.id, maxP);
        changed = true;
      }
    }
    if (!changed) break;
  }

  const rowsMap = new Map();
  items.forEach((it) => {
    const r = rank.get(it.id) ?? 0;
    if (!rowsMap.has(r)) rowsMap.set(r, []);
    rowsMap.get(r).push(it);
  });

  const finalRows = [];
  [...rowsMap.keys()].sort((a, b) => a - b).forEach((r) => {
    const row = rowsMap.get(r);
    for (let i = 0; i < row.length; i += 4) finalRows.push(row.slice(i, i + 4));
  });

  const gapX = 24;
  const gapY = 44;
  const rowWidths = finalRows.map((row) => row.reduce((s, it) => s + it.w, 0) + gapX * Math.max(0, row.length - 1));
  const totalW = Math.max(...rowWidths, 180);

  let curY = 0;
  finalRows.forEach((row, ri) => {
    let curX = (totalW - rowWidths[ri]) / 2;
    let rowH = 0;
    row.forEach((it) => {
      it.rx = curX;
      it.ry = curY;
      curX += it.w + gapX;
      rowH = Math.max(rowH, it.h);
    });
    curY += rowH + gapY;
  });

  return { items, width: totalW, height: Math.max(60, curY - gapY) };
}

export function computeAbsoluteLayout(ctx) {
  const rootLay = layoutScopeChildren(ctx.rootId, ctx);
  const flatBoxes = [];
  const boxById = new Map();

  function walk(lay, ox, oy, depth) {
    lay.items.forEach((it) => {
      const ax = ox + it.rx;
      const ay = oy + it.ry;
      const box = { ...it, x: ax, y: ay, depth };
      flatBoxes.push(box);
      boxById.set(box.id, box);
      if (it.inner) walk(it.inner, ax + it.pad, ay + it.headerH + it.pad, depth + 1);
    });
  }
  walk(rootLay, 28, 28, 0);

  const edgeMap = new Map();
  ctx.allEdges.forEach((e) => {
    if (!ctx.includeBwd && e.is_backward) return;
    const srcVis = resolveVisibleId(e.src, ctx);
    const dstVis = resolveVisibleId(e.dst, ctx);
    if (!srcVis || !dstVis || srcVis === dstVis) return;
    if (!boxById.has(srcVis) || !boxById.has(dstVis)) return;
    const key = `${srcVis}->${dstVis}`;
    if (!edgeMap.has(key)) {
      edgeMap.set(key, {
        src: srcVis,
        dst: dstVis,
        label: e.label,
        nbytes: e.nbytes || 0,
        count: 1,
        is_backward: e.is_backward,
        edge_kind: e.edge_kind || 'dram',
        transport: e.transport || e.dtype || '',
      });
    } else {
      const ex = edgeMap.get(key);
      ex.count += 1;
      if (e.edge_kind === 'qcache' || e.edge_kind === 'inplace') {
        ex.edge_kind = e.edge_kind;
        ex.transport = e.transport || ex.transport;
      }
      if ((e.nbytes || 0) > ex.nbytes) {
        ex.nbytes = e.nbytes;
        ex.label = e.label;
      }
    }
  });

  return {
    width: rootLay.width + 56,
    height: rootLay.height + 56,
    boxes: flatBoxes,
    boxById,
    edges: [...edgeMap.values()],
  };
}
