/**
 * Pixel-level acceptance tests for the multi-layer compositing / floating
 * selection / history contract (task acceptance A1, A2, A3, A6).
 *
 * Runs the REAL TypeScript engine through the dependency-free pixel canvas
 * shim in tests/helpers/pixel-canvas.mjs — no native canvas or browser needed.
 */

import { test, describe, before, after } from 'node:test';
import assert from 'node:assert/strict';

import {
  getHarness,
  buildFixture,
  performFloatingMove,
  readScreenPixels,
  readExportPixels,
  screenExportDiff,
  canonicalHash,
  runEditRound,
} from './helpers/edit-scenario.mjs';
import {
  countPixelDiffs,
  referenceComposite,
  rgbaHash,
} from './helpers/pixel-canvas.mjs';

let harness;
const engines = new Set();

function track(engine) {
  engines.add(engine);
  return engine;
}

after(() => {
  for (const engine of engines) {
    try {
      engine.dispose();
    } catch {
      // teardown best-effort
    }
  }
  engines.clear();
});

describe('A1/A2 canonical compositing parity (preview == export)', () => {
  before(async () => {
    harness = await getHarness();
  });

  test('floating move pixels match between stacked screen and canonical export at every style stage', () => {
    const engine = track(buildFixture(harness, { size: 48 }));
    const select = performFloatingMove(engine);

    const checkpoints = [
      ['floating-default', () => {}],
      ['mid-hidden', () => {
        engine.layers[1].visible = false;
        engine.render();
      }],
      ['mid-visible-opacity', () => {
        const mid = engine.layers[1];
        mid.visible = true;
        mid.opacity = 0.4;
        mid.blendMode = 'screen';
        mid.markDirty();
        engine.render();
      }],
      ['owner-top-styled', () => {
        const top = engine.layers[2];
        top.opacity = 0.55;
        top.blendMode = 'multiply';
        top.markDirty();
        engine.render();
      }],
      ['all-restored', () => {
        const mid = engine.layers[1];
        const top = engine.layers[2];
        mid.opacity = 0.75;
        mid.blendMode = 'multiply';
        top.opacity = 1;
        top.blendMode = 'source-over';
        mid.markDirty();
        top.markDirty();
        engine.render();
      }],
    ];

    for (const [name, apply] of checkpoints) {
      apply();
      const diff = screenExportDiff(engine);
      assert.equal(diff.count, 0, `${name}: screen vs export must be pixel-identical (${JSON.stringify(diff.first)})`);

      // Independent reference fold must agree with the engine's canonical output.
      const exp = readExportPixels(engine);
      const ref = referenceComposite(engine.layers, {
        floating: select.getFloatingOverlay(),
        width: engine.width,
        height: engine.height,
      });
      const refDiff = countPixelDiffs(exp, ref);
      assert.equal(refDiff.count, 0, `${name}: engine composite must match independent reference (${JSON.stringify(refDiff.first)})`);
    }
  });

  test('every visibility / opacity / blend-mode combination keeps preview and export identical', () => {
    const engine = track(buildFixture(harness, { size: 40, richStyles: false }));
    performFloatingMove(engine);
    const mid = engine.layers[1];
    const top = engine.layers[2];
    const modes = [
      'source-over', 'multiply', 'screen', 'overlay', 'darken', 'lighten',
      'color-dodge', 'color-burn', 'hard-light', 'soft-light', 'difference', 'exclusion',
    ];

    for (const visible of [true, false]) {
      mid.visible = visible;
      for (const opacity of [0, 0.25, 0.5, 0.75, 1]) {
        mid.opacity = opacity;
        for (const mode of modes) {
          mid.blendMode = mode;
          mid.markDirty();
          engine.render();
          const diff = screenExportDiff(engine);
          assert.equal(
            diff.count,
            0,
            `mid visible=${visible} opacity=${opacity} mode=${mode}: parity violation ${diff.count} at ${JSON.stringify(diff.first)}`
          );
        }
      }
    }

    // The floating owner itself participating with non-default style must not
    // change the top-pass identity semantics between preview and export.
    for (const opacity of [0, 0.35, 0.7, 1]) {
      top.opacity = opacity;
      for (const mode of ['source-over', 'multiply', 'screen', 'overlay', 'difference']) {
        top.blendMode = mode;
        top.markDirty();
        engine.render();
        const diff = screenExportDiff(engine);
        assert.equal(diff.count, 0, `top opacity=${opacity} mode=${mode}: parity violation ${diff.count}`);
      }
    }
  });

  test('reordering layers while a floating move is live keeps preview/export parity and owner identity', () => {
    const engine = track(buildFixture(harness, { size: 48 }));
    const select = engine.getTool('select');
    performFloatingMove(engine);
    const ownerId = select.floatingSourceId;
    assert.ok(ownerId, 'floating tracks its owner layer id');

    // Move the floating owner (Top, index 2) all the way to the bottom.
    engine.moveLayer(2, 0);
    assert.equal(engine.layers[0].id, ownerId);
    assert.equal(select.floatingSourceId, ownerId, 'ownership survives layer reorder');
    engine.render();
    const diff = screenExportDiff(engine);
    assert.equal(diff.count, 0, 'parity holds after reorder with live floating');

    // Committing after the reorder returns pixels to the (now bottom) owner,
    // and the canonical composite stays self-consistent.
    select.commitFloating(engine);
    assert.equal(select.hasFloatingSelection(), false);
    assert.equal(countPixelDiffs(readScreenPixels(engine), readExportPixels(engine)).count, 0);
    assert.doesNotThrow(() => engine.getCompositeCanvas());
  });

  test('hidden layers never contribute; parity holds even when the floating owner is hidden', () => {
    const engine = track(buildFixture(harness, { size: 40 }));
    performFloatingMove(engine);
    const px = (img, x, y) => {
      const i = (y * img.width + x) * 4;
      return [img.data[i], img.data[i + 1], img.data[i + 2], img.data[i + 3]];
    };

    // Pixel (5,5) is inside the green Mid rect but outside the red Top rect:
    // it carries Mid's multiply/.75 contribution while Mid is visible.
    const beforeHide = readExportPixels(engine);
    assert.notDeepEqual(px(beforeHide, 5, 5), [255, 255, 255, 255], 'Mid contribution present before hiding');

    // Hide the non-owner Mid layer: its contribution must disappear in BOTH
    // screen and export and the pixel returns to the white Background.
    engine.layers[1].visible = false;
    engine.render();
    let screen = readScreenPixels(engine);
    let exp = readExportPixels(engine);
    assert.equal(countPixelDiffs(screen, exp).count, 0);
    assert.deepEqual(px(exp, 5, 5), [255, 255, 255, 255], 'hidden Mid excluded from composite');
    assert.deepEqual(px(screen, 5, 5), [255, 255, 255, 255], 'hidden Mid excluded from preview');

    // Hiding the floating OWNER does not desync preview from export: the live
    // floating is the same top transient pass on both paths (the overlay keeps
    // painting it, exactly as the shipped two-canvas UI does).
    engine.layers[2].visible = false;
    engine.render();
    screen = readScreenPixels(engine);
    exp = readExportPixels(engine);
    assert.equal(countPixelDiffs(screen, exp).count, 0, 'preview/export stay identical with hidden floating owner');
    const floatPx = px(exp, 20, 18);
    assert.deepEqual(floatPx, [239, 68, 68, 255], 'floating top pass still renders its own opaque pixels');
  });
});

describe('A1 merge down / flatten preserve the moved selection pixels', () => {
  before(async () => {
    harness = await getHarness();
  });

  /** Simple all-opaque / normal stack where the merge pair fold is associative. */
  function buildMergeFixture() {
    const engine = track(new harness.CanvasEngine(harness.env.makeContainer(300, 300), 40, 40));
    engine.zoom = 1;
    engine.panX = 0;
    engine.panY = 0;

    const bg = engine.layers[0];
    bg.fill('#FFFFFF');

    const lower = engine.addLayer('Lower');
    lower.ctx.fillStyle = '#1D4ED8';
    lower.ctx.fillRect(6, 6, 20, 16);

    const upper = engine.addLayer('Upper');
    upper.ctx.fillStyle = '#EF4444';
    upper.ctx.fillRect(10, 10, 16, 16);

    engine.activeLayerIndex = 2;
    engine.history.clear();
    engine.commitHistory();
    engine.setTool('select');
    return engine;
  }

  const MOVE = {
    rect: { x: 12, y: 12, width: 8, height: 8 },
    down: { x: 14, y: 14 },
    path: [
      { dx: 1, dy: 0 }, { dx: 2, dy: 1 }, { dx: 3, dy: 1 },
      { dx: 4, dy: 2 }, { dx: 5, dy: 3 },
    ],
  };
  // Final floating origin: (12,12) + (5,3) = (17,15).

  test('mergeDown with a live floating selection yields the same pixels as the pre-merge preview', () => {
    const engine = buildMergeFixture();
    const select = performFloatingMove(engine, MOVE);
    assert.ok(select.hasFloatingSelection());

    const before = readExportPixels(engine);
    assert.equal(countPixelDiffs(readScreenPixels(engine), before).count, 0);

    engine.mergeDown(); // active index is the Upper layer (2)

    assert.equal(engine.layers.length, 2, 'merge removes exactly one layer');
    assert.equal(engine.activeLayerIndex, 1);
    assert.equal(select.hasFloatingSelection(), false, 'floating is absorbed by the merge');

    const after = readExportPixels(engine);
    const diff = countPixelDiffs(after, before);
    assert.equal(diff.count, 0, `merged pixels must equal pre-merge preview (${JSON.stringify(diff.first)})`);

    // Post-merge screen and export stay consistent.
    assert.equal(countPixelDiffs(readScreenPixels(engine), after).count, 0);

    // The moved red block is at the destination, the lift origin is healed by
    // the merge bake (the Upper raw canvas carried the hole; baking the
    // floating at the destination and merging onto Lower preserves the exact
    // preview image).
    const px = (img, x, y) => {
      const i = (y * img.width + x) * 4;
      return [img.data[i], img.data[i + 1], img.data[i + 2], img.data[i + 3]];
    };
    assert.deepEqual(px(after, 20, 18), [239, 68, 68, 255], 'moved selection pixels at destination');
  });

  test('flatten with a live floating selection bakes the canonical preview and clears the transient', () => {
    const engine = buildMergeFixture();
    const select = performFloatingMove(engine, MOVE);

    const before = readExportPixels(engine);
    const beforeHash = rgbaHash(before);

    engine.flatten();

    assert.equal(engine.layers.length, 1);
    assert.equal(engine.layers[0].name, 'Background');
    assert.equal(select.hasFloatingSelection(), false, 'flatten discards the floating transient');
    assert.equal(select.selection, null, 'flatten clears the marquee');

    const after = readExportPixels(engine);
    assert.equal(rgbaHash(after), beforeHash, 'flattened pixels equal the canonical preview including the move');
    assert.equal(countPixelDiffs(readScreenPixels(engine), after).count, 0, 'post-flatten screen == export');
  });

  test('mergeDown without a floating selection still matches the direct layer composite', () => {
    const engine = buildMergeFixture();
    // Paint a marquee but do not lift/move: no floating.
    const select = engine.getTool('select');
    select.selectRegion(engine, { x: 12, y: 12, width: 8, height: 8 });
    assert.equal(select.hasFloatingSelection(), false);

    const before = readExportPixels(engine);
    engine.mergeDown(2);
    const after = readExportPixels(engine);
    assert.equal(countPixelDiffs(after, before).count, 0);
  });
});

describe('A3 floating selection lifecycle: commit / discard / cancel / undo', () => {
  before(async () => {
    harness = await getHarness();
  });

  test('switching tools commits the move with identical pixels and one undo restores the pre-move tip', () => {
    const engine = track(buildFixture(harness, { size: 48, richStyles: false }));
    const baselineHash = canonicalHash(engine);

    const select = performFloatingMove(engine);
    const movedScreen = readScreenPixels(engine);
    const movedHash = rgbaHash(movedScreen);
    assert.notEqual(movedHash, baselineHash, 'the move must change pixels');

    // Switching to the brush tool deactivates SelectionTool -> deselect -> commit.
    engine.setTool('brush');

    assert.equal(select.hasFloatingSelection(), false);
    assert.equal(engine.getActiveSelection(), null);
    const overlayAlpha = engine.overlayCanvas._pixels;
    let overlayNonZero = 0;
    for (let i = 3; i < overlayAlpha.length; i += 4) if (overlayAlpha[i] !== 0) overlayNonZero++;
    assert.equal(overlayNonZero, 0, 'overlay must be cleared after commit (no residue)');

    const committed = readExportPixels(engine);
    assert.equal(countPixelDiffs(committed, movedScreen).count, 0, 'commit must preserve the exact preview pixels');

    // One undo removes the commit and restores the fixture baseline.
    assert.equal(engine.history.canUndo(), true);
    engine.undo();
    assert.equal(canonicalHash(engine), baselineHash, 'undo after tool-switch commit restores pre-move pixels');

    // Redo reapplies the committed move exactly.
    engine.redo();
    assert.equal(canonicalHash(engine), movedHash, 'redo restores the committed move pixels');
  });

  test('cancelFloating restores lifted pixels to the original position with no loss or hole', () => {
    const engine = track(buildFixture(harness, { size: 48, richStyles: false }));
    const top = engine.layers[2];
    const beforeTop = new Uint8ClampedArray(top.canvas._pixels);
    const baselineHash = canonicalHash(engine);

    const select = performFloatingMove(engine);
    assert.ok(select.hasFloatingSelection());

    select.cancelFloating(engine);

    assert.equal(select.hasFloatingSelection(), false);
    assert.equal(select.selection, null);
    assert.equal(countPixelDiffs({ width: top.canvas.width, height: top.canvas.height, data: top.canvas._pixels }, {
      width: top.canvas.width,
      height: top.canvas.height,
      data: beforeTop,
    }).count, 0, 'owner layer pixels restored exactly after hard cancel');

    engine.render();
    assert.equal(canonicalHash(engine), baselineHash, 'document composite returns to baseline after cancel');
  });

  test('Escape key on the window runs the deselect-commit path and leaves no floating residue', () => {
    const engine = track(buildFixture(harness, { size: 48 }));
    const select = engine.getTool('select');
    performFloatingMove(engine);
    const movedScreen = readScreenPixels(engine);

    let prevented = false;
    harness.env.window.dispatch('keydown', {
      key: 'Escape',
      code: 'Escape',
      target: harness.env.document.body,
      preventDefault() {
        prevented = true;
      },
    });

    assert.equal(prevented, true, 'engine handles Escape');
    assert.equal(select.hasFloatingSelection(), false, 'Escape commits/dismisses the floating');
    assert.equal(countPixelDiffs(readExportPixels(engine), movedScreen).count, 0, 'Escape commit preserves preview pixels');
  });

  test('deleting the floating owner layer drops the transient and undo restores the layer', () => {
    const engine = track(buildFixture(harness, { size: 48 }));
    const select = engine.getTool('select');
    performFloatingMove(engine);
    assert.equal(engine.layers.length, 3);

    engine.deleteLayer(2); // active Top owns the floating
    assert.equal(engine.layers.length, 2);
    assert.equal(select.hasFloatingSelection(), false, 'floating owned by deleted layer is dropped');
    assert.doesNotThrow(() => engine.getCompositeCanvas());

    assert.equal(engine.history.canUndo(), true);
    engine.undo();
    assert.equal(engine.layers.length, 3, 'undo restores the deleted owner layer');
    assert.equal(select.hasFloatingSelection(), false);
    assert.doesNotThrow(() => engine.getCompositeCanvas());
  });

  test('undo while a floating move is live cancels the move and keeps the history index stable', () => {
    const engine = track(buildFixture(harness, { size: 48, richStyles: false }));
    const baselineHash = canonicalHash(engine);
    const indexBefore = engine.history.currentIndex;

    const select = performFloatingMove(engine);
    assert.ok(select.hasFloatingSelection());

    engine.undo(); // special branch: cancel pending move + re-apply current tip

    assert.equal(select.hasFloatingSelection(), false);
    assert.equal(engine.history.currentIndex, indexBefore, 'pending-move cancel must not consume a history step');
    assert.equal(canonicalHash(engine), baselineHash);

    // A subsequent undo walks real committed history (the fixture baseline is
    // the only entry here, so canUndo is false after the clear+commit baseline).
    assert.equal(engine.history.canUndo(), false);
  });

  test('redo after an undo chain never pushes a stray history entry or corrupts the chain', () => {
    const engine = track(buildFixture(harness, { size: 48 }));
    // Produce several committed edits.
    const added = engine.addLayer('Extra');
    added.ctx.fillStyle = '#0EA5E9';
    added.ctx.fillRect(0, 0, 10, 10);
    engine.commitHistory();
    engine.layers[1].opacity = 0.4;
    engine.layers[1].markDirty();
    engine.render();
    engine.commitHistory();

    const tipHash = canonicalHash(engine);
    const tipIndex = engine.history.currentIndex;
    const tipLength = engine.history.history.length;

    while (engine.history.canUndo()) engine.undo();
    while (engine.history.canRedo()) engine.redo();

    assert.equal(engine.history.currentIndex, tipIndex);
    assert.equal(engine.history.history.length, tipLength, 'redo must not add history states');
    assert.equal(canonicalHash(engine), tipHash);
  });

  test('cut of a live floating captures its pixels and paste restores a parity-clean floater', () => {
    const engine = track(buildFixture(harness, { size: 48, richStyles: false }));
    const SelectionTool = harness.SelectionTool;
    const select = engine.getTool('select');
    performFloatingMove(engine);
    assert.ok(select.hasFloatingSelection());

    select.cut(engine);
    assert.equal(select.hasFloatingSelection(), false);
    assert.equal(select.selection, null);
    assert.ok(SelectionTool.clipboardData, 'cut stores ImageData on the internal clipboard');
    assert.equal(SelectionTool.clipboardData.width, 8);
    assert.equal(SelectionTool.clipboardData.height, 8);
    // The lifted/moved block is the opaque red Top color.
    const clip = SelectionTool.clipboardData.data;
    assert.deepEqual([clip[0], clip[1], clip[2], clip[3]], [239, 68, 68, 255]);

    // Paste back as a new floating selection on the same layer.
    select.paste(engine);
    assert.ok(select.hasFloatingSelection(), 'paste creates a live floating selection');
    const diff = screenExportDiff(engine);
    assert.equal(diff.count, 0, 'pasted floating keeps screen/export parity');
    assert.equal(select.selection.width, 8);
    assert.equal(select.selection.height, 8);
  });

  test('setDocumentState replaces the stack and discards any stale floating transient', () => {
    const engine = track(buildFixture(harness, { size: 48 }));
    const select = engine.getTool('select');
    performFloatingMove(engine);
    assert.ok(select.hasFloatingSelection());

    const Layer = harness.Layer;
    const fresh = new Layer(32, 32, 'Fresh');
    fresh.fill('#000000');
    engine.setDocumentState(32, 32, [fresh]);

    assert.equal(engine.width, 32);
    assert.equal(engine.height, 32);
    assert.equal(engine.layers.length, 1);
    assert.equal(select.hasFloatingSelection(), false, 'stale floating dropped with old document');
    assert.equal(select.selection, null);
    const comp = readExportPixels(engine);
    assert.equal(comp.width, 32);
    assert.equal(comp.height, 32);
    // The replacement layer is opaque black; no stale red floating pixels.
    assert.deepEqual([comp.data[0], comp.data[1], comp.data[2], comp.data[3]], [0, 0, 0, 255]);
  });
});

describe('A6 repeated identical rounds are pixel-deterministic and parity-clean', () => {
  before(async () => {
    harness = await getHarness();
  });

  test('two fresh rounds of the same edit script produce identical final pixels with no parity violations', async () => {
    const r0 = await runEditRound(0, { size: 48, moveSteps: 40, timingRepeats: 7 });
    const r1 = await runEditRound(1, { size: 48, moveSteps: 40, timingRepeats: 7 });

    assert.deepEqual(
      r0.violations,
      [],
      `round 0 parity violations: ${JSON.stringify(r0.violations.slice(0, 3))}`
    );
    assert.deepEqual(
      r1.violations,
      [],
      `round 1 parity violations: ${JSON.stringify(r1.violations.slice(0, 3))}`
    );
    assert.equal(r1.hash, r0.hash, 'identical edit scripts must converge to identical pixels');
    assert.equal(
      countPixelDiffs({ width: r0.width, height: r0.height, data: r0.finalData }, {
        width: r1.width,
        height: r1.height,
        data: r1.finalData,
      }).count,
      0,
      'final RGBA buffers must be byte-identical across rounds'
    );
  });
});
