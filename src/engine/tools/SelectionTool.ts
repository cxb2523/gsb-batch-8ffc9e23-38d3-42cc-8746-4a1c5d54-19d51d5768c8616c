/**
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import { BaseTool, type Point } from './BaseTool.ts';
import type { CanvasEngine } from '../CanvasEngine.ts';
import type { Layer } from '../Layer.ts';

export interface SelectionRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export class SelectionTool extends BaseTool {
  public selection: SelectionRect | null = null;
  private isSelecting = false;
  private isMoving = false;
  private startPt: Point | null = null;
  private moveStartPt: Point | null = null;
  private floatingCanvas: HTMLCanvasElement | null = null;
  private floatingPos: Point | null = null;
  // Origin the floating pixels were lifted from. `floatingPos` tracks the
  // current (mutable) position while dragging; the origin is needed so a hard
  // cancel can restore the lifted pixels instead of leaving a hole.
  private floatingOrigin: Point | null = null;
  // True when the floating image was lifted out of an existing layer (the
  // layer already has a hole at floatingOrigin). Pasted floaters never
  // modified any layer and must be dropped on cancel, not painted back.
  private floatingLifted = false;
  // Id of the Layer that owns the floating pixels (lift source or paste
  // target). The floating pass is a top compositor pass, but commit/cancel
  // must return the pixels to THIS layer even if the active index changed.
  public floatingSourceId: string | null = null;
  private animFrameId: number | null = null;
  private dashOffset = 0;
  private activeEngine: CanvasEngine | null = null;
  public static clipboardData: ImageData | null = null;
  public static internalClipboardActive = false;

  private static writeImageDataToSystemClipboard(imgData: ImageData): void {
    try {
      if (
        typeof navigator === 'undefined' ||
        !navigator.clipboard?.write ||
        typeof ClipboardItem === 'undefined' ||
        typeof document === 'undefined'
      ) {
        return;
      }
      const temp = document.createElement('canvas');
      temp.width = imgData.width;
      temp.height = imgData.height;
      const ctx = temp.getContext('2d');
      if (!ctx) return;
      ctx.putImageData(imgData, 0, 0);
      temp.toBlob((blob) => {
        if (!blob) return;
        void navigator.clipboard
          .write([new ClipboardItem({ 'image/png': blob })])
          .catch(() => {
            // Host iframe may restrict clipboard-write; internal clipboard still works
          });
      }, 'image/png');
    } catch {
      // Best-effort system clipboard sync
    }
  }

  constructor() {
    super('select', 'Selection & Cut', 'crosshair');
  }

  onPointerDown(engine: CanvasEngine, pt: Point): void {
    const layer = this.getWritableActiveLayer(engine);
    if (!layer) return;

    this.activeEngine = engine;

    // Check if clicked inside existing selection to move it
    if (this.selection && this.isPointInside(pt, this.selection)) {
      this.isMoving = true;
      this.moveStartPt = pt;

      // If we don't have a floating canvas yet, lift the pixels from active layer
      if (!this.floatingCanvas) {
        this.liftSelection(layer);
        engine.render();
      }
      return;
    }

    // Otherwise, if we were moving a floating selection, commit it before starting new selection
    if (this.floatingCanvas) {
      this.commitFloating(engine);
    }

    // Start new selection marquee
    this.isSelecting = true;
    this.startPt = pt;
    this.selection = {
      x: Math.round(pt.x),
      y: Math.round(pt.y),
      width: 0,
      height: 0
    };
    this.stopMarchingAnts();
    engine.renderOverlay();
  }

  onPointerMove(engine: CanvasEngine, pt: Point): void {
    this.activeEngine = engine;

    if (this.isSelecting && this.startPt) {
      const x = Math.min(this.startPt.x, pt.x);
      const y = Math.min(this.startPt.y, pt.y);
      const width = Math.abs(pt.x - this.startPt.x);
      const height = Math.abs(pt.y - this.startPt.y);

      this.selection = {
        x: Math.round(x),
        y: Math.round(y),
        width: Math.round(width),
        height: Math.round(height)
      };
      if (this.selection.width >= 2 && this.selection.height >= 2) {
        this.startMarchingAnts(engine);
      } else {
        this.stopMarchingAnts();
      }
      engine.renderOverlay();
    } else if (this.isMoving && this.moveStartPt && this.selection && this.floatingPos) {
      const layer = this.getWritableActiveLayer(engine);
      if (!layer) {
        this.isMoving = false;
        this.moveStartPt = null;
        return;
      }

      const dx = pt.x - this.moveStartPt.x;
      const dy = pt.y - this.moveStartPt.y;

      this.selection.x = Math.round(this.floatingPos.x + dx);
      this.selection.y = Math.round(this.floatingPos.y + dy);
      engine.renderOverlay();
    }
  }

  onPointerUp(engine: CanvasEngine): void {
    this.activeEngine = engine;

    if (this.isSelecting) {
      this.isSelecting = false;
      this.startPt = null;
      if (!this.selection || this.selection.width < 2 || this.selection.height < 2) {
        this.selection = null;
        this.stopMarchingAnts();
      } else {
        this.startMarchingAnts(engine);
      }
      engine.notifySelectionChange(this.selection);
      engine.renderOverlay();
    } else if (this.isMoving) {
      this.isMoving = false;
      if (this.selection) {
        this.floatingPos = { x: this.selection.x, y: this.selection.y };
      }
      this.moveStartPt = null;
      engine.notifySelectionChange(this.selection);
      engine.renderOverlay();
    }
  }

  private isPointInside(pt: Point, rect: SelectionRect): boolean {
    return (
      pt.x >= rect.x &&
      pt.x <= rect.x + rect.width &&
      pt.y >= rect.y &&
      pt.y <= rect.y + rect.height
    );
  }

  private startMarchingAnts(engine: CanvasEngine): void {
    this.activeEngine = engine;
    if (this.animFrameId !== null || typeof requestAnimationFrame === 'undefined') {
      return;
    }

    const tick = () => {
      if (!this.selection || this.selection.width <= 0 || this.selection.height <= 0) {
        this.animFrameId = null;
        return;
      }
      this.dashOffset = (this.dashOffset + 0.5) % 8;
      if (this.activeEngine && this.activeEngine.activeTool === this) {
        this.activeEngine.renderOverlay();
      }
      this.animFrameId = requestAnimationFrame(tick);
    };

    this.animFrameId = requestAnimationFrame(tick);
  }

  private stopMarchingAnts(): void {
    if (this.animFrameId !== null && typeof cancelAnimationFrame !== 'undefined') {
      cancelAnimationFrame(this.animFrameId);
    }
    this.animFrameId = null;
  }

  private liftSelection(layer: Layer): void {
    if (!this.selection || this.selection.width <= 0 || this.selection.height <= 0) return;

    this.floatingCanvas = document.createElement('canvas');
    this.floatingCanvas.width = this.selection.width;
    this.floatingCanvas.height = this.selection.height;
    const fCtx = this.floatingCanvas.getContext('2d');
    if (!fCtx) {
      throw new Error('Failed to create 2D rendering context for floating selection canvas.');
    }

    // Copy selected pixels to floating canvas
    fCtx.drawImage(
      layer.canvas,
      this.selection.x, this.selection.y, this.selection.width, this.selection.height,
      0, 0, this.selection.width, this.selection.height
    );

    // Clear pixels from layer
    layer.ctx.save();
    layer.ctx.clearRect(this.selection.x, this.selection.y, this.selection.width, this.selection.height);
    layer.ctx.restore();
    layer.markDirty();

    this.floatingPos = { x: this.selection.x, y: this.selection.y };
    this.floatingOrigin = { x: this.selection.x, y: this.selection.y };
    this.floatingLifted = true;
    this.floatingSourceId = layer.id;
  }

  /**
   * Resolve the layer that owns the in-flight floating pixels. Ownership is
   * tracked by layer id so moving the active-layer selection while the
   * floating is live never commits onto the wrong layer. When the owner has
   * been removed the caller decides whether to drop the transient.
   */
  public resolveFloatingOwner(engine: CanvasEngine, allowActiveFallback = true): Layer | null {
    if (this.floatingSourceId) {
      const owned = engine.layers.find((layer) => layer.id === this.floatingSourceId);
      if (owned) return owned;
      if (!allowActiveFallback) return null;
    }
    return engine.getActiveLayer();
  }

  /** Release only the floating image references (marquee rectangle may stay). */
  private clearFloatingImage(): void {
    this.floatingCanvas = null;
    this.floatingPos = null;
    this.floatingOrigin = null;
    this.floatingLifted = false;
    this.floatingSourceId = null;
    this.isMoving = false;
    this.moveStartPt = null;
  }

  public commitFloating(engine: CanvasEngine): void {
    if (!this.floatingCanvas || !this.selection) return;

    const layer = this.resolveFloatingOwner(engine);
    if (!layer) {
      // No home for the floating pixels (owner layer was removed through a
      // path that did not reconcile the selection): drop the transient so it
      // cannot be redrawn over a detached/unknown layer.
      this.cancelFloating(engine);
      return;
    }

    const x = Math.round(this.selection.x);
    const y = Math.round(this.selection.y);

    // Bake the floating pixels back into their owner layer at the current
    // integer position with plain source-over. While floating, the canonical
    // preview draws the same pixels as a top identity pass; after commit they
    // become ordinary owner-layer pixels and participate in that layer's own
    // opacity/blend on every later composite.
    layer.ctx.save();
    layer.ctx.globalAlpha = 1;
    layer.ctx.globalCompositeOperation = 'source-over';
    layer.ctx.drawImage(this.floatingCanvas, x, y);
    layer.ctx.restore();
    layer.markDirty();

    this.clearFloatingImage();

    engine.render();
    engine.commitHistory();
  }

  public cut(engine: CanvasEngine): void {
    if (!this.selection || this.selection.width <= 0 || this.selection.height <= 0) return;

    if (this.floatingCanvas) {
      // Cutting a live floating removes the transient pixels; the lifted hole
      // already exists in the owner layer, so no active-layer writability
      // check is required (the floating may be owned by a non-active layer).
      const fCtx = this.floatingCanvas.getContext('2d');
      if (!fCtx) {
        throw new Error('Failed to obtain 2D context from floating selection canvas during cut.');
      }
      SelectionTool.clipboardData = fCtx.getImageData(
        0, 0, this.floatingCanvas.width, this.floatingCanvas.height
      );
      this.clearFloatingImage();
    } else {
      const layer = this.getWritableActiveLayer(engine);
      if (!layer) return;
      const imgData = layer.ctx.getImageData(
        this.selection.x, this.selection.y, this.selection.width, this.selection.height
      );
      SelectionTool.clipboardData = imgData;
      layer.ctx.clearRect(this.selection.x, this.selection.y, this.selection.width, this.selection.height);
      layer.markDirty();
    }
    SelectionTool.internalClipboardActive = true;
    if (SelectionTool.clipboardData) {
      SelectionTool.writeImageDataToSystemClipboard(SelectionTool.clipboardData);
    }

    this.selection = null;
    this.isSelecting = false;
    this.isMoving = false;
    this.startPt = null;
    this.moveStartPt = null;
    this.stopMarchingAnts();
    engine.notifySelectionChange(null);

    engine.overlayCtx.clearRect(0, 0, engine.width, engine.height);
    engine.render();
    engine.commitHistory();
  }

  public copy(engine: CanvasEngine): void {
    const layer = engine.getActiveLayer();
    if (!layer || !this.selection || this.selection.width <= 0 || this.selection.height <= 0) return;

    if (this.floatingCanvas) {
      const fCtx = this.floatingCanvas.getContext('2d');
      if (!fCtx) {
        throw new Error('Failed to obtain 2D context from floating selection canvas during copy.');
      }
      SelectionTool.clipboardData = fCtx.getImageData(0, 0, this.floatingCanvas.width, this.floatingCanvas.height);
    } else {
      SelectionTool.clipboardData = layer.ctx.getImageData(
        this.selection.x, this.selection.y, this.selection.width, this.selection.height
      );
    }
    SelectionTool.internalClipboardActive = true;
    if (SelectionTool.clipboardData) {
      SelectionTool.writeImageDataToSystemClipboard(SelectionTool.clipboardData);
    }
  }

  public getFloatingOverlay(): { canvas: HTMLCanvasElement; x: number; y: number } | null {
    if (!this.floatingCanvas || !this.selection) return null;
    return {
      canvas: this.floatingCanvas,
      x: this.selection.x,
      y: this.selection.y,
    };
  }

  public selectRegion(engine: CanvasEngine, rect: SelectionRect): void {
    if (this.floatingCanvas) {
      this.commitFloating(engine);
    }
    this.activeEngine = engine;
    this.isSelecting = false;
    this.isMoving = false;
    this.startPt = null;
    this.moveStartPt = null;
    this.selection = {
      x: Math.round(rect.x),
      y: Math.round(rect.y),
      width: Math.round(rect.width),
      height: Math.round(rect.height),
    };
    if (this.selection.width >= 2 && this.selection.height >= 2) {
      this.startMarchingAnts(engine);
    } else {
      this.selection = null;
      this.stopMarchingAnts();
    }
    engine.notifySelectionChange(this.selection);
    engine.renderOverlay();
  }

  public hasFloatingSelection(): boolean {
    return Boolean(this.floatingCanvas);
  }

  /**
   * Hard-discard the in-flight floating selection.
   *
   * For a selection that was lifted out of a layer, the lifted pixels are
   * restored to their ORIGINAL lift position so cancelling never leaves a
   * hole or loses content (callers that immediately restore a history state
   * overwrite the layer anyway). Pasted floaters never touched a layer and
   * are simply dropped. If the owner layer no longer exists (e.g. it was
   * deleted), the transient is dropped with it.
   */
  public cancelFloating(engine: CanvasEngine): void {
    if (this.floatingCanvas && this.floatingLifted && this.floatingOrigin && this.floatingSourceId) {
      const owner = engine.layers.find((layer) => layer.id === this.floatingSourceId) ?? null;
      if (owner) {
        const origin = this.floatingOrigin;
        owner.ctx.save();
        owner.ctx.globalAlpha = 1;
        owner.ctx.globalCompositeOperation = 'source-over';
        owner.ctx.drawImage(this.floatingCanvas, origin.x, origin.y);
        owner.ctx.restore();
        owner.markDirty();
      }
    }

    this.clearFloatingImage();
    this.selection = null;
    this.isSelecting = false;
    this.isMoving = false;
    this.startPt = null;
    this.moveStartPt = null;
    this.stopMarchingAnts();
    engine.notifySelectionChange(null);
    engine.overlayCtx.clearRect(0, 0, engine.width, engine.height);
  }

  /**
   * Drop only the floating image while keeping the marquee rectangle and the
   * selection state. Structural operations such as Merge Down bake the
   * floating pixels into a layer themselves and then call this so the overlay
   * / canonical top pass cannot paint the same pixels a second time.
   */
  public detachFloatingImage(): void {
    this.clearFloatingImage();
  }

  /** Stop the marching-ants loop and release the engine back-reference. */
  public dispose(): void {
    this.stopMarchingAnts();
    this.activeEngine = null;
  }

  public pasteCanvas(
    engine: CanvasEngine,
    floating: HTMLCanvasElement,
    pasteX?: number,
    pasteY?: number
  ): boolean {
    const layer = this.getWritableActiveLayer(engine);
    if (!layer) return false;

    this.deselect(engine);

    const x =
      pasteX !== undefined
        ? Math.round(pasteX)
        : Math.max(0, Math.min(20, engine.width - floating.width));
    const y =
      pasteY !== undefined
        ? Math.round(pasteY)
        : Math.max(0, Math.min(20, engine.height - floating.height));

    this.activeEngine = engine;
    this.floatingCanvas = floating;
    this.floatingPos = { x, y };
    // A pasted floater is new pixels that were never lifted from `layer`;
    // cancel must drop it rather than painting it back.
    this.floatingOrigin = { x, y };
    this.floatingLifted = false;
    this.floatingSourceId = layer.id;
    this.selection = {
      x,
      y,
      width: floating.width,
      height: floating.height,
    };

    this.startMarchingAnts(engine);
    engine.notifySelectionChange(this.selection);
    engine.renderOverlay();
    return true;
  }

  public paste(engine: CanvasEngine): void {
    const clip = SelectionTool.clipboardData;
    if (!clip) return;
    const layer = this.getWritableActiveLayer(engine);
    if (!layer) return;

    const floating = document.createElement('canvas');
    floating.width = clip.width;
    floating.height = clip.height;
    const fCtx = floating.getContext('2d');
    if (!fCtx) {
      throw new Error('Failed to create 2D rendering context for pasted floating selection.');
    }
    fCtx.putImageData(clip, 0, 0);

    this.pasteCanvas(engine, floating);
  }

  public deleteSelection(engine: CanvasEngine): void {
    if (!this.selection || this.selection.width <= 0 || this.selection.height <= 0) return;

    if (this.floatingCanvas) {
      // Deleting a live floating selection removes the transient pixels.
      // For a lifted floater the source hole in the owner is the deleted
      // region; for a pasted floater nothing was baked into the layer.
      this.clearFloatingImage();
    } else {
      const layer = this.getWritableActiveLayer(engine);
      if (!layer) return;
      layer.ctx.clearRect(this.selection.x, this.selection.y, this.selection.width, this.selection.height);
      layer.markDirty();
    }

    this.selection = null;
    this.isSelecting = false;
    this.isMoving = false;
    this.startPt = null;
    this.moveStartPt = null;
    this.stopMarchingAnts();
    engine.notifySelectionChange(null);

    engine.overlayCtx.clearRect(0, 0, engine.width, engine.height);
    engine.render();
    engine.commitHistory();
  }

  public deselect(engine: CanvasEngine): void {
    // Deselect (tool switch, Esc, the Deselect button) COMMITS a live
    // floating move/paste onto its owner layer: the content is preserved at
    // its current position and becomes undoable as one history entry.
    if (this.floatingCanvas) {
      this.commitFloating(engine);
    }
    this.selection = null;
    this.clearFloatingImage();
    this.isSelecting = false;
    this.isMoving = false;
    this.startPt = null;
    this.moveStartPt = null;
    this.stopMarchingAnts();
    engine.notifySelectionChange(null);
    engine.overlayCtx.clearRect(0, 0, engine.width, engine.height);
  }

  public renderOverlay(_engine: CanvasEngine, ctx: CanvasRenderingContext2D): void {
    if (this.floatingCanvas && this.selection) {
      // The overlay canvas is stacked above the display canvas by the DOM, so
      // the floating pixels are the TOP identity pass of the on-screen
      // preview. Keep this exactly matching CanvasEngine.drawFloatingPassTo so
      // screen stacking and canonical export are pixel-identical regardless
      // of the owner layer's opacity/blend mode.
      ctx.save();
      ctx.globalAlpha = 1;
      ctx.globalCompositeOperation = 'source-over';
      ctx.drawImage(this.floatingCanvas, this.selection.x, this.selection.y);
      ctx.restore();
    }

    if (!this.selection || this.selection.width <= 0 || this.selection.height <= 0) {
      this.stopMarchingAnts();
      return;
    }

    ctx.save();
    ctx.setLineDash([4, 4]);
    ctx.lineDashOffset = -this.dashOffset;
    ctx.strokeStyle = '#2563EB';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(this.selection.x + 0.5, this.selection.y + 0.5, this.selection.width, this.selection.height);

    ctx.setLineDash([4, 4]);
    ctx.lineDashOffset = 4 - this.dashOffset;
    ctx.strokeStyle = '#FFFFFF';
    ctx.lineWidth = 1.5;
    ctx.strokeRect(this.selection.x + 0.5, this.selection.y + 0.5, this.selection.width, this.selection.height);
    ctx.restore();
  }

  deactivate(engine: CanvasEngine): void {
    this.deselect(engine);
  }
}
