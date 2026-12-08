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

import { Layer } from './Layer.ts';
import { HistoryManager, type HistoryState } from './History.ts';
import { BaseTool, type Point } from './tools/BaseTool.ts';
import { PencilTool } from './tools/PencilTool.ts';
import { BrushTool } from './tools/BrushTool.ts';
import { EraserTool } from './tools/EraserTool.ts';
import { BucketTool } from './tools/BucketTool.ts';
import { SelectionTool, type SelectionRect } from './tools/SelectionTool.ts';
import { ShapeTool } from './tools/ShapeTool.ts';
import { TextTool } from './tools/TextTool.ts';
import { EyedropperTool } from './tools/EyedropperTool.ts';
import { DragTool } from './tools/DragTool.ts';

export type Tool = BaseTool;

export class CanvasEngine {
  public width: number;
  public height: number;
  public layers: Layer[] = [];
  public activeLayerIndex = 0;

  // Viewport Zoom & Pan
  public zoom = 1.0;
  public panX = 0;
  public panY = 0;
  private isPanning = false;
  public isDrawing = false;
  private panStartPt: Point = { x: 0, y: 0 };
  public isSpacePressed = false;

  // Tool & Drawing State
  public primaryColor = '#1F2937';
  public secondaryColor = '#FFFFFF';
  public brushSize = 4;
  public brushOpacity = 1.0;
  public activeTool: BaseTool;
  private tools: Map<string, BaseTool> = new Map();

  // Canvas DOM Elements
  public container: HTMLElement;
  public displayCanvas: HTMLCanvasElement;
  public displayCtx: CanvasRenderingContext2D;
  public overlayCanvas: HTMLCanvasElement;
  public overlayCtx: CanvasRenderingContext2D;

  // History
  public history: HistoryManager;

  // Multi-subscriber listener sets
  private layerChangeListeners = new Set<() => void>();
  private historyChangeListeners = new Set<() => void>();
  private zoomChangeListeners = new Set<(zoom: number) => void>();
  private colorChangeListeners = new Set<(color: string) => void>();
  private toolChangeListeners = new Set<(toolOrId: any) => void>();
  private selectionChangeListeners = new Set<(rect: SelectionRect | null) => void>();

  // Global listeners / observers registered by this engine so dispose() can
  // release them. The app creates one engine for its lifetime; repeated
  // headless/probe instantiations rely on dispose() to avoid retaining whole
  // engines (and their canvas histories) through the shared window.
  private windowListeners: Array<{ type: string; handler: EventListener }> = [];
  private resizeObserver: ResizeObserver | null = null;
  private disposed = false;

  constructor(container: HTMLElement, width = 800, height = 600) {
    if (!container) {
      throw new Error('CanvasEngine requires a valid container HTMLElement.');
    }
    if (width <= 0 || height <= 0 || !Number.isFinite(width) || !Number.isFinite(height)) {
      throw new Error(`Invalid initial canvas dimensions: ${width}x${height}`);
    }

    this.container = container;
    this.width = width;
    this.height = height;

    this.displayCanvas = document.createElement('canvas');
    this.displayCanvas.className = 'canvas-main';
    const dCtx = this.displayCanvas.getContext('2d');
    if (!dCtx) throw new Error('Failed to get 2D context for display canvas');
    this.displayCtx = dCtx;

    this.overlayCanvas = document.createElement('canvas');
    this.overlayCanvas.className = 'canvas-overlay';
    const oCtx = this.overlayCanvas.getContext('2d');
    if (!oCtx) throw new Error('Failed to get 2D context for overlay canvas');
    this.overlayCtx = oCtx;

    this.history = new HistoryManager();

    const defaultPencil = new PencilTool();
    const defaultBrush = new BrushTool();
    const defaultEraser = new EraserTool();
    const defaultBucket = new BucketTool();
    const defaultSelect = new SelectionTool();
    const defaultShape = new ShapeTool('rect');
    const defaultText = new TextTool();
    const defaultEyedropper = new EyedropperTool();
    const defaultDrag = new DragTool();

    this.tools.set('pencil', defaultPencil);
    this.tools.set('brush', defaultBrush);
    this.tools.set('eraser', defaultEraser);
    this.tools.set('bucket', defaultBucket);
    this.tools.set('select', defaultSelect);
    this.tools.set('shape', defaultShape);
    this.tools.set('rect', defaultShape);
    this.tools.set('circle', defaultShape);
    this.tools.set('line', defaultShape);
    this.tools.set('arrow', defaultShape);
    this.tools.set('text', defaultText);
    this.tools.set('eyedropper', defaultEyedropper);
    this.tools.set('drag', defaultDrag);

    this.activeTool = defaultBrush;

    this.setupDOM();
    this.initDefaultDocument();
    this.bindEvents();

    requestAnimationFrame(() => {
      this.fitToViewport();
    });
  }

  public get canvas(): HTMLCanvasElement {
    return this.overlayCanvas;
  }

  // Multi-listener subscription methods
  public addLayerChangeListener(cb: () => void): void {
    this.layerChangeListeners.add(cb);
  }

  public addHistoryChangeListener(cb: () => void): void {
    this.historyChangeListeners.add(cb);
  }

  public addZoomChangeListener(cb: (zoom: number) => void): void {
    this.zoomChangeListeners.add(cb);
  }

  public addColorChangeListener(cb: (color: string) => void): void {
    this.colorChangeListeners.add(cb);
  }

  public addToolChangeListener(cb: (toolId: string) => void): void {
    this.toolChangeListeners.add(cb);
  }

  public addSelectionChangeListener(cb: (rect: SelectionRect | null) => void): void {
    this.selectionChangeListeners.add(cb);
  }

  public notifySelectionChange(rect: SelectionRect | null): void {
    for (const cb of this.selectionChangeListeners) {
      cb(rect);
    }
  }

  public getActiveSelection(): SelectionRect | null {
    const selectTool = this.tools.get('select');
    if (selectTool instanceof SelectionTool && selectTool.selection) {
      const { width, height } = selectTool.selection;
      if (width >= 2 && height >= 2) {
        return { ...selectTool.selection };
      }
    }
    return null;
  }

  private notifyLayerChange(): void {
    for (const cb of this.layerChangeListeners) {
      cb();
    }
  }

  private notifyHistoryChange(): void {
    for (const cb of this.historyChangeListeners) {
      cb();
    }
  }

  private notifyZoomChange(): void {
    for (const cb of this.zoomChangeListeners) {
      cb(this.zoom);
    }
  }

  public notifyColorChange(hex: string): void {
    for (const cb of this.colorChangeListeners) {
      cb(hex);
    }
  }

  private notifyToolChange(toolId: string): void {
    for (const cb of this.toolChangeListeners) {
      cb(toolId);
    }
  }

  public getActiveTool(): Tool | null {
    return this.activeTool;
  }

  public getTool(id: string): BaseTool | undefined {
    return this.tools.get(id);
  }

  public syncCanvasDimensions(): void {
    this.updateCanvasSizes();
  }

  private setupDOM(): void {
    this.container.innerHTML = '';
    this.container.classList.add('canvas-viewport-container');

    const wrapper = document.createElement('div');
    wrapper.className = 'canvas-stage-wrapper';
    wrapper.style.position = 'relative';

    this.updateCanvasSizes();

    wrapper.appendChild(this.displayCanvas);
    wrapper.appendChild(this.overlayCanvas);
    this.container.appendChild(wrapper);
  }

  private updateCanvasSizes(): void {
    this.displayCanvas.width = this.width;
    this.displayCanvas.height = this.height;
    this.overlayCanvas.width = this.width;
    this.overlayCanvas.height = this.height;

    this.applyTransform();
  }

  public applyTransform(): void {
    const transform = `translate(${this.panX}px, ${this.panY}px) scale(${this.zoom})`;
    this.displayCanvas.style.transform = transform;
    this.displayCanvas.style.transformOrigin = '0 0';
    this.overlayCanvas.style.transform = transform;
    this.overlayCanvas.style.transformOrigin = '0 0';

    this.notifyZoomChange();
  }

  public initDefaultDocument(): void {
    // A fresh document has no relationship to any in-flight selection from a
    // previous document; drop its floating pixels so they cannot be redrawn
    // over the new canvas or committed onto the wrong layer.
    this.discardSelectionTransient();

    this.layers = [];
    const baseLayer = new Layer(this.width, this.height, 'Layer 1');
    baseLayer.fill('#FFFFFF');
    this.layers.push(baseLayer);

    this.activeLayerIndex = 0;
    this.history.clear();
    this.commitHistory();
    this.render();
    this.notifyLayerChange();
  }

  public setDocumentState(width: number, height: number, newLayers: Layer[]): void {
    if (width <= 0 || height <= 0 || !Number.isFinite(width) || !Number.isFinite(height)) {
      throw new Error(`Invalid document dimensions: ${width}x${height}`);
    }
    if (!Array.isArray(newLayers) || newLayers.length === 0) {
      throw new Error('Document state requires at least one layer.');
    }

    this.discardSelectionTransient();

    this.width = width;
    this.height = height;
    this.layers = newLayers;
    this.activeLayerIndex = Math.max(0, newLayers.length - 1);

    this.updateCanvasSizes();
    this.history.clear();
    this.commitHistory();
    this.render();
    this.fitToViewport();
    this.notifyLayerChange();
  }

  /** The registered SelectionTool instance backing marquees/floating pixels. */
  public getSelectionTool(): SelectionTool | null {
    const tool = this.tools.get('select');
    return tool instanceof SelectionTool ? tool : null;
  }

  /** Drop any uncommitted floating/marquee state without baking pixels. */
  private discardSelectionTransient(): void {
    this.getSelectionTool()?.cancelFloating(this);
  }

  public getActiveLayer(): Layer | null {
    if (this.activeLayerIndex >= 0 && this.activeLayerIndex < this.layers.length) {
      return this.layers[this.activeLayerIndex];
    }
    return null;
  }

  public setActiveLayerIndex(index: number): void {
    if (index >= 0 && index < this.layers.length) {
      this.activeLayerIndex = index;
      this.notifyLayerChange();
    }
  }

  public setTool(toolOrId: BaseTool | string): void {
    let resolvedTool: BaseTool;
    let notifyKey: string;
    if (typeof toolOrId === 'string') {
      const found = this.tools.get(toolOrId);
      if (!found) {
        throw new Error(`Tool with id "${toolOrId}" is not registered in CanvasEngine.`);
      }
      if (
        found instanceof ShapeTool &&
        (toolOrId === 'rect' || toolOrId === 'circle' || toolOrId === 'line' || toolOrId === 'arrow')
      ) {
        found.shapeType = toolOrId;
      }
      resolvedTool = found;
      notifyKey = toolOrId;
    } else {
      resolvedTool = toolOrId;
      this.tools.set(resolvedTool.id, resolvedTool);
      if (resolvedTool instanceof ShapeTool) {
        this.tools.set(resolvedTool.shapeType, resolvedTool);
      }
      notifyKey = resolvedTool.id;
    }

    if (this.activeTool && this.activeTool !== resolvedTool) {
      this.activeTool.deactivate(this);
    }
    this.activeTool = resolvedTool;
    this.overlayCanvas.style.cursor = this.isSpacePressed ? 'grab' : resolvedTool.cursor;
    this.container.style.cursor = (this.isSpacePressed || resolvedTool.id === 'drag') ? 'grab' : 'default';
    this.renderOverlay();
    this.notifyToolChange(notifyKey);
  }

  public addLayer(name?: string): Layer {
    const layerName = name || `Layer ${this.layers.length + 1}`;
    const newLayer = new Layer(this.width, this.height, layerName);
    this.layers.splice(this.activeLayerIndex + 1, 0, newLayer);
    this.activeLayerIndex = this.activeLayerIndex + 1;

    this.render();
    this.commitHistory();
    return newLayer;
  }

  public addLayerWithImage(
    name: string,
    img: CanvasImageSource,
    options: { atTop?: boolean; stretchToCanvas?: boolean } = {}
  ): Layer {
    if (this.activeTool instanceof SelectionTool) {
      this.activeTool.deselect(this);
    }
    const newLayer = new Layer(this.width, this.height, name);
    if (options.stretchToCanvas) {
      newLayer.ctx.drawImage(img, 0, 0, this.width, this.height);
    } else {
      newLayer.ctx.drawImage(img, 0, 0);
    }
    newLayer.markDirty();

    const insertIdx = options.atTop
      ? this.layers.length
      : Math.min(this.layers.length, this.activeLayerIndex + 1);
    this.layers.splice(insertIdx, 0, newLayer);
    this.activeLayerIndex = insertIdx;

    this.render();
    this.commitHistory();
    return newLayer;
  }

  public deleteLayer(index = this.activeLayerIndex): void {
    if (this.layers.length <= 1) {
      return;
    }
    if (index < 0 || index >= this.layers.length) {
      return;
    }
    const removed = this.layers[index];
    this.layers.splice(index, 1);
    this.activeLayerIndex = Math.max(0, Math.min(this.activeLayerIndex, this.layers.length - 1));

    // If the layer that owns the in-flight floating selection is removed, the
    // floating pixels have no home. cancelFloating() sees the owner id is no
    // longer in the stack and drops the transient instead of painting it onto
    // an unrelated surviving layer. Floating owned by another layer survives.
    const selectTool = this.getSelectionTool();
    if (selectTool?.hasFloatingSelection() && selectTool.floatingSourceId === removed.id) {
      selectTool.cancelFloating(this);
    }

    this.render();
    this.commitHistory();
  }

  /** Clear the active layer's pixels atomically, reconciling its floating selection. */
  public clearActiveLayer(): void {
    const layer = this.getActiveLayer();
    if (!layer) return;
    if (layer.locked) return;

    const selectTool = this.getSelectionTool();
    if (selectTool?.hasFloatingSelection() && selectTool.floatingSourceId === layer.id) {
      // The layer is being emptied: discard the floating transient (a lifted
      // floater's hole is cleared together with the rest of the layer).
      selectTool.cancelFloating(this);
    }

    layer.clear();
    this.render();
    this.commitHistory();
  }

  public duplicateLayer(index = this.activeLayerIndex): void {
    const target = this.layers[index];
    if (!target) return;

    const copy = target.clone();
    this.layers.splice(index + 1, 0, copy);
    this.activeLayerIndex = index + 1;

    this.render();
    this.commitHistory();
  }

  public moveLayer(fromIndex: number, toIndex: number): void {
    if (fromIndex < 0 || fromIndex >= this.layers.length || toIndex < 0 || toIndex >= this.layers.length) {
      return;
    }
    const [removed] = this.layers.splice(fromIndex, 1);
    this.layers.splice(toIndex, 0, removed);
    this.activeLayerIndex = toIndex;

    this.render();
    this.commitHistory();
  }

  public mergeDown(index = this.activeLayerIndex): void {
    if (index <= 0 || index >= this.layers.length) return;
    const upper = this.layers[index];
    const lower = this.layers[index - 1];

    const selectTool = this.getSelectionTool();

    // A live floating selection owned by the upper layer carries moved pixels
    // that are not yet in upper.canvas. Bake them at their current position
    // first so the merge carries the same content/position as the preview
    // and canonical export; then detach the floating image so the top pass
    // cannot paint the same pixels a second time after the merge.
    if (selectTool?.hasFloatingSelection() && selectTool.floatingSourceId === upper.id) {
      const floating = selectTool.getFloatingOverlay();
      if (floating) {
        upper.ctx.save();
        upper.ctx.globalAlpha = 1;
        upper.ctx.globalCompositeOperation = 'source-over';
        upper.ctx.drawImage(floating.canvas, Math.round(floating.x), Math.round(floating.y));
        upper.ctx.restore();
        upper.markDirty();
      }
      selectTool.detachFloatingImage();
    }

    // Bake the upper layer into the lower one using exactly the effective
    // opacity / blend the canonical compositor applies to this layer pair.
    lower.ctx.save();
    lower.ctx.globalAlpha = Math.min(1.0, Math.max(0.0, upper.opacity));
    lower.ctx.globalCompositeOperation = upper.blendMode;
    lower.ctx.drawImage(upper.canvas, 0, 0);
    lower.ctx.restore();
    lower.markDirty();

    this.layers.splice(index, 1);
    this.activeLayerIndex = index - 1;

    this.render();
    this.commitHistory();
  }

  public flatten(): void {
    // The canonical composite includes the live floating top pass using the
    // exact same pixels as the on-screen two-canvas preview, so the flattened
    // layer is pixel-identical to what the user sees (minus UI marching ants).
    const comp = this.getCompositeCanvas();
    const flatLayer = new Layer(this.width, this.height, 'Background');
    flatLayer.ctx.drawImage(comp, 0, 0);
    flatLayer.markDirty();

    this.layers = [flatLayer];
    this.activeLayerIndex = 0;

    // Everything visible (including any floating content already baked into
    // the composite) is now in the single Background layer. Drop the
    // transient/marquee so the overlay and future canonical composites cannot
    // redraw the selection on top of the flattened result (double image /
    // residue) or commit it onto the new layer.
    this.discardSelectionTransient();

    this.render();
    this.commitHistory();
  }

  public resizeDocument(newWidth: number, newHeight: number): void {
    if (newWidth <= 0 || newHeight <= 0 || !Number.isFinite(newWidth) || !Number.isFinite(newHeight)) {
      throw new Error(`Invalid dimensions for resizeDocument: ${newWidth}x${newHeight}`);
    }
    this.width = Math.round(newWidth);
    this.height = Math.round(newHeight);

    for (const layer of this.layers) {
      layer.resize(this.width, this.height, true);
    }

    this.updateCanvasSizes();
    this.render();
    this.commitHistory();
    this.fitToViewport();
  }

  public fitToViewport(): void {
    const rect = this.container.getBoundingClientRect();
    const pad = 24;
    const availW = Math.max(100, rect.width - pad * 2);
    const availH = Math.max(100, rect.height - pad * 2);

    const scaleW = availW / this.width;
    const scaleH = availH / this.height;
    this.zoom = Math.min(scaleW, scaleH, 1.5);
    this.zoom = Math.round(this.zoom * 100) / 100;

    this.panX = Math.round((rect.width - this.width * this.zoom) / 2);
    this.panY = Math.round((rect.height - this.height * this.zoom) / 2);

    this.applyTransform();
  }

  public zoomAt(deltaZoom: number, clientX?: number, clientY?: number): void {
    const prevZoom = this.zoom;
    const nextZoom = Math.max(0.1, Math.min(8.0, prevZoom + deltaZoom));
    if (nextZoom === prevZoom) return;

    const rect = this.container.getBoundingClientRect();
    const anchorX = clientX !== undefined ? clientX - rect.left : rect.width / 2;
    const anchorY = clientY !== undefined ? clientY - rect.top : rect.height / 2;

    this.panX = anchorX - ((anchorX - this.panX) / prevZoom) * nextZoom;
    this.panY = anchorY - ((anchorY - this.panY) / prevZoom) * nextZoom;

    this.zoom = nextZoom;
    this.applyTransform();
  }

  public resetZoom(): void {
    this.zoom = 1.0;
    const rect = this.container.getBoundingClientRect();
    this.panX = Math.round((rect.width - this.width) / 2);
    this.panY = Math.round((rect.height - this.height) / 2);
    this.applyTransform();
  }

  /**
   * Paint the layer stack bottom-to-top, applying each layer's visibility,
   * opacity and blend mode exactly as the on-screen display canvas does.
   * This is the single source of truth for the layer portion of every
   * composite (display preview, canonical export, flatten, merge checks).
   */
  private drawLayerStackTo(ctx: CanvasRenderingContext2D): void {
    for (const layer of this.layers) {
      if (!layer.visible) continue;
      ctx.save();
      ctx.globalAlpha = Math.min(1.0, Math.max(0.0, layer.opacity));
      ctx.globalCompositeOperation = layer.blendMode;
      ctx.drawImage(layer.canvas, 0, 0);
      ctx.restore();
    }
  }

  /**
   * Paint the in-flight floating selection as the TOP identity pass.
   *
   * The live preview shows the floating pixels on the transparent overlay
   * canvas, which the browser stacks over the display composite with plain
   * source-over at full alpha. Every canonical output (PNG/PSD export,
   * selection crop, flattened composite) uses this same pass so preview and
   * export are pixel-identical regardless of the owner layer's opacity or
   * blend mode, the active layer index, or the layer order.
   */
  private drawFloatingPassTo(ctx: CanvasRenderingContext2D): void {
    const floating = this.getSelectionTool()?.getFloatingOverlay() ?? null;
    if (!floating) return;
    ctx.save();
    ctx.globalAlpha = 1.0;
    ctx.globalCompositeOperation = 'source-over';
    ctx.drawImage(floating.canvas, Math.round(floating.x), Math.round(floating.y));
    ctx.restore();
  }

  private compositeLayersTo(ctx: CanvasRenderingContext2D, includeFloating = false): void {
    this.drawLayerStackTo(ctx);
    if (includeFloating) {
      this.drawFloatingPassTo(ctx);
    }
  }

  public render(): void {
    // Clear display canvas (checkerboard is rendered via CSS on .canvas-main).
    // The display canvas carries the committed layer stack only; the live
    // floating selection is painted by renderOverlay() on the stacked overlay
    // canvas with the same top identity pass used by getCompositeCanvas().
    this.displayCtx.clearRect(0, 0, this.width, this.height);
    this.drawLayerStackTo(this.displayCtx);
    this.renderOverlay();
  }

  public renderOverlay(): void {
    this.overlayCtx.clearRect(0, 0, this.width, this.height);
    if (this.activeTool) {
      this.activeTool.renderOverlay(this, this.overlayCtx);
    }
  }

  /**
   * Produce the canonical full-document composite: the layer stack with all
   * visibility/opacity/blend effects plus the live floating selection as the
   * top pass. This is the pixels every export / flatten / parity check must
   * agree with the on-screen preview.
   */
  public getCompositeCanvas(): HTMLCanvasElement {
    const comp = document.createElement('canvas');
    comp.width = this.width;
    comp.height = this.height;
    const ctx = comp.getContext('2d');
    if (!ctx) throw new Error('Failed to create composite context');

    this.compositeLayersTo(ctx, true);
    return comp;
  }

  public commitHistory(): void {
    this.getActiveLayer()?.markDirty();
    this.history.pushState(this.layers, this.activeLayerIndex);
    this.notifyHistoryChange();
    this.notifyLayerChange();
  }

  public undo(): void {
    // A live floating selection is uncommitted transient state: the first
    // Undo discards/cancels the pending move (restoring lifted pixels) and
    // re-applies the current history tip rather than stepping the index. A
    // second Undo then walks the committed history normally.
    const selectTool = this.getSelectionTool();
    if (selectTool && selectTool.hasFloatingSelection()) {
      selectTool.cancelFloating(this);
      const current = this.history.history[this.history.currentIndex];
      if (current) {
        this.restoreHistoryState(current);
      }
      return;
    }
    const state = this.history.undo();
    if (state) {
      this.restoreHistoryState(state);
    }
  }

  public redo(): void {
    // Redo operates on committed states. Any in-flight floating transient is
    // discarded before restoring so it cannot be committed onto the layer
    // objects that are about to be replaced or push a stray history entry.
    this.getSelectionTool()?.cancelFloating(this);
    const state = this.history.redo();
    if (state) {
      this.restoreHistoryState(state);
    }
  }

  private restoreHistoryState(state: HistoryState): void {
    // History restores committed snapshots. For the selection tool, cancel any
    // in-flight floating state directly: calling deactivate() -> deselect() ->
    // commitFloating() here would bake pixels into the OLD layer objects this
    // restore is about to replace and call commitHistory(), corrupting the
    // undo/redo chain. Other tools keep their deactivate() flush behavior.
    if (this.activeTool instanceof SelectionTool) {
      this.activeTool.cancelFloating(this);
    } else {
      this.activeTool?.deactivate(this);
    }

    const prevWidth = this.width;
    const prevHeight = this.height;
    const targetWidth = state.layers[0]?.canvas.width ?? state.width;
    const targetHeight = state.layers[0]?.canvas.height ?? state.height;
    const sizeChanged = prevWidth !== targetWidth || prevHeight !== targetHeight;
    this.width = targetWidth;
    this.height = targetHeight;
    this.activeLayerIndex = Math.max(0, Math.min(state.activeLayerIndex, state.layers.length - 1));

    this.layers = state.layers.map((snap) => {
      const layer = new Layer(snap.canvas.width, snap.canvas.height, snap.name);
      layer.id = snap.id;
      layer.visible = snap.visible;
      layer.locked = snap.locked;
      layer.opacity = snap.opacity;
      layer.blendMode = snap.blendMode;
      layer.version = snap.version;

      const ctx = layer.canvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) {
        throw new Error(
          `Failed to acquire 2D rendering context when restoring layer "${snap.name}" (${snap.id}) from history`
        );
      }
      ctx.clearRect(0, 0, layer.canvas.width, layer.canvas.height);
      ctx.drawImage(snap.canvas, 0, 0);
      return layer;
    });

    this.updateCanvasSizes();
    if (sizeChanged) {
      this.fitToViewport();
    }
    this.render();
    this.notifyLayerChange();
    this.notifyHistoryChange();
  }

  // Convert pointer/mouse/touch event coordinates to canvas pixel space
  public eventToCanvasPoint(e: MouseEvent | TouchEvent): Point {
    const rect = this.displayCanvas.getBoundingClientRect();
    let clientX = 0;
    let clientY = 0;

    if (typeof TouchEvent !== 'undefined' && e instanceof TouchEvent) {
      const touch = e.touches[0] || e.changedTouches[0];
      if (touch) {
        clientX = touch.clientX;
        clientY = touch.clientY;
      }
    } else if ('clientX' in e && 'clientY' in e) {
      clientX = e.clientX;
      clientY = e.clientY;
    }

    const x = (clientX - rect.left) / this.zoom;
    const y = (clientY - rect.top) / this.zoom;
    return { x, y };
  }

  private onPointerDown(e: PointerEvent): void {
    if (e.button === 1 || this.isSpacePressed) {
      this.isPanning = true;
      this.panStartPt = { x: e.clientX - this.panX, y: e.clientY - this.panY };
      this.overlayCanvas.style.cursor = 'grabbing';
      this.container.style.cursor = 'grabbing';
      return;
    }
    if (e.pointerType === 'mouse' && e.button !== 0) {
      return;
    }

    this.isDrawing = true;
    const pt = this.eventToCanvasPoint(e);
    this.activeTool.onPointerDown(this, pt, e);
  }

  private onPointerMove(e: PointerEvent): void {
    if (this.isPanning) {
      if (e.buttons === 0 && e.pointerType === 'mouse') {
        this.onPointerUp(e);
        return;
      }
      this.panX = e.clientX - this.panStartPt.x;
      this.panY = e.clientY - this.panStartPt.y;
      this.applyTransform();
      return;
    }

    if (this.isDrawing && e.buttons === 0 && e.pointerType === 'mouse') {
      this.onPointerUp(e);
      return;
    }

    const pt = this.eventToCanvasPoint(e);
    this.activeTool.onPointerMove(this, pt, e);
  }

  private onPointerUp(e: PointerEvent): void {
    if (this.isPanning) {
      this.isPanning = false;
      this.overlayCanvas.style.cursor = this.isSpacePressed ? 'grab' : this.activeTool.cursor;
      this.container.style.cursor = (this.isSpacePressed || this.activeTool?.id === 'drag') ? 'grab' : 'default';
      return;
    }

    this.isDrawing = false;
    const pt = this.eventToCanvasPoint(e);
    this.activeTool.onPointerUp(this, pt, e);
  }

  private bindEvents(): void {
    // Unified Pointer Events on overlayCanvas and window
    this.overlayCanvas.addEventListener('pointerdown', (e: PointerEvent) => {
      this.onPointerDown(e);
    });

    // Pointer down on container background (for panning when zoomed out or using drag tool)
    this.container.addEventListener('pointerdown', (e: PointerEvent) => {
      if (e.target === this.overlayCanvas) return;
      if (e.button === 1 || this.isSpacePressed || this.activeTool?.id === 'drag') {
        this.isPanning = true;
        this.panStartPt = { x: e.clientX - this.panX, y: e.clientY - this.panY };
        this.container.style.cursor = 'grabbing';
      }
    });

    // Double click to recenter view when Drag tool is active or Space is held
    this.container.addEventListener('dblclick', () => {
      if (this.activeTool?.id === 'drag' || this.isSpacePressed) {
        this.fitToViewport();
      }
    });

    this.addWindowListener('pointermove', (e: Event) => {
      this.onPointerMove(e as PointerEvent);
    });

    this.addWindowListener('pointerup', (e: Event) => {
      this.onPointerUp(e as PointerEvent);
    });

    this.addWindowListener('pointercancel', (e: Event) => {
      this.onPointerUp(e as PointerEvent);
    });

    // Mouse wheel / trackpad scroll: smooth proportional zoom centered on cursor
    this.container.addEventListener(
      'wheel',
      (e: WheelEvent) => {
        e.preventDefault();
        if (e.deltaY === 0) return;

        // Normalize deltaY across pixel (0), line (1), and page (2) wheel modes
        const modeMultiplier = e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 100 : 1;
        const normalizedDelta = Math.max(-60, Math.min(60, e.deltaY * modeMultiplier));

        // Gentle exponential scale factor (~0.12% per pixel on trackpad, ~0.35% on pinch/ctrl)
        const sensitivity = e.ctrlKey ? 0.0035 : 0.0012;
        const zoomFactor = Math.exp(-normalizedDelta * sensitivity);
        const targetZoom = Math.max(0.1, Math.min(8.0, this.zoom * zoomFactor));
        const delta = targetZoom - this.zoom;

        this.zoomAt(delta, e.clientX, e.clientY);
      },
      { passive: false }
    );

    // Spacebar pan & Escape deselect
    this.addWindowListener('keydown', (e: Event) => {
      const ke = e as KeyboardEvent;
      const target = ke.target as HTMLElement | null;
      if (
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        Boolean(target?.isContentEditable) ||
        document.querySelector('.modal-overlay')
      ) {
        return;
      }

      if (ke.code === 'Space') {
        ke.preventDefault();
        if (!this.isSpacePressed) {
          this.isSpacePressed = true;
          this.overlayCanvas.style.cursor = 'grab';
          this.container.style.cursor = 'grab';
        }
        return;
      }

      if (ke.key === 'Escape' && this.activeTool instanceof SelectionTool) {
        ke.preventDefault();
        this.activeTool.deselect(this);
      }
    });

    this.addWindowListener('keyup', (e: Event) => {
      const ke = e as KeyboardEvent;
      if (ke.code === 'Space') {
        this.isSpacePressed = false;
        if (!this.isPanning) {
          this.overlayCanvas.style.cursor = this.activeTool.cursor;
          this.container.style.cursor = this.activeTool?.id === 'drag' ? 'grab' : 'default';
        }
      }
    });

    this.addWindowListener('blur', () => {
      this.isSpacePressed = false;
      if (!this.isPanning) {
        this.overlayCanvas.style.cursor = this.activeTool.cursor;
        this.container.style.cursor = this.activeTool?.id === 'drag' ? 'grab' : 'default';
      }
    });

    if (typeof ResizeObserver !== 'undefined') {
      let lastWidth = 0;
      let lastHeight = 0;
      const ro = new ResizeObserver((entries) => {
        for (const entry of entries) {
          const w = Math.round(entry.contentRect.width);
          const h = Math.round(entry.contentRect.height);
          if (w > 0 && h > 0 && (w !== lastWidth || h !== lastHeight)) {
            if (lastWidth === 0 || lastHeight === 0) {
              lastWidth = w;
              lastHeight = h;
              this.fitToViewport();
            } else {
              this.panX += Math.round((w - lastWidth) / 2);
              this.panY += Math.round((h - lastHeight) / 2);
              lastWidth = w;
              lastHeight = h;
              this.applyTransform();
            }
          }
        }
      });
      ro.observe(this.container);
      this.resizeObserver = ro;
    }
  }

  private addWindowListener(type: string, handler: EventListener): void {
    window.addEventListener(type, handler);
    this.windowListeners.push({ type, handler });
  }

  /**
   * Release global listeners, the resize observer, animation loops and
   * subscriber references. The app owns one engine for its lifetime; headless
   * probes that construct many engines in one process call this per round so
   * disposed engines (and their history canvases) can be garbage collected
   * instead of being retained by the shared window listener registry.
   */
  public dispose(): void {
    if (this.disposed) return;
    this.disposed = true;

    for (const { type, handler } of this.windowListeners) {
      window.removeEventListener(type, handler);
    }
    this.windowListeners = [];

    if (this.resizeObserver) {
      this.resizeObserver.disconnect();
      this.resizeObserver = null;
    }

    this.getSelectionTool()?.dispose();

    this.layerChangeListeners.clear();
    this.historyChangeListeners.clear();
    this.zoomChangeListeners.clear();
    this.colorChangeListeners.clear();
    this.toolChangeListeners.clear();
    this.selectionChangeListeners.clear();
  }
}
