/**
 * Q-Neuro Sci-Fi Transition Engine
 * MRI Upload → Scan Sequence → Digital Twin Materialization
 */

class QNeuroTransition {
    constructor() {
        this.canvas = null;
        this.ctx = null;
        this.overlay = null;
        this.particles = [];
        this.scanLines = [];
        this.dataStreams = [];
        this.phase = 'idle'; // idle | scan | deconstruct | transmit | materialize | done
        this.frameId = null;
        this.imageData = null;
        this.imgElement = null;
        this.onComplete = null;
        this._build();
    }

    _build() {
        // Full-screen overlay canvas
        this.overlay = document.createElement('div');
        this.overlay.id = 'qneuro-transition-overlay';
        Object.assign(this.overlay.style, {
            position: 'fixed', inset: '0', zIndex: '9999',
            display: 'none', background: 'rgba(0,5,20,0.97)',
            overflow: 'hidden', fontFamily: "'JetBrains Mono', monospace"
        });

        this.canvas = document.createElement('canvas');
        Object.assign(this.canvas.style, {
            position: 'absolute', inset: '0',
            width: '100%', height: '100%'
        });
        this.overlay.appendChild(this.canvas);

        // HUD text elements
        this.hudStatus = this._makeHUD('INITIALIZING SCAN SEQUENCE...', '5%', '5%', '22px', '#00ffcc');
        this.hudSub    = this._makeHUD('Q-Neuro Neural Interface v1.5', '5%', '12%', '13px', '#0088aa');
        this.hudStep   = this._makeHUD('', '5%', 'auto', '15px', '#00ff8c');
        this.hudStep.style.bottom = '12%';
        this.hudPercent= this._makeHUD('0%', 'auto', 'auto', '64px', '#00ffcc');
        this.hudPercent.style.right = '6%';
        this.hudPercent.style.bottom = '10%';
        this.hudPercent.style.opacity = '0.25';

        this.overlay.appendChild(this.hudStatus);
        this.overlay.appendChild(this.hudSub);
        this.overlay.appendChild(this.hudStep);
        this.overlay.appendChild(this.hudPercent);

        document.body.appendChild(this.overlay);
    }

    _makeHUD(text, left, top, size, color) {
        const el = document.createElement('div');
        el.textContent = text;
        Object.assign(el.style, {
            position: 'absolute', left, top,
            fontSize: size, color,
            textShadow: `0 0 18px ${color}`,
            letterSpacing: '0.08em',
            pointerEvents: 'none',
            transition: 'opacity 0.4s'
        });
        return el;
    }

    // ── Public API ─────────────────────────────────────────────────
    play(imageUrl, onComplete) {
        this.onComplete = onComplete;
        this.phase = 'scan';
        this.progress = 0;
        this.overlay.style.display = 'block';

        const W = window.innerWidth, H = window.innerHeight;
        this.canvas.width = W;
        this.canvas.height = H;
        this.ctx = this.canvas.getContext('2d');

        // Load MRI image
        this.imgElement = new Image();
        this.imgElement.onload = () => {
            this._initParticles(W, H);
            this._initDataStreams(W, H);
            this._startLoop();
        };
        this.imgElement.src = imageUrl;
        this.imgElement.crossOrigin = 'anonymous';
    }

    _initParticles(W, H) {
        // Generate pixel-sample particles from MRI
        this.particles = [];
        const count = 600;   // reduced from 1800 for lighter animation
        const cx = W / 2, cy = H / 2;
        for (let i = 0; i < count; i++) {
            const angle = Math.random() * Math.PI * 2;
            const r = 60 + Math.random() * 220;
            this.particles.push({
                x: cx + Math.cos(angle) * r,
                y: cy + Math.sin(angle) * r,
                tx: cx + (Math.random() - 0.5) * W * 0.7, // target during deconstruct
                ty: cy + (Math.random() - 0.5) * H * 0.7,
                vx: 0, vy: 0,
                size: 1 + Math.random() * 2.5,
                alpha: 0,
                color: this._mriColor(),
                delay: Math.random() * 60,
                phase: 'wait'
            });
        }
    }

    _mriColor() {
        const palette = ['#00ffff', '#00ccff', '#00ff8c', '#aaffee', '#ffffff', '#88ddff'];
        return palette[Math.floor(Math.random() * palette.length)];
    }

    _initDataStreams(W, H) {
        this.dataStreams = [];
        for (let i = 0; i < 8; i++) {  // reduced from 18
            this.dataStreams.push({
                x: Math.random() * W,
                y: -Math.random() * H,
                speed: 3 + Math.random() * 9,
                length: 60 + Math.random() * 180,
                opacity: 0.1 + Math.random() * 0.5,
                chars: this._randomBinary(20)
            });
        }
    }

    _randomBinary(n) {
        return Array.from({ length: n }, () => Math.random() > 0.5 ? '1' : '0').join('');
    }

    _startLoop() {
        this.tick = 0;
        const loop = () => {
            this.frameId = requestAnimationFrame(loop);
            this._render();
        };
        loop();
    }

    _render() {
        const ctx = this.ctx;
        const W = this.canvas.width, H = this.canvas.height;
        const cx = W / 2, cy = H / 2;
        this.tick++;
        const t = this.tick;

        // ── Background ──────────────────────────────────────────────
        ctx.fillStyle = 'rgba(0,5,20,0.18)';
        ctx.fillRect(0, 0, W, H);

        // ── Data streams (falling binary) ───────────────────────────
        ctx.font = '11px JetBrains Mono';
        this.dataStreams.forEach(s => {
            ctx.fillStyle = `rgba(0,255,204,${s.opacity * 0.5})`;
            const chars = s.chars.split('');
            chars.forEach((c, i) => {
                ctx.fillText(c, s.x, s.y + i * 14);
            });
            s.y += s.speed * 0.6;
            if (s.y > H + 300) s.y = -300;
        });

        // ── Phase: SCAN ─────────────────────────────────────────────
        if (this.phase === 'scan') {
            this._drawMRIImage(ctx, cx, cy, W, H, t);
            this._drawScanLine(ctx, W, H, t);
            this._drawCornerHUD(ctx, W, H);
            this._drawRadarRing(ctx, cx, cy, t, '#00ffcc', 0.4);

            this.hudStatus.textContent = 'SCANNING MRI MATRIX...';
            this.hudStep.textContent   = `▶ Phase 1/4: Cortical Mapping`;
            this.hudPercent.textContent = Math.min(25, Math.floor(t / 5)) + '%';
            this.hudPercent.style.opacity = '0.6';

            if (t > 50) { this.phase = 'deconstruct'; this.tick = 0; }  // reduced from 120
        }

        // ── Phase: DECONSTRUCT ──────────────────────────────────────
        else if (this.phase === 'deconstruct') {
            this._drawMRIImage(ctx, cx, cy, W, H, t, Math.max(0, 1 - t / 40));
            this._updateParticles(t, cx, cy, 'explode');
            this._drawParticles(ctx);
            this._drawScanLine(ctx, W, H, t);
            this._drawCornerHUD(ctx, W, H);

            this.hudStatus.textContent = 'DECONSTRUCTING VOXEL DATA...';
            this.hudStep.textContent   = '▶ Phase 2/4: Quantum Serialization';
            this.hudPercent.textContent = (25 + Math.min(25, Math.floor(t / 3))) + '%';

            if (t > 35) { this.phase = 'transmit'; this.tick = 0; }  // reduced from 80
        }

        // ── Phase: TRANSMIT ─────────────────────────────────────────
        else if (this.phase === 'transmit') {
            this._drawDataTransmit(ctx, W, H, cx, cy, t);
            this._drawParticles(ctx);
            this._drawCornerHUD(ctx, W, H);
            this._drawRadarRing(ctx, cx, cy, t, '#ff00cc', 0.6);
            this._drawHelix(ctx, cx, cy, t);

            this.hudStatus.textContent = 'TRANSMITTING TO QUANTUM FABRIC...';
            this.hudStep.textContent   = '▶ Phase 3/4: VQC Encoding';
            this.hudPercent.textContent = (50 + Math.min(25, Math.floor(t / 3))) + '%';

            if (t > 35) { this.phase = 'materialize'; this.tick = 0; }  // reduced from 80
        }

        // ── Phase: MATERIALIZE ──────────────────────────────────────
        else if (this.phase === 'materialize') {
            this._drawMaterialize(ctx, W, H, cx, cy, t);
            this._drawParticles(ctx, 'converge', cx, cy);
            this._drawCornerHUD(ctx, W, H);

            const pct = Math.min(100, 75 + Math.floor(t * 0.5));
            this.hudStatus.textContent = 'MATERIALIZING DIGITAL TWIN...';
            this.hudStep.textContent   = '▶ Phase 4/4: 3D Hologram Synthesis';
            this.hudPercent.textContent = pct + '%';

            if (t > 25) {
                this._flashComplete(ctx, W, H, cx, cy);
            }
            if (t > 35) {  // reduced from 80
                this.phase = 'done';
                this._finish();
            }
        }
    }

    // ── Draw Helpers ────────────────────────────────────────────────

    _drawMRIImage(ctx, cx, cy, W, H, t, alpha = 1) {
        if (!this.imgElement) return;
        const size = Math.min(W, H) * 0.42;
        ctx.save();
        ctx.globalAlpha = alpha;

        // Glowing border
        ctx.shadowBlur = 32;
        ctx.shadowColor = '#00ffcc';
        ctx.strokeStyle = '#00ffcc';
        ctx.lineWidth = 2;
        ctx.strokeRect(cx - size / 2 - 4, cy - size / 2 - 4, size + 8, size + 8);

        // Scanlines effect on image
        ctx.drawImage(this.imgElement, cx - size / 2, cy - size / 2, size, size);

        // Horizontal scanlines overlay
        for (let y = cy - size / 2; y < cy + size / 2; y += 4) {
            ctx.fillStyle = 'rgba(0,0,10,0.25)';
            ctx.fillRect(cx - size / 2, y, size, 2);
        }

        // Glitch shift effect
        if (this.phase === 'scan' && t % 30 < 4) {
            ctx.globalAlpha = 0.4;
            ctx.drawImage(this.imgElement, cx - size / 2 + 6, cy - size / 2, size, size);
        }

        ctx.restore();

        // Corner brackets
        this._drawBrackets(ctx, cx - size / 2 - 12, cy - size / 2 - 12, size + 24, size + 24, '#00ffcc');
    }

    _drawBrackets(ctx, x, y, w, h, color) {
        const s = 22;
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.5;
        ctx.shadowBlur = 10; ctx.shadowColor = color;
        [[x, y], [x + w, y], [x, y + h], [x + w, y + h]].forEach(([bx, by], i) => {
            const sx = i % 2 === 0 ? 1 : -1;
            const sy = i < 2 ? 1 : -1;
            ctx.beginPath();
            ctx.moveTo(bx, by + sy * s); ctx.lineTo(bx, by); ctx.lineTo(bx + sx * s, by);
            ctx.stroke();
        });
        ctx.shadowBlur = 0;
    }

    _drawScanLine(ctx, W, H, t) {
        const scanY = (t * 5) % H;
        const grad = ctx.createLinearGradient(0, scanY - 60, 0, scanY + 10);
        grad.addColorStop(0, 'rgba(0,255,204,0)');
        grad.addColorStop(0.7, 'rgba(0,255,204,0.12)');
        grad.addColorStop(1, 'rgba(0,255,204,0.55)');
        ctx.fillStyle = grad;
        ctx.fillRect(0, scanY - 60, W, 70);

        ctx.strokeStyle = 'rgba(0,255,204,0.9)';
        ctx.lineWidth = 1.5;
        ctx.shadowBlur = 12; ctx.shadowColor = '#00ffcc';
        ctx.beginPath(); ctx.moveTo(0, scanY); ctx.lineTo(W, scanY); ctx.stroke();
        ctx.shadowBlur = 0;
    }

    _drawRadarRing(ctx, cx, cy, t, color, alpha) {
        for (let i = 0; i < 4; i++) {
            const r = ((t * 3 + i * 60) % 260) + 20;
            const a = alpha * (1 - r / 280);
            ctx.beginPath();
            ctx.arc(cx, cy, r, 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(${color === '#00ffcc' ? '0,255,204' : '255,0,204'},${a})`;
            ctx.lineWidth = 1.5;
            ctx.shadowBlur = 16; ctx.shadowColor = color;
            ctx.stroke();
        }
        ctx.shadowBlur = 0;
    }

    _drawCornerHUD(ctx, W, H) {
        // Diagnostic grid lines
        ctx.strokeStyle = 'rgba(0,255,204,0.05)';
        ctx.lineWidth = 1;
        for (let x = 0; x < W; x += 60) {
            ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
        }
        for (let y = 0; y < H; y += 60) {
            ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
        }

        // Top-right readout
        ctx.fillStyle = 'rgba(0,255,204,0.7)';
        ctx.font = '11px JetBrains Mono';
        const info = [
            `RES: 224×224px`, `QUBIT: 4-wire VQC`, `EPOCH: 30`,
            `ECE: 0.041`, `AUC: 0.983`, `LATENCY: 430ms`
        ];
        info.forEach((line, i) => {
            ctx.fillText(line, W - 190, 28 + i * 17);
        });
    }

    _updateParticles(t, cx, cy, mode) {
        this.particles.forEach(p => {
            if (mode === 'explode') {
                p.alpha = Math.min(1, p.alpha + 0.04);
                p.x += (p.tx - p.x) * 0.06;
                p.y += (p.ty - p.y) * 0.06;
            }
        });
    }

    _drawParticles(ctx, mode, cx, cy) {
        this.particles.forEach(p => {
            if (mode === 'converge' && cx && cy) {
                p.x += (cx - p.x) * 0.07;
                p.y += (cy - p.y) * 0.07;
            }
            if (p.alpha <= 0) return;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.size, 0, Math.PI * 2);
            ctx.fillStyle = p.color;
            ctx.globalAlpha = p.alpha;
            ctx.shadowBlur = 6; ctx.shadowColor = p.color;
            ctx.fill();
            ctx.globalAlpha = 1;
            ctx.shadowBlur = 0;
        });
    }

    _drawHelix(ctx, cx, cy, t) {
        ctx.lineWidth = 1.5;
        for (let strand = 0; strand < 2; strand++) {
            ctx.beginPath();
            for (let i = 0; i < 200; i++) {
                const offset = strand * Math.PI;
                const x = cx + Math.cos(i * 0.06 + t * 0.05 + offset) * 80;
                const y = cy - 100 + i * 1;
                if (i === 0) ctx.moveTo(x, y);
                else ctx.lineTo(x, y);
            }
            ctx.strokeStyle = strand === 0 ? 'rgba(0,255,204,0.6)' : 'rgba(255,0,204,0.5)';
            ctx.shadowBlur = 10;
            ctx.shadowColor = strand === 0 ? '#00ffcc' : '#ff00cc';
            ctx.stroke();
        }
        ctx.shadowBlur = 0;
    }

    _drawDataTransmit(ctx, W, H, cx, cy, t) {
        // Concentric pulsing hexagons
        for (let i = 0; i < 6; i++) {
            const r = 40 + i * 40 + (t * 2) % 40;
            this._hexagon(ctx, cx, cy, r, `rgba(0,255,204,${0.15 - i * 0.02})`);
        }

        // Energy beams from corners to center
        const corners = [[0, 0], [W, 0], [0, H], [W, H]];
        corners.forEach(([bx, by]) => {
            const prog = (t / 80);
            const ex = bx + (cx - bx) * Math.min(1, prog);
            const ey = by + (cy - by) * Math.min(1, prog);
            const grad = ctx.createLinearGradient(bx, by, ex, ey);
            grad.addColorStop(0, 'rgba(0,255,204,0)');
            grad.addColorStop(1, 'rgba(0,255,204,0.7)');
            ctx.beginPath();
            ctx.moveTo(bx, by); ctx.lineTo(ex, ey);
            ctx.strokeStyle = grad;
            ctx.lineWidth = 2;
            ctx.shadowBlur = 16; ctx.shadowColor = '#00ffcc';
            ctx.stroke();
        });
        ctx.shadowBlur = 0;
    }

    _hexagon(ctx, cx, cy, r, color) {
        ctx.beginPath();
        for (let i = 0; i < 6; i++) {
            const a = (Math.PI / 3) * i - Math.PI / 6;
            const x = cx + r * Math.cos(a);
            const y = cy + r * Math.sin(a);
            if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.stroke();
    }

    _drawMaterialize(ctx, W, H, cx, cy, t) {
        const r = Math.min(t * 5, 280);

        // Expanding holographic sphere
        const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
        grad.addColorStop(0, 'rgba(0,255,204,0.3)');
        grad.addColorStop(0.5, 'rgba(0,150,255,0.15)');
        grad.addColorStop(1, 'rgba(0,255,204,0)');
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.fillStyle = grad;
        ctx.fill();

        // Rotating wireframe rings
        for (let i = 0; i < 5; i++) {
            ctx.save();
            ctx.translate(cx, cy);
            ctx.rotate(t * 0.02 + i * 0.4);
            ctx.scale(1, 0.35 + i * 0.12);
            ctx.beginPath();
            ctx.arc(0, 0, r * 0.6 + i * 15, 0, Math.PI * 2);
            ctx.strokeStyle = `rgba(0,255,204,${0.3 - i * 0.04})`;
            ctx.lineWidth = 1;
            ctx.shadowBlur = 8; ctx.shadowColor = '#00ffcc';
            ctx.stroke();
            ctx.restore();
        }
        ctx.shadowBlur = 0;
    }

    _flashComplete(ctx, W, H, cx, cy) {
        // White flash ring expanding outward
        const r = (this.tick - 60) * 20;
        const alpha = Math.max(0, 1 - r / (Math.min(W, H)));
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        ctx.strokeStyle = `rgba(255,255,255,${alpha * 0.8})`;
        ctx.lineWidth = 4;
        ctx.shadowBlur = 30; ctx.shadowColor = '#ffffff';
        ctx.stroke();
        ctx.shadowBlur = 0;

        ctx.fillStyle = `rgba(0,255,204,${alpha * 0.07})`;
        ctx.fillRect(0, 0, W, H);
    }

    _finish() {
        cancelAnimationFrame(this.frameId);
        // Fade out overlay
        this.overlay.style.transition = 'opacity 0.6s';
        this.overlay.style.opacity = '0';
        setTimeout(() => {
            this.overlay.style.display = 'none';
            this.overlay.style.opacity = '1';
            this.phase = 'idle';
            if (this.onComplete) this.onComplete();
        }, 650);
    }
}

// ── Global singleton ─────────────────────────────────────────────
window.qneuroTransition = new QNeuroTransition();
