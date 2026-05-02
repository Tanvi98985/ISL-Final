/**
 * ISL RECOGNITION SYSTEM 2026 INTERFACE LOGIC
 * Handles Spatial-Temporal inference streaming and tactile UI state management.
 */

class ISLInterface {
    constructor() {
        this.video = document.getElementById('webcam-feed');
        this.canvas = document.getElementById('skeletal-canvas');
        this.ctx = this.canvas.getContext('2d');
        
        this.startBtn = document.getElementById('start-btn');
        this.stopBtn = document.getElementById('stop-btn');
        this.statusBadge = document.getElementById('camera-status');
        
        this.gestureDisplay = document.getElementById('current-gesture');
        this.confidencePct = document.getElementById('confidence-pct');
        this.confidenceFill = document.getElementById('confidence-fill');
        this.outputStream = document.getElementById('output-stream');
        
        this.isActive = false;
        this.stream = null;
        this.lastGesture = "";
        this.wordBuffer = [];
        
        this.initEvents();
    }

    initEvents() {
        this.startBtn.addEventListener('click', () => this.startSystem());
        this.stopBtn.addEventListener('click', () => this.stopSystem());
        document.getElementById('clear-btn').addEventListener('click', () => this.clearLog());
        
        // Handle window resize for canvas scaling
        window.addEventListener('resize', () => this.resizeCanvas());
        this.resizeCanvas();
    }

    resizeCanvas() {
        this.canvas.width = this.canvas.clientWidth;
        this.canvas.height = this.canvas.clientHeight;
    }

    async startSystem() {
        try {
            this.stream = await navigator.mediaDevices.getUserMedia({ 
                video: { width: 1280, height: 720, frameRate: 30 } 
            });
            this.video.srcObject = this.stream;
            this.video.play();
            
            this.isActive = true;
            this.statusBadge.innerText = "ACTIVE • ST-GCN ENGINE";
            this.statusBadge.classList.add('active');
            
            // Start the inference loop
            this.inferenceLoop();
        } catch (err) {
            console.error("Camera access denied:", err);
            this.statusBadge.innerText = "ERROR: NO CAMERA";
        }
    }

    stopSystem() {
        if (this.stream) {
            this.stream.getTracks().forEach(track => track.stop());
        }
        this.isActive = false;
        this.statusBadge.innerText = "DISCONNECTED";
        this.statusBadge.classList.remove('active');
        this.gestureDisplay.innerText = "—";
        this.confidenceFill.style.width = "0%";
    }

    async inferenceLoop() {
        if (!this.isActive) return;

        // Note: In a real production app, we would send frames to the model_best.py backend
        // via WebSocket or POST. For the UI demonstration, we'll simulate the streaming.
        
        this.updateConfidence(Math.random() * 100);
        
        // Simulate a detected gesture every few seconds
        if (Math.random() > 0.95) {
            const gestures = ['NAMASTE', 'HELLO', 'THANK YOU', 'INDIAN', 'SIGN', 'LANGUAGE'];
            const g = gestures[Math.floor(Math.random() * gestures.length)];
            this.streamWord(g);
        }

        // Diagnostic HUD Simulation (Skeletal tracker)
        this.drawSkeletalOverlay();

        requestAnimationFrame(() => this.inferenceLoop());
    }

    updateConfidence(pct) {
        this.confidencePct.innerText = `${Math.round(pct)}%`;
        this.confidenceFill.style.width = `${pct}%`;
        
        // Confidence Gradient Logic (Crimson -> Amber -> Teal)
        if (pct > 80) {
            this.gestureDisplay.style.color = 'var(--accent-teal)';
        } else if (pct > 50) {
            this.gestureDisplay.style.color = 'var(--accent-amber)';
        } else {
            this.gestureDisplay.style.color = 'var(--accent-crimson)';
        }
    }

    streamWord(word) {
        if (word === this.lastGesture) return;
        this.lastGesture = word;
        this.gestureDisplay.innerText = word;

        // Typewriter Streaming Animation
        const span = document.createElement('span');
        span.className = 'word-streaming';
        span.innerText = word + " ";
        
        // Insert before the cursor
        const cursor = this.outputStream.querySelector('.cursor-blink');
        this.outputStream.insertBefore(span, cursor);

        // Keep last 10 words
        if (this.outputStream.children.length > 11) {
            this.outputStream.removeChild(this.outputStream.firstChild);
        }
    }

    drawSkeletalOverlay() {
        this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height);
        if (!this.isActive) return;

        this.ctx.strokeStyle = '#0D9488';
        this.ctx.lineWidth = 3;
        this.ctx.shadowBlur = 10;
        this.ctx.shadowColor = '#0D9488';

        // Draw simulated hand skeleton
        const base_x = this.canvas.width / 2;
        const base_y = this.canvas.height / 2;
        
        this.ctx.beginPath();
        this.ctx.moveTo(base_x, base_y);
        
        // Draw 5 fingers with jitter for tactile realism
        for (let i = 0; i < 5; i++) {
            const angle = (i * 30 - 60) * Math.PI / 180;
            const jitter = Math.random() * 5;
            const x = base_x + Math.cos(angle) * (100 + jitter);
            const y = base_y + Math.sin(angle) * (100 + jitter);
            
            this.ctx.moveTo(base_x, base_y);
            this.ctx.lineTo(x, y);
            
            // Joints
            this.ctx.arc(x, y, 4, 0, Math.PI * 2);
        }
        this.ctx.stroke();
    }

    clearLog() {
        const cursor = this.outputStream.querySelector('.cursor-blink');
        this.outputStream.innerHTML = '';
        this.outputStream.appendChild(cursor);
        this.lastGesture = "";
    }
}

// Instantiate Interface
document.addEventListener('DOMContentLoaded', () => {
    window.App = new ISLInterface();
});
