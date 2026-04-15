document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const uploadBox = document.getElementById('upload-box');
    const audioInput = document.getElementById('audio-input');
    const loader = document.getElementById('loader');
    const resultsOverview = document.getElementById('results-overview');
    const audioPlayers = document.getElementById('audio-players');
    const rightPanel = document.getElementById('right-panel');
    
    // Upload interactions
    uploadBox.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadBox.classList.add('drag-over');
    });

    uploadBox.addEventListener('dragleave', (e) => {
        e.preventDefault();
        uploadBox.classList.remove('drag-over');
    });

    uploadBox.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadBox.classList.remove('drag-over');
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    audioInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // View Toggles for Plots
    const toggleBtns = document.querySelectorAll('.toggle-btn');
    const plots = document.querySelectorAll('.plot-image');

    toggleBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active from all
            toggleBtns.forEach(b => b.classList.remove('active'));
            plots.forEach(p => p.classList.remove('active-plot'));
            
            // Add active to clicked
            btn.classList.add('active');
            document.getElementById(btn.dataset.target).classList.add('active-plot');
        });
    });

    // Main upload function
    async function handleFileUpload(file) {
        // Validate
        const validTypes = ['audio/mpeg', 'audio/wav', 'audio/x-m4a', 'audio/flac', 'audio/mp4']; // Browser mime types mapping
        // We will just let the backend validate if it wants to, or just allow audio/*
        if (!file.type.startsWith('audio/') && !file.name.match(/\.(mp3|wav|m4a|flac)$/i)) {
            alert('Please select a valid audio file (.mp3, .wav, .m4a, .flac)');
            return;
        }

        // Show UI loading state
        uploadBox.querySelector('h3').classList.add('hidden');
        uploadBox.querySelector('p').classList.add('hidden');
        uploadBox.querySelector('.file-limits').classList.add('hidden');
        uploadBox.querySelector('button').classList.add('hidden');
        uploadBox.querySelector('.upload-icon').classList.add('hidden');
        loader.classList.remove('hidden');

        // Hide old results if doing a second upload
        resultsOverview.classList.add('hidden');
        audioPlayers.classList.add('hidden');
        rightPanel.classList.add('hidden');

        // Prepare Form Data
        const formData = new FormData();
        formData.append('file', file);

        try {
            // Execute API Request
            const response = await fetch('/api/analyze', {
                method: 'POST',
                body: formData
            });

            if (!response.ok) {
                const errData = await response.json();
                throw new Error(errData.detail || 'Analysis failed on server.');
            }

            const data = await response.json();
            
            if (data.success) {
                populateResults(data);
                
                // Restore upload box
                resetUploadBox();
            }

        } catch (error) {
            console.error('Error:', error);
            alert('Failed to analyze audio: ' + error.message);
            resetUploadBox();
        }
    }

    // Helper to reset upload box UI
    function resetUploadBox() {
        uploadBox.querySelector('h3').classList.remove('hidden');
        uploadBox.querySelector('p').classList.remove('hidden');
        uploadBox.querySelector('.file-limits').classList.remove('hidden');
        uploadBox.querySelector('button').classList.remove('hidden');
        uploadBox.querySelector('.upload-icon').classList.remove('hidden');
        loader.classList.add('hidden');
    }

    // Populate the UI with results
    function populateResults(data) {
        // 1. Overall Profiling
        document.getElementById('emotion-label').textContent = data.overall.emotion;
        
        // Populate Metric text
        const avgA = document.getElementById('avg-arousal');
        const avgV = document.getElementById('avg-valence');
        avgA.textContent = data.overall.avg_arousal.toFixed(3);
        avgV.textContent = data.overall.avg_valence.toFixed(3);
        
        // Progress bars (scale -1 to 1 into 0 to 100% width, transform-origin is center so we adjust width and translation)
        // Actually simpler: 0% width at center, grows left or right. Left is -1 to 0. Right is 0 to 1.
        // Left: 50%
        setBidirectionalProgress('arousal-bar', data.overall.avg_arousal);
        setBidirectionalProgress('valence-bar', data.overall.avg_valence);

        // 2. Audio Players
        // Add cache busting query param just in case filenames repeat (though we used timestamp)
        const ts = new Date().getTime();
        document.getElementById('audio-original').src = `${data.urls.original_audio}?t=${ts}`;
        document.getElementById('audio-amplified').src = `${data.urls.amplified_audio}?t=${ts}`;
        document.getElementById('audio-inverted').src = `${data.urls.inverted_audio}?t=${ts}`;

        // 3. Visualizations
        document.getElementById('plot-timeseries').src = `${data.urls.timeseries_plot}?t=${ts}`;
        document.getElementById('plot-scatter').src = `${data.urls.scatter_plot}?t=${ts}`;

        // 4. Populate Segments Table
        const tbody = document.getElementById('segments-body');
        tbody.innerHTML = ''; // Clear previous
        
        data.segments.forEach((seg, idx) => {
            const tr = document.createElement('tr');
            
            // Format time range e.g. "0.0s - 10.0s"
            const timeStr = `${seg.start_time_s.toFixed(1)}s - ${seg.end_time_s.toFixed(1)}s`;
            
            // Format numbers with styling classes
            const formatNum = (num) => {
                const valStr = num.toFixed(3);
                return `<span class="${num < 0 ? 'negative-val' : 'positive-val'}">${valStr}</span>`;
            };

            tr.innerHTML = `
                <td>S${idx + 1}</td>
                <td style="color: var(--text-secondary);">${timeStr}</td>
                <td>${formatNum(seg.arousal)}</td>
                <td>${formatNum(seg.valence)}</td>
                <td style="font-weight: 500;">${seg.emotion}</td>
            `;
            tbody.appendChild(tr);
        });

        // Show Results
        resultsOverview.classList.remove('hidden');
        audioPlayers.classList.remove('hidden');
        rightPanel.classList.remove('hidden');
        
        // Scroll into view gently
        resultsOverview.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }

    function setBidirectionalProgress(elementId, value) {
        // Value is between -1.0 and 1.0
        const el = document.getElementById(elementId);
        // Cap the value mathematically
        const cap = Math.max(-1, Math.min(1, value));
        
        // Since element is position absolute at left 50%, we can use transform: translateX(-100%) for negative width
        const widthPercent = Math.abs(cap) * 50; // max 50%
        
        el.style.width = widthPercent + '%';
        
        if (cap < 0) {
            el.style.transform = 'translateX(-100%)';
            el.style.borderRadius = '999px 0 0 999px';
        } else {
            el.style.transform = 'translateX(0)';
            el.style.borderRadius = '0 999px 999px 0';
        }
    }
});
