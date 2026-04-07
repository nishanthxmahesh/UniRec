const API_URL = "";
let state = {
    userId: null,
    username: null,
    domain: null,
    ratingCount: 0,
    items: [],
    ratings: {} // item_id -> rating
};

// UI Elements
const el = (id) => document.getElementById(id);
const sections = {
    auth: el('auth-section'),
    domain: el('domain-section'),
    rating: el('rating-section'),
    recs: el('recommendations-section'),
    eda: el('eda-section')
};

function showSection(name) {
    Object.values(sections).forEach(s => {
        s.classList.remove('active');
        s.classList.add('hidden');
    });
    sections[name].classList.remove('hidden');
    sections[name].classList.add('active');
}

// Fetch model stats on logic load
function loadStats() {
    fetch('/stats').then(r => r.json()).then(data => {
        if(data.movies_rmse) {
            el('rmse-val').textContent = data.movies_rmse;
            el('hybrid-status').textContent = data.hybrid_active ? '✅' : '❌';
            el('stats-badge').classList.remove('hidden');
        }
    }).catch(e => console.error(e));
}
loadStats();

function setLoading(isLoading) {
    if(isLoading) el('loading').classList.remove('hidden');
    else el('loading').classList.add('hidden');
}

// Auth handlers
async function handleAuth(isLogin) {
    const user = el('username').value.trim();
    if(!user) return;
    
    setLoading(true);
    try {
        const res = await fetch(`/${isLogin ? 'login' : 'register'}`, {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({username: user})
        });
        const data = await res.json();
        
        if(!res.ok) throw new Error(data.detail || 'Authentication failed');
        
        state.userId = data.user_id;
        state.username = data.username;
        el('welcome-message').textContent = `Hi, ${state.username}`;
        el('logout-btn').classList.remove('hidden');
        
        showSection('domain');
    } catch(err) {
        const errEl = el('auth-error');
        errEl.textContent = err.message;
        errEl.classList.remove('hidden');
    } finally {
        setLoading(false);
    }
}

el('login-btn').onclick = () => handleAuth(true);
el('register-btn').onclick = () => handleAuth(false);
el('logout-btn').onclick = () => {
    state = {userId: null, username: null, domain: null, ratingCount: 0, items: [], ratings: {}};
    el('welcome-message').textContent = '';
    el('logout-btn').classList.add('hidden');
    showSection('auth');
};

// Domain Selection
document.querySelectorAll('.domain-card').forEach(card => {
    card.onclick = () => {
        state.domain = card.getAttribute('data-domain');
        state.ratingCount = 0;
        state.ratings = {};
        updateRatingUI();
        loadItems();
    };
});

async function loadItems() {
    setLoading(true);
    try {
        const res = await fetch(`/items/${state.domain}?user_id=${state.userId}`);
        const data = await res.json();
        renderItems(data.items);
        showSection('rating');
    } catch(err) {
        console.error(err);
    } finally {
        setLoading(false);
    }
}

function renderItems(items) {
    const grid = el('items-grid');
    grid.innerHTML = '';
    
    items.forEach(item => {
        const div = document.createElement('div');
        div.className = 'item-card';
        div.innerHTML = `
            <div>
                <div class="item-title">${item.title}</div>
                <div class="item-sub">${item.subtitle}</div>
            </div>
            <div class="stars" data-id="${item.id}">
                ${[1,2,3,4,5].map(i => `<span class="star" data-val="${i}">★</span>`).join('')}
            </div>
        `;
        grid.appendChild(div);
        
        const stars = div.querySelectorAll('.star');
        stars.forEach(s => {
            s.onmouseenter = () => updateStarUI(stars, parseInt(s.dataset.val));
            s.onmouseleave = () => updateStarUI(stars, state.ratings[item.id] || 0);
            s.onclick = () => rateItem(item.id, parseInt(s.dataset.val), div, stars);
        });
    });
}

function updateStarUI(stars, val) {
    stars.forEach(s => {
        if(parseInt(s.dataset.val) <= val) {
            s.style.color = '#ff9100';
        } else {
            s.style.color = '#444';
        }
    });
}

async function rateItem(itemId, value, cardEl, stars) {
    cardEl.classList.add('rated');
    state.ratings[itemId] = value;
    updateStarUI(stars, value);
    
    // Submit silently
    fetch(`/ratings`, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({
            user_id: state.userId,
            domain: state.domain,
            item_id: itemId,
            rating: value
        })
    }).then(() => {
        state.ratingCount++;
        updateRatingUI();
    });
}

function updateRatingUI() {
    const count = Object.keys(state.ratings).length;
    el('ratings-count').textContent = `${count} Rated`;
    
    if(count >= 5) {
        el('get-recs-btn').disabled = false;
        el('get-recs-btn').textContent = "Get Recommendations";
    } else {
        el('get-recs-btn').disabled = true;
        el('get-recs-btn').textContent = `Rate ${5 - count} More`;
    }
}

el('load-more-btn').onclick = loadItems;
el('back-domain-btn').onclick = () => showSection('domain');

// Recommendations
el('get-recs-btn').onclick = async () => {
    setLoading(true);
    try {
        const res = await fetch(`/recommend/${state.domain}?user_id=${state.userId}`);
        const data = await res.json();
        
        if(data.msg) {
            alert(data.msg);
            return;
        }
        
        renderRecs(data.recommendations);
        showSection('recs');
    } catch(err) {
        console.error(err);
    } finally {
        setLoading(false);
    }
};

function renderRecs(items) {
    const grid = el('recs-grid');
    grid.innerHTML = '';
    
    items.forEach(item => {
        const div = document.createElement('div');
        div.className = 'item-card rec-card';
        div.innerHTML = `
            <div>
                 <div class="item-title">${item.title}</div>
                 <div class="item-sub">${item.subtitle}</div>
            </div>
            <div style="margin-top: 1rem; color: var(--primary); font-size: 0.9rem;">
                 <i>${item.explanation || 'Great match'}</i>
            </div>
        `;
        grid.appendChild(div);
    });
}

el('rate-more-btn').onclick = () => {
    state.ratings = {};
    updateRatingUI();
    loadItems();
};

let edaCharts = {};

el('eda-btn').onclick = async () => {
    showSection('eda');
    setLoading(true);
    try {
        const res = await fetch('/eda');
        const data = await res.json();
        
        if(!edaCharts.ratings && data.ratings) {
            const ctx1 = document.getElementById('ratingsChart').getContext('2d');
            edaCharts.ratings = new Chart(ctx1, {
                type: 'bar',
                data: {
                    labels: Object.keys(data.ratings),
                    datasets: [{
                        label: 'Distribution of Ratings',
                        data: Object.values(data.ratings),
                        backgroundColor: '#ff9100'
                    }]
                },
                options: { responsive: true, plugins: { legend: { labels: { color: 'white' } } }, scales: { x: { ticks: { color: 'white' } }, y: { ticks: { color: 'white' } } } }
            });
            
            const ctx2 = document.getElementById('genresChart').getContext('2d');
            edaCharts.genres = new Chart(ctx2, {
                type: 'pie',
                data: {
                    labels: Object.keys(data.top_genres),
                    datasets: [{
                        data: Object.values(data.top_genres),
                        backgroundColor: ['#ff9100', '#00e5ff', '#ff3d00', '#00e676', '#d500f9', '#ffeb3b', '#c6ff00', '#40c4ff'],
                        borderWidth: 0
                    }]
                },
                options: { responsive: true, plugins: { legend: { labels: { color: 'white' } } } }
            });
            
            if(data.decades) {
                const ctx3 = document.getElementById('decadesChart').getContext('2d');
                edaCharts.decades = new Chart(ctx3, {
                    type: 'line',
                    data: {
                        labels: Object.keys(data.decades),
                        datasets: [{
                            label: 'Movies Released per Decade',
                            data: Object.values(data.decades),
                            borderColor: '#00e5ff',
                            backgroundColor: 'rgba(0, 229, 255, 0.2)',
                            tension: 0.3,
                            fill: true
                        }]
                    },
                    options: { responsive: true, plugins: { legend: { labels: { color: 'white' } } }, scales: { x: { ticks: { color: 'white' } }, y: { ticks: { color: 'white' } } } }
                });
            }

            if(data.top_movies) {
                const ctx4 = document.getElementById('topMoviesChart').getContext('2d');
                edaCharts.topMovies = new Chart(ctx4, {
                    type: 'bar',
                    data: {
                        labels: data.top_movies.titles,
                        datasets: [{
                            label: 'Top 10 Rated Movies (>500 reviews)',
                            data: data.top_movies.scores,
                            backgroundColor: '#d500f9'
                        }]
                    },
                    options: { responsive: true, indexAxis: 'y', plugins: { legend: { labels: { color: 'white' } } }, scales: { x: { ticks: { color: 'white' }, min: 3.5 }, y: { ticks: { color: 'white', font: {size: 10} } } } }
                });
            }
        }
    } catch(err) {
        console.error(err);
    } finally {
        setLoading(false);
    }
};

el('close-eda-btn').onclick = () => {
    if(state.userId) showSection('domain');
    else showSection('auth');
};
