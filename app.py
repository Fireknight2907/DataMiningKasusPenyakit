"""Entry point aplikasi web (untuk dijalankan lokal maupun deploy di Vercel).

Seluruh logika backend & Data Mining berada di folder `backend/`.
Seluruh tampilan antarmuka (HTML, CSS, JS) berada di folder `frontend/`.
"""

from backend.server import app

# Menjalankan server Flask pada port 3001 jika file ini dieksekusi langsung
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=3001, debug=False)
