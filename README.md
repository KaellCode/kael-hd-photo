# KaeL HD Photo

Website untuk meningkatkan resolusi foto menggunakan script `upscale.mjs` (Real-ESRGAN ONNX).

## Kebutuhan
- Node.js 18 atau lebih baru
- RAM dan ruang penyimpanan yang cukup untuk model AI
- Koneksi internet saat pertama kali menjalankan, untuk mengunduh model ONNX

## Jalankan
```bash
npm install
npm start
```
Buka `http://localhost:3000`.

## Catatan
- Pilihan 2x dan 4x mengikuti opsi script asli.
- Model ONNX akan diunduh otomatis pada pemakaian pertama dan diverifikasi SHA-256.
- Batas upload web: 15 MB.
- Proses inferensi memakai CPU. Hosting harus mendukung Node.js dan dependensi native `sharp` serta `onnxruntime-node`.
- Untuk dipublikasikan, jalankan di server sendiri dan tambahkan HTTPS, autentikasi/rate limit, serta kebijakan penghapusan file.
